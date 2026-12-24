"""搜尋模型要不要常駐記憶體(設定 › 模型 › 搜尋模型常駐)。

搜尋當下真的要跑模型的只有兩個:CLIP 主模型(文字搜尋、以圖搜圖)和 DINOv2
(以圖搜圖重排、影片幀相似、多參考組合)。人臉、姿態、NudeNet、OCR 在搜尋時
只讀資料庫裡算好的結果，不在這裡管。

每個槽三種模式:
  keep —— 開服務就載入，一直留著(搜尋永遠不用等，記憶體一直占著)
  idle —— 開服務就載入，閒置 N 分鐘後釋放
  lazy —— 不預先載入，用到才載入，閒置 N 分鐘後釋放

沒設定過時依硬體給預設值(有 NVIDIA 顯卡或記憶體 ≥16GB 才讓 CLIP 常駐),
弱電腦不會一開服務就被兩個模型塞滿。實際的載入/釋放由 models 的
lifecycle 執行緒每 TICK_SECONDS 秒呼叫一次 ``tick()`` 完成;CLIP 先、DINO 後，
同一條執行緒依序做，不會同時讀兩份權重。
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time

from . import db

_log = logging.getLogger(__name__)

SLOTS = ("clip", "dino")
MODES = ("keep", "idle", "lazy")
IDLE_MIN, IDLE_MAX = 1, 24 * 60
TICK_SECONDS = 5
RETRY_AFTER_FAILURE_SECONDS = 600

_lock = threading.Lock()
_pending: set[str] = set()
# request_warm 要的槽:這一輪不論模式都載入(lazy 的「用到才載入」就是指這個)。
_warm: set[str] = set()
_started = False
_failed_at: dict[str, float] = {}
_hw_cache: dict | None = None


# ---------- hardware ----------

def total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            stat = MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return None
            total = stat.ullTotalPhys
        else:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(total / 1024 ** 3, 1) if total > 0 else None
    except Exception:
        return None


def hardware() -> dict:
    global _hw_cache
    if _hw_cache is None:
        from . import models
        try:
            device = models.get_device()
        except Exception:
            device = "cpu"
        _hw_cache = {"device": device, "ram_gb": total_ram_gb()}
    return dict(_hw_cache)


def _env_idle_minutes() -> int | None:
    raw = os.environ.get("LIS_MODEL_IDLE_SECONDS")
    if not raw:
        return None
    try:
        return max(IDLE_MIN, int(raw) // 60)
    except ValueError:
        return None


def default_policy(hw: dict | None = None) -> dict[str, dict]:
    """預設值。記憶體偵測不到時當成中等電腦。"""
    hw = hw or hardware()
    ram = hw.get("ram_gb")
    if hw.get("device") == "cuda" or (ram is not None and ram >= 16):
        out = {"clip": {"mode": "keep", "idle_minutes": 30},
               "dino": {"mode": "idle", "idle_minutes": 30}}
    elif ram is not None and ram < 8:
        out = {"clip": {"mode": "idle", "idle_minutes": 10},
               "dino": {"mode": "lazy", "idle_minutes": 5}}
    else:
        out = {"clip": {"mode": "idle", "idle_minutes": 30},
               "dino": {"mode": "lazy", "idle_minutes": 10}}
    env = _env_idle_minutes()
    if env is not None:
        out["clip"]["idle_minutes"] = env
    return out


# ---------- policy ----------

def _setting_keys(slot: str) -> tuple[str, str]:
    return f"residency_{slot}_mode", f"residency_{slot}_idle_minutes"


def policy() -> dict[str, dict]:
    defaults = default_policy()
    out = {}
    for slot in SLOTS:
        mode_key, idle_key = _setting_keys(slot)
        mode = db.get_setting(mode_key)
        idle = db.get_setting(idle_key)
        try:
            idle_minutes = int(idle) if idle is not None else None
        except ValueError:
            idle_minutes = None
        out[slot] = {
            "mode": mode if mode in MODES else defaults[slot]["mode"],
            "idle_minutes": (min(IDLE_MAX, max(IDLE_MIN, idle_minutes))
                             if idle_minutes is not None else defaults[slot]["idle_minutes"]),
            "customized": mode in MODES or idle_minutes is not None,
        }
    return out


def set_policy(slot: str, *, mode: str | None = None, idle_minutes: int | None = None,
               reset: bool = False) -> dict:
    if slot not in SLOTS:
        raise ValueError(f"unknown slot {slot}")
    mode_key, idle_key = _setting_keys(slot)
    if reset:
        db.delete_setting(mode_key)
        db.delete_setting(idle_key)
    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        db.set_setting(mode_key, mode)
    if idle_minutes is not None:
        db.set_setting(idle_key, str(min(IDLE_MAX, max(IDLE_MIN, int(idle_minutes)))))
    if policy()[slot]["mode"] in ("keep", "idle"):
        request_preload(slot)
    return policy()[slot]


def request_preload(slot: str) -> None:
    """Load ``slot`` on the next tick if its mode wants it resident.

    Called after a settings change and after the primary/visual model switches,
    so a newly chosen model is warm without waiting for a restart."""
    with _lock:
        _pending.add(slot)
        _failed_at.pop(slot, None)


def request_warm(slot: str) -> None:
    """有人要用 ``slot`` 但它不在記憶體:下一個 tick 在背景載入,不論模式。

    給「這一下不想等冷載入」的呼叫端用(影片 live 找相似的 DINO):這次先將就,
    下一次就有了。載入後照該槽的閒置設定釋放。和 request_preload 不同,不清除
    失敗紀錄 —— 載入一直失敗時,使用者每按一次都重試只會一直卡。"""
    with _lock:
        _pending.add(slot)
        _warm.add(slot)


# ---------- state ----------

def _clip_key() -> str:
    from . import models
    return models.primary_model()


def _dino_key() -> str | None:
    from . import visual_model
    return visual_model.active_key()


def _is_loaded(slot: str) -> bool:
    from . import models, visual_model
    if slot == "clip":
        return models.is_loaded(_clip_key())
    key = _dino_key()
    return key is not None and visual_model.is_loaded(key)


def _load(slot: str) -> None:
    from . import models, visual_model
    if slot == "clip":
        models._load(_clip_key())
    elif _dino_key() is not None:
        visual_model._load()


def _wants_reload(slot: str) -> bool:
    """keep 模式被擠掉(例如 CPU 上只放得下一個 CLIP,補算比較模型時借走)
    之後，等位子空出來再載回來;不跟正在用的搶。"""
    from . import models
    if slot == "clip":
        with models._lock:
            busy = any(models._active.values())
        return not busy and models.has_room()
    return _dino_key() is not None


def tick(now: float | None = None) -> None:
    global _started
    from . import models, visual_model
    if db.get_setting("onboarding_complete") == "0":
        return
    now = time.monotonic() if now is None else now
    pol = policy()
    with _lock:
        if not _started:
            _pending.update(s for s in SLOTS if pol[s]["mode"] in ("keep", "idle"))
            _started = True
        for slot in SLOTS:
            if (pol[slot]["mode"] == "keep" and slot not in _pending
                    and not _is_loaded(slot) and _wants_reload(slot)):
                _pending.add(slot)
        todo = [s for s in SLOTS if s in _pending
                and now - _failed_at.get(s, -RETRY_AFTER_FAILURE_SECONDS) >= RETRY_AFTER_FAILURE_SECONDS]

    # 依序載入:CLIP 先(文字搜尋最常用),DINO 後。
    for slot in todo:
        with _lock:
            _pending.discard(slot)
            warm = slot in _warm
            _warm.discard(slot)
        if (pol[slot]["mode"] not in ("keep", "idle") and not warm) or _is_loaded(slot):
            continue
        try:
            _load(slot)
        except Exception:
            _log.exception("Preloading %s failed", slot)
            with _lock:
                _failed_at[slot] = now
                _pending.add(slot)

    clip_pol = pol["clip"]
    keep = {_clip_key()} if clip_pol["mode"] == "keep" else set()
    models.unload_idle(clip_pol["idle_minutes"] * 60, keep=keep, now=now)
    if pol["dino"]["mode"] != "keep":
        visual_model.unload_idle(pol["dino"]["idle_minutes"] * 60, now=now)
        # DINO 幀矩陣(找相似、整體軸用)和 CLIP 幀矩陣一樣大;同一個閒置設定放掉。
        from . import search
        search.release_idle_visual_frames(pol["dino"]["idle_minutes"] * 60, now=now)


def status() -> dict:
    from . import models, visual_model
    pol = policy()
    defaults = default_policy()
    loading = set(models.loading_now())
    clip_key, dino_key = _clip_key(), _dino_key()
    rows = []
    for slot, key in (("clip", clip_key), ("dino", dino_key)):
        if slot == "clip":
            approx = models.MODEL_REGISTRY[key].get("approx_download_mb")
        else:
            approx = visual_model.VISUAL_MODELS[key].get("approx_download_mb") if key else None
        rows.append({
            "slot": slot, "model_key": key, "disabled": key is None,
            **pol[slot], "default": defaults[slot],
            "loaded": _is_loaded(slot) if key else False,
            "loading": bool(key) and key in loading,
            "approx_mb": approx,
        })
    return {"hardware": hardware(), "slots": rows,
            "idle_range": [IDLE_MIN, IDLE_MAX]}


def _reset_for_tests() -> None:
    global _started, _hw_cache
    with _lock:
        _pending.clear()
        _warm.clear()
        _failed_at.clear()
        _started = False
    _hw_cache = None
