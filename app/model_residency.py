"""Whether search models stay resident in memory (Settings > Models > Search model residency).

Only two models actually run at search time: the primary CLIP model (text and
image search) and DINOv2 (image-search reranking, video-frame similarity, and
multi-reference blending). Face, pose, NudeNet, and OCR only read precomputed
database rows during search and are not managed here.

Three modes per slot:
  keep — load at startup and stay resident (zero search wait, constant memory)
  idle — load at startup and unload after N idle minutes
  lazy — load on first use and unload after N idle minutes

When unset, defaults depend on hardware (only machines with an NVIDIA GPU or
>=16 GB RAM keep CLIP resident) so modest systems are not filled with two models
at startup. The models lifecycle thread calls ``tick()`` every TICK_SECONDS;
CLIP loads before DINO sequentially on one thread so two checkpoints are never
read simultaneously.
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
# Slots requested via request_warm: load this tick regardless of mode (implements lazy on-demand loading).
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
    """Default policy. Treat undetectable RAM as a mid-range machine."""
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
    """Load ``slot`` in the background on the next tick regardless of mode.

    For callers that do not want to block on a cold load right now (e.g. live
    video-frame similarity with DINO): fall back this call and have it ready
    next time. Freed again under the slot's idle policy. Unlike request_preload,
    this does not clear failure history so repeated clicks do not thrash on a
    persistently failing load."""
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
    """Reload a ``keep`` slot after eviction (e.g. when only one CLIP fits on CPU
    and a comparison-model backfill borrowed it), once room frees up."""
    from . import models
    if slot == "clip":
        with models._lock:
            busy = any(models._active.values())
        return not busy and models.has_room()
    return _dino_key() is not None


def tick(now: float | None = None) -> None:
    global _started
    from . import auth, models, visual_model
    if auth.needs_setup() or db.get_setting("onboarding_complete") == "0":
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

    # Load sequentially: CLIP first (most common for text search), then DINO.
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
        # DINO frame matrix (similarity / global axis) is as large as CLIP's; release under the same idle setting.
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
