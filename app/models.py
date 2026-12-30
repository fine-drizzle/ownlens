"""CLIP model registry & multi-model manager.

Multiple OpenCLIP models can be enabled at once for side-by-side comparison;
each gets its own embedding space in the `embeddings` table, keyed by this
module's short registry key (not the raw open_clip name/pretrained string —
that indirection is what lets a library survive a model being renamed
upstream). Exactly one enabled model is "primary": that is the only space
tag classifiers train in, so enabling extra models for experimentation never
multiplies the number of classifiers that need retraining.

Everything here must also work with zero GPU: batch size, LRU cache
capacity, and CPU thread count all adapt to the detected device.
"""
import gc
import logging
import os
import shutil
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
from PIL import Image

from . import db, licenses, util
from .i18n import N_, tr

# Every row must declare `license` (see app/licenses.py and docs/MODEL-LICENSES.md §4).
# It is expanded into /api/models and /api/onboarding/status so users see licence
# terms before clicking Enable without having to dig through documentation.
MODEL_REGISTRY: dict[str, dict] = {
    "ViT-B-32": {
        "open_clip_name": "ViT-B-32", "pretrained": "laion2b_s34b_b79k",
        "dim": 512, "cpu_friendly": True, "note": N_("最快・CPU 推薦"),
        "approx_download_mb": 605, "license": licenses.MIT_LAION,
    },
    "ViT-L-14": {
        "open_clip_name": "ViT-L-14", "pretrained": "datacomp_xl_s13b_b90k",
        "dim": 768, "cpu_friendly": False, "note": N_("檢索品質最佳・索引較慢"),
        "approx_download_mb": 1710, "license": licenses.MIT_LAION,
    },
    "SigLIP2-B16": {
        "open_clip_name": "ViT-B-16-SigLIP2", "pretrained": "webli",
        "dim": 768, "cpu_friendly": False, "note": N_("預設・多語言・支援中文查詢"),
        "approx_download_mb": 810, "license": licenses.APACHE_2,
        "multilingual": True,
    },
}
DEFAULT_PRIMARY = "SigLIP2-B16"
# Models removed from the registry (ViT-B-16 was English-only and retired).
# Existing vectors stay in the DB; libraries still using it as primary are migrated
# to the default model on startup via retire_removed_models().
RETIRED_MODELS = frozenset({"ViT-B-16"})

os.environ.setdefault("HF_HOME", str(db.MODELS_DIR))

_log = logging.getLogger(__name__)
_lock = threading.RLock()
_loaded: dict[str, dict] = {}     # registry key -> {model, preprocess, tokenizer, device, torch}
_load_order: list[str] = []       # LRU order, oldest first
_last_used: dict[str, float] = {}
_active: dict[str, int] = {}
_device_override: str | None = None
_threads_capped = False
_lifecycle_stop: threading.Event | None = None
_lifecycle_thread: threading.Thread | None = None
# Models currently loading weights from disk/network (name -> active count).
# While search waits on a cold load, the frontend polls /api/models/loading.
# Uses a separate lock because _load holds _lock for the full load duration.
_loading_lock = threading.Lock()
_loading: dict[str, int] = {}

_TEXT_CACHE_MAX = 512
_text_cache_lock = threading.Lock()
_text_cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()


def clear_text_cache() -> None:
    with _text_cache_lock:
        _text_cache.clear()


# ---------- device ----------

def device_diagnosis() -> dict:
    """Distinguish "CPU-only torch build" from "GPU present but driver/CUDA
    issue" from "no GPU at all". On Windows, `pip install torch` silently
    installs the CPU wheel by default — that is by far the most common
    reason someone with a real NVIDIA GPU still sees no CUDA acceleration,
    and it looks identical to "no GPU" unless we check for it explicitly."""
    import torch
    # torch_build = which wheel is installed (the CPU wheel has torch.version.cuda
    # is None); distinct from whether CUDA is usable right now.
    torch_build = "cuda" if torch.version.cuda is not None else "cpu"
    base = {"torch_version": torch.__version__, "torch_build": torch_build,
            "torch_cuda": torch.version.cuda}
    if torch.cuda.is_available():
        return {**base, "device": "cuda", "message": None,
                "gpu_name": torch.cuda.get_device_name(0)}
    has_nv = shutil.which("nvidia-smi") is not None
    cpu_build = torch.version.cuda is None
    if has_nv and cpu_build:
        return {**base, "device": "cpu", "gpu_name": None, "message":
                tr("偵測到 NVIDIA GPU,但目前安裝的是 CPU 版 PyTorch(索引速度會慢 20–40 倍)。"
                   "執行 install-gpu.bat 安裝 GPU 版即可加速。")}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if has_nv and visible is not None:
        # Checked before the driver message, because it produces exactly the
        # same symptom and is far cheaper to rule out. A stale GPU UUID left
        # in this variable by an earlier driver install hides every device,
        # and the old wording sent the user off to reinstall drivers that were
        # never the problem. This has cost this project two debugging sessions.
        return {**base, "device": "cpu", "gpu_name": None,
                "cuda_visible_devices": visible, "message":
                tr("環境變數 CUDA_VISIBLE_DEVICES 目前是「{value}」,"
                   "而 PyTorch 看不到任何 GPU。這個變數如果留著舊的 GPU UUID 或空值,"
                   "就會把所有顯示卡藏起來,症狀和驅動問題一模一樣。"
                   "先清掉這個變數再重開,若仍無效才需要檢查驅動。",
                   value=visible or tr("(空字串)"))}
    if has_nv:
        return {**base, "device": "cpu", "gpu_name": None, "message":
                tr("PyTorch 已內建 CUDA 支援但初始化失敗,多半是 NVIDIA 顯示卡驅動過舊 — 請更新驅動。")}
    return {**base, "device": "cpu", "gpu_name": None, "message": None}


def get_device() -> str:
    if _device_override:
        return _device_override
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_device_override(device: str | None) -> None:
    global _device_override
    if device not in (None, "cuda", "cpu"):
        raise ValueError("device must be 'cuda', 'cpu' or None")
    _device_override = device


def _cache_capacity() -> int:
    return 3 if get_device() == "cuda" else 1


def batch_size_for(key: str) -> int:
    heavy = not MODEL_REGISTRY[key]["cpu_friendly"]
    if get_device() == "cuda":
        return 32 if heavy else 64
    return 4 if heavy else 8


def _cap_cpu_threads(torch) -> None:
    global _threads_capped
    if _threads_capped:
        return
    n = max(1, (os.cpu_count() or 4) - 2)
    torch.set_num_threads(n)
    _threads_capped = True


# ---------- settings-backed enabled/primary model selection ----------

def enabled_models() -> list[str]:
    raw = db.get_setting("enabled_models")
    if raw:
        keys = [k for k in raw.split(",") if k in MODEL_REGISTRY]
        if keys:
            return keys
    return [DEFAULT_PRIMARY]


def set_enabled_models(keys: list[str]) -> None:
    keys = [k for k in keys if k in MODEL_REGISTRY]
    if not keys:
        raise ValueError("at least one model must stay enabled")
    db.set_setting("enabled_models", ",".join(keys))
    if primary_model() not in keys:
        set_primary_model(keys[0])


def primary_model() -> str:
    p = db.get_setting("primary_model", DEFAULT_PRIMARY)
    return p if p in MODEL_REGISTRY else DEFAULT_PRIMARY


def retire_removed_models() -> str | None:
    """Move a library off a retired model. Returns the model it now needs
    backfilled and switched to, or None when nothing used a retired model.

    "Used" = the stored primary is retired, or there is no stored primary
    (the old default applied) and the library has vectors from a retired
    model. The caller queues the backfill and the switch_primary retrain."""
    stored = db.get_setting("primary_model")
    if stored is None:
        marks = ",".join("?" * len(RETIRED_MODELS))
        implicit = db.query(f"SELECT 1 FROM embeddings WHERE model IN ({marks}) LIMIT 1",
                            tuple(RETIRED_MODELS))
        if not implicit:
            return None
    elif stored not in RETIRED_MODELS:
        return None
    keep = enabled_models() if db.get_setting("enabled_models") else []
    target = keep[0] if keep else DEFAULT_PRIMARY
    db.set_setting("enabled_models", ",".join(keep or [target]))
    return target


def set_primary_model(key: str) -> None:
    if key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {key}")
    if key not in enabled_models():
        raise ValueError("model must be enabled before it can be made primary")
    db.set_setting("primary_model", key)
    from . import model_residency
    model_residency.request_preload("clip")


# ---------- loading & inference ----------

@contextmanager
def loading_marker(name: str):
    """Mark ``name`` as loading for the duration of the block."""
    with _loading_lock:
        _loading[name] = _loading.get(name, 0) + 1
    try:
        yield
    finally:
        with _loading_lock:
            left = _loading.get(name, 1) - 1
            if left > 0:
                _loading[name] = left
            else:
                _loading.pop(name, None)


def loading_now() -> list[str]:
    with _loading_lock:
        return sorted(_loading)


def _load(key: str) -> dict:
    if key not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {key}")
    with _lock:
        if key in _loaded:
            _load_order.remove(key)
            _load_order.append(key)
            _last_used[key] = time.monotonic()
            return _loaded[key]
        import torch
        import open_clip

        _cap_cpu_threads(torch)
        spec = MODEL_REGISTRY[key]
        device = get_device()
        with loading_marker(key):
            model, _, preprocess = open_clip.create_model_and_transforms(
                spec["open_clip_name"], pretrained=spec["pretrained"],
                cache_dir=str(db.MODELS_DIR))
            model.eval().to(device)
            tokenizer = open_clip.get_tokenizer(spec["open_clip_name"])
        entry = {"model": model, "preprocess": preprocess,
                 "tokenizer": tokenizer, "device": device, "torch": torch}
        _loaded[key] = entry
        _load_order.append(key)
        _last_used[key] = time.monotonic()
        while len(_load_order) > _cache_capacity():
            evict = next((candidate for candidate in _load_order
                          if candidate != key and not _active.get(candidate)), None)
            if evict is None:
                break
            _load_order.remove(evict)
            del _loaded[evict]
            _last_used.pop(evict, None)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return entry

def _acquire(key: str) -> dict:
    with _lock:
        entry = _load(key)
        _active[key] = _active.get(key, 0) + 1
        return entry


def _release(key: str) -> None:
    with _lock:
        remaining = _active.get(key, 1) - 1
        if remaining > 0:
            _active[key] = remaining
        else:
            _active.pop(key, None)
        _last_used[key] = time.monotonic()


def has_room() -> bool:
    """Whether one more checkpoint fits without evicting another."""
    with _lock:
        return len(_loaded) < _cache_capacity()


def unload_idle(max_idle_seconds: float, *, now: float | None = None,
                keep: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """Release inactive CLIP checkpoints while retaining their disk cache.

    ``keep`` lists checkpoints that stay resident however long they idle."""
    if max_idle_seconds <= 0:
        return []
    cutoff = (time.monotonic() if now is None else now) - max_idle_seconds
    unloaded: list[str] = []
    torch = None
    with _lock:
        for key in list(_load_order):
            if (key in keep or _active.get(key)
                    or _last_used.get(key, float("inf")) > cutoff):
                continue
            entry = _loaded.pop(key, None)
            _load_order.remove(key)
            _last_used.pop(key, None)
            if entry is not None:
                torch = entry.get("torch") or torch
                unloaded.append(key)
    if unloaded:
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return unloaded


def start_lifecycle_manager() -> None:
    """Preload and release search models per model_residency's policy."""
    global _lifecycle_stop, _lifecycle_thread
    with _lock:
        if _lifecycle_thread is not None and _lifecycle_thread.is_alive():
            return
        stop = threading.Event()
        _lifecycle_stop = stop

        def run() -> None:
            try:
                from . import model_residency
                while not stop.wait(model_residency.TICK_SECONDS):
                    try:
                        model_residency.tick()
                    except Exception:
                        _log.exception("Model residency tick failed")
            finally:
                # The lifecycle thread may have opened the legacy SQLite
                # connection while checking onboarding/model state. It owns
                # that connection and must close it itself before join lets
                # the application release its writer lock.
                close_current_thread = getattr(db, "close_current_thread", None)
                if close_current_thread is not None:
                    close_current_thread()

        thread = threading.Thread(
            target=run, name="model-lifecycle", daemon=True)
        _lifecycle_thread = thread
        try:
            thread.start()
        except BaseException:
            # A thread-start failure has no running owner to join. Roll back
            # the lifecycle state so startup cleanup can release the writer
            # lock and a later bootstrap can retry cleanly.
            _lifecycle_stop = None
            _lifecycle_thread = None
            raise


def stop_lifecycle_manager() -> bool:
    global _lifecycle_stop, _lifecycle_thread
    stop, thread = _lifecycle_stop, _lifecycle_thread
    if stop is not None:
        stop.set()
    if thread is not None and (thread.ident is not None or thread.is_alive()):
        # Do not return while a warm-up thread still owns a DB connection or
        # model lease. The production lifespan releases the library writer
        # lock only after this join completes.
        thread.join()
    joined = thread is None or not thread.is_alive()
    _lifecycle_stop = None
    _lifecycle_thread = None
    return joined



def is_loaded(key: str) -> bool:
    return key in _loaded


def load_with_progress(key: str, progress_cb=None) -> dict:
    """Load a model, reporting download/load progress through progress_cb.

    open_clip downloads the checkpoint lazily on first load; there is no
    official byte-level callback, so progress is estimated by watching the
    HF cache directory grow against the model's approximate size. When the
    weights are already cached this finishes near-instantly (bytes barely
    move) and simply reads as "Loading model", which is the honest message for
    both the first-run download and every subsequent in-memory load."""
    if key in _loaded or progress_cb is None:
        return _load(key)
    approx_mb = float(MODEL_REGISTRY[key].get("approx_download_mb", 600))
    # The watcher owns a thread-local DB connection.  A timeout here can let
    # the caller return (and the process writer lock be released) while the
    # watcher is still running its final progress callback.
    with util.watch_dir_bytes(
        db.MODELS_DIR,
        approx_mb,
        key,
        progress_cb,
        close_db_thread=True,
        join_timeout=None,
    ):
        return _load(key)


def embed_images(key: str, images: list[Image.Image]) -> np.ndarray:
    """Return L2-normalized float32 embeddings, shape (n, dim)."""
    s = _acquire(key)
    try:
        torch = s["torch"]
        batch = torch.stack([s["preprocess"](img) for img in images]).to(s["device"])
        with torch.no_grad():
            feats = s["model"].encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)
    finally:
        _release(key)


def embed_text(key: str, text: str) -> np.ndarray:
    """Return one L2-normalized float32 embedding, shape (dim,)."""
    cache_key = (key, text)
    with _text_cache_lock:
        cached = _text_cache.get(cache_key)
        if cached is not None:
            _text_cache.move_to_end(cache_key)
            return cached.copy()
    s = _acquire(key)
    try:
        torch = s["torch"]
        tokens = s["tokenizer"]([text]).to(s["device"])
        with torch.no_grad():
            feats = s["model"].encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        vec = feats.cpu().numpy().astype(np.float32)[0]
    finally:
        _release(key)
    with _text_cache_lock:
        _text_cache[cache_key] = vec.copy()
        _text_cache.move_to_end(cache_key)
        while len(_text_cache) > _TEXT_CACHE_MAX:
            _text_cache.popitem(last=False)
    return vec
