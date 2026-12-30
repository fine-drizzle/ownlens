"""SAM 2.1 promptable segmentation — the person-silhouette backend.

This is the model half only: it turns *prompts* (boxes, points) into pixel
masks and says how confident it was. It has no idea what a person is, and it
deliberately never looks at the database. Deciding which prompts to send, which
masks to accept and what a mask is allowed to mean lives in
``app/person_masks.py``.

Why SAM2 rather than Sapiens2 (which this project used to vendor): Sapiens2's
licence restricts use with sexual content, which this project supports, while
SAM 2.1 ships its weights *and* code under Apache-2.0
(``docs/MODEL-LICENSES.md``).

Two behaviours here are contracts, not implementation details:

* **No silent CPU fallback.** ``resolve_device`` raises when CUDA was expected
  and is missing, because a 30× slowdown that nobody was told about has already
  cost this project one backfill (GPU failures must never silently fall back to
  CPU). CPU is a choice the caller makes explicitly.
* **Masks come back in original-image pixel coordinates.** The processor's
  1024×1024 letterbox and its inverse both live inside ``segment``; no caller
  should ever have to redo that arithmetic, because a geometry mistake here
  silently produces a plausible-looking mask of the wrong region.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PIL import Image

from . import db, licenses, util
from .i18n import N_, tr

# One model, pinned: start with a single fixed size (facebook/sam2.1-hiera-small)
# rather than tuning multiple sizes at once, which would make quality metrics
# ambiguous about which checkpoint produced them.
MODEL_KEY = "sam2.1-hiera-small"
MODEL: dict = {
    "key": MODEL_KEY,
    "hf_id": "facebook/sam2.1-hiera-small",
    # Pinned so a re-index cannot silently change what "the same model" means.
    "revision": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "weights_file": "model.safetensors",
    "weights_sha256": "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
    "weights_bytes": 184305280,
    # Only the safetensors copy plus the small configs; the repo also carries a
    # 184 MB `.pt` of the same weights for the original SAM2 codebase.
    "approx_download_mb": 177,
    "name": "SAM 2.1 Hiera Small",
    "note": N_("人物輪廓・Apache-2.0"),
    "license": licenses.APACHE_2,
}

# Files ``Sam2Model.from_pretrained`` actually reads. Without this the snapshot
# also pulls sam2.1_hiera_small.pt — the same weights again, for a codebase we
# do not use.
_ALLOW_PATTERNS = ["*.json", "model.safetensors"]

# Bumped when anything that changes the *meaning* of a stored mask changes:
# the checkpoint, the processor geometry, or the prompt construction. Stored
# alongside every derived artifact so a mixed index is detectable rather than
# merely wrong.  r2 (2026-09-30): person_masks also tries a joints+torso prompt
# set per person and keeps the larger ready mask.  r3 (same day): every
# multimask granularity of both sets competes, not just the top-scored one.
RECIPE_VERSION = 3
MODEL_VERSION = f"{MODEL_KEY}@{MODEL['revision'][:12]}/r{RECIPE_VERSION}"

# transformers floor: SAM2 landed in 4.56.0. Checked at load time so the error
# names the cause instead of surfacing as "cannot import name Sam2Model".
MIN_TRANSFORMERS = (4, 56, 0)

_lock = threading.Lock()
_state: dict = {}


class Sam2Unavailable(RuntimeError):
    """SAM2 cannot run: missing Transformers support, weights, or device."""


# ---------- device policy ----------

def device_setting() -> str:
    """``auto`` | ``cuda`` | ``cpu`` — persisted, defaults to ``auto``."""
    value = db.get_setting("sam2_device", "auto")
    return value if value in ("auto", "cuda", "cpu") else "auto"


def set_device_setting(value: str) -> None:
    if value not in ("auto", "cuda", "cpu"):
        raise ValueError(f"unknown sam2 device: {value}")
    db.set_setting("sam2_device", value)


def resolve_device(requested: str | None = None) -> str:
    """Decide the device, and refuse to demote GPU work to CPU in silence.

    ``auto`` means "CUDA, and say so loudly if CUDA is not there". It does not
    mean "whatever happens to work": a library-sized backfill that quietly
    lands on CPU looks like a hang, and the usual cause on this machine is a
    stale ``CUDA_VISIBLE_DEVICES`` holding a GPU UUID from a previous driver
    install, which the message names directly.
    """
    import os

    import torch

    mode = requested or device_setting()
    available = torch.cuda.is_available()
    if mode == "cpu":
        return "cpu"
    if available:
        return "cuda"
    if mode == "cuda":
        raise Sam2Unavailable(
            tr("指定用 CUDA 但 torch 看不到任何 GPU。CUDA_VISIBLE_DEVICES={value};"
               "舊的 GPU UUID 會讓 torch.cuda.is_available() 變成 False。",
               value=os.environ.get('CUDA_VISIBLE_DEVICES', tr('<未設定>'))))
    raise Sam2Unavailable(
        tr("找不到可用的 CUDA 裝置。SAM2 在 CPU 上大約慢一個數量級,"
           "所以不自動改跑 CPU —— 要用 CPU 請明確把 sam2_device 設成 cpu。"
           "(CUDA_VISIBLE_DEVICES={value})",
           value=os.environ.get('CUDA_VISIBLE_DEVICES', tr('<未設定>'))))


# ---------- availability & download ----------

def transformers_version() -> tuple[int, ...]:
    import transformers
    parts = []
    for chunk in transformers.__version__.split(".")[:3]:
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def supported() -> bool:
    """True when the installed Transformers can build a SAM2 model at all."""
    try:
        return transformers_version() >= MIN_TRANSFORMERS
    except Exception:
        return False


def _require_support() -> None:
    if not supported():
        import transformers
        raise Sam2Unavailable(
            tr("transformers {version} 沒有 SAM2;需要 >= {required}。",
               version=transformers.__version__,
               required='.'.join(str(v) for v in MIN_TRANSFORMERS)))


def is_downloaded() -> bool:
    """True when the pinned snapshot's files are present on disk.

    Deliberately a cheap file check rather than a trial ``from_pretrained``:
    ``status()`` calls this on every settings poll, and a trial load inside a
    bare ``except`` would also report a *corrupt* cache as "not downloaded",
    hiding the real error behind an offer to re-download 177 MB. Use
    :func:`validate` when the distinction matters.
    """
    snapshot = db.MODELS_DIR / _repo_dirname() / "snapshots" / MODEL["revision"]
    if not snapshot.is_dir():
        return False
    return (snapshot / MODEL["weights_file"]).exists() \
        and (snapshot / "preprocessor_config.json").exists()


def validate() -> tuple[bool, str | None]:
    """Actually build the processor. ``(ok, error)`` — the error is kept."""
    if not supported():
        import transformers
        return False, tr("transformers {version} 沒有 SAM2", version=transformers.__version__)
    try:
        from transformers import Sam2Processor
        Sam2Processor.from_pretrained(
            MODEL["hf_id"], revision=MODEL["revision"],
            cache_dir=str(db.MODELS_DIR), local_files_only=True)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _repo_dirname() -> str:
    return "models--" + MODEL["hf_id"].replace("/", "--")


def download(progress_cb=None) -> str:
    """Fetch the pinned snapshot. Explicit: nothing calls this implicitly."""
    _require_support()
    return util.hf_snapshot_download(
        MODEL["hf_id"],
        MODEL["revision"],
        db.MODELS_DIR,
        _ALLOW_PATTERNS,
        progress_cb,
        model_key=MODEL_KEY,
        approx_mb=float(MODEL["approx_download_mb"]),
    )


# ---------- model lifecycle ----------

def is_loaded() -> bool:
    return bool(_state)


def unload() -> None:
    global _state
    with _lock:
        state = _state
        _state = {}
    if not state:
        return
    del state
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def load(device: str | None = None, allow_download: bool = False) -> dict:
    """Load the pinned checkpoint onto the resolved device.

    The build happens **inside** the lock. Building outside it and publishing
    afterwards let two callers each allocate a full model: on a 6 GB card
    already holding DINO and CLIP, two SAM2 copies at ~1.4 GB each is where an
    OOM comes from, and the loser's model is orphaned while a caller still
    holds it, so a later ``unload()`` frees nothing.
    """
    _require_support()
    target = resolve_device(device)
    with _lock:
        if _state and _state["device"] == target:
            return _state
        import torch
        from transformers import Sam2Model, Sam2Processor

        kwargs = {"revision": MODEL["revision"], "cache_dir": str(db.MODELS_DIR)}
        if not allow_download:
            kwargs["local_files_only"] = True
        try:
            processor = Sam2Processor.from_pretrained(MODEL["hf_id"], **kwargs)
            # The checkpoint's config declares model_type "sam2_video";
            # Transformers warns about instantiating a "sam2" from it. That is
            # expected — the image model is a strict subset of the video one
            # and this project has no use for the streaming memory.
            model = Sam2Model.from_pretrained(MODEL["hf_id"], **kwargs)
        except OSError as exc:
            raise Sam2Unavailable(
                tr("SAM2 權重尚未下載到 {dir}:{reason}", dir=db.MODELS_DIR, reason=exc)) from exc
        model.eval().to(target)
        _state.clear()
        _state.update(model=model, processor=processor, device=target,
                      torch=torch, version=MODEL_VERSION)
        return dict(_state)


# ---------- inference ----------

def _pad_points(points: list[list[tuple[float, float]]],
                labels: list[list[int]]) -> tuple[list, list]:
    """Make every object carry the same number of prompt points.

    The processor accepts ragged input and pads it, but padding semantics are
    an implementation detail of Transformers and getting them wrong turns a
    filler point into a *negative* prompt that eats part of the mask. Repeating
    an object's own first positive point is padding whose meaning cannot drift.
    """
    width = max((len(p) for p in points), default=0)
    if width == 0:
        return [], []
    padded_points, padded_labels = [], []
    for obj_points, obj_labels in zip(points, labels):
        if not obj_points:
            # No usable point for this object: repeating a neutral centre point
            # is not safe, so the caller must supply at least one itself.
            raise ValueError("every object needs at least one prompt point")
        # Find a *positive* to repeat rather than trusting position 0. The
        # filler must not be able to become a negative prompt: padding a short
        # list up to the batch width would then multiply a "not this object"
        # constraint the caller never asked for.
        filler = next((index for index, label in enumerate(obj_labels) if label == 1), None)
        if filler is None:
            raise ValueError("every object needs at least one positive prompt point")
        pad = width - len(obj_points)
        padded_points.append(list(obj_points) + [obj_points[filler]] * pad)
        padded_labels.append(list(obj_labels) + [1] * pad)
    return padded_points, padded_labels


def segment(image: Image.Image, *,
            boxes: list[tuple[float, float, float, float]] | None = None,
            points: list[list[tuple[float, float]]] | None = None,
            point_labels: list[list[int]] | None = None,
            device: str | None = None,
            multimask: bool = False) -> dict:
    """Segment one image with one prompt set per object.

    ``boxes`` are ``(x0, y0, x1, y1)`` in **original image pixels**; ``points``
    are per-object lists of ``(x, y)`` in the same frame, with ``point_labels``
    1 for "inside this object" and 0 for "outside".

    Returns ``{"masks": [bool HxW, ...], "scores": [float, ...], "device",
    "seconds", "version"}`` with one entry per object, in the order given.
    Masks are in original-image coordinates.

    With ``multimask`` SAM2 answers each object at three granularities; the
    result then also carries ``candidates`` / ``candidate_scores`` (per object,
    every granularity) so the caller can choose by its own rule. ``masks`` is
    still the best-scoring one.
    """
    if not boxes and not points:
        raise ValueError("segment needs at least one box or point prompt")
    state = load(device)
    torch = state["torch"]
    processor, model = state["processor"], state["model"]

    count = len(boxes) if boxes else len(points or [])
    kwargs: dict = {}
    if boxes:
        kwargs["input_boxes"] = [[list(map(float, box)) for box in boxes]]
    if points:
        if point_labels is None:
            point_labels = [[1] * len(obj) for obj in points]
        if len(points) != count or len(point_labels) != count:
            raise ValueError("boxes, points and labels must describe the same objects")
        padded_points, padded_labels = _pad_points(points, point_labels)
        kwargs["input_points"] = [[[list(map(float, pt)) for pt in obj]
                                   for obj in padded_points]]
        kwargs["input_labels"] = [[list(map(int, obj)) for obj in padded_labels]]

    inputs = processor(images=image, return_tensors="pt", **kwargs).to(state["device"])
    started = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=multimask)
    processed = processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
    elapsed = time.perf_counter() - started

    scores = outputs.iou_scores.detach().cpu().numpy().reshape(count, -1)
    masks: list[np.ndarray] = []
    best: list[float] = []
    # ``processed`` is (objects, masks_per_object, H, W). Slice first, copy
    # second: converting the whole tensor would materialise every candidate
    # mask at full resolution, and the kept masks would be views pinning the
    # discarded ones alive for as long as the caller holds them.
    candidates: list[list[np.ndarray]] = []
    for index in range(count):
        object_scores = scores[index]
        choice = int(np.argmax(object_scores))
        if multimask:
            candidates.append([np.array(processed[index][k], dtype=bool, copy=True)
                               for k in range(len(object_scores))])
            masks.append(candidates[-1][choice])
        else:
            masks.append(np.array(processed[index][choice], dtype=bool, copy=True))
        best.append(float(object_scores[choice]))
    out = {"masks": masks, "scores": best, "device": state["device"],
           "seconds": round(elapsed, 3), "version": MODEL_VERSION,
           "image_size": (image.height, image.width)}
    if multimask:
        out["candidates"] = candidates
        out["candidate_scores"] = [[float(v) for v in row] for row in scores]
    return out


def status() -> dict:
    """Everything the settings page needs to describe this model honestly."""
    import os
    return {
        "key": MODEL_KEY,
        **{k: v for k, v in MODEL.items() if k != "key"},
        "version": MODEL_VERSION,
        "supported": supported(),
        "downloaded": is_downloaded(),
        "loaded": is_loaded(),
        "device_setting": device_setting(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
