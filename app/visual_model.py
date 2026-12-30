"""DINOv2 wrapper: a pure image-image visual-similarity embedding space.

Why a separate module instead of another entry in models.MODEL_REGISTRY:
DINOv2 is self-supervised and has **no text encoder**. CLIP's image tower is
trained by a text-image contrastive loss, so its nearest neighbors capture
"what could you call this" (semantic) but lose "what does this look like"
(composition, pose, texture, palette, style, near-duplicates with variation).
DINOv2 is trained purely on visual structure and is the stronger choice for
open-set image-to-image retrieval — but because it can't embed text, it must
never sit in the CLIP registry (which assumes embed_text, primary selection,
and classifier training). It lives here and only feeds the visual-similarity path.

Vectors are stored in the same `embeddings` table under a reserved model key
(VISUAL_MODEL_KEY), which enabled_models()/MODEL_REGISTRY never list, so this
space stays invisible to text search and classifier training while reusing
embedding_matrix()/the scan pipeline unchanged.
"""
import os
import threading
import time
from contextlib import contextmanager

import numpy as np
from PIL import Image

from . import db, licenses, util
from .i18n import N_

# key -> HuggingFace id + metadata. The key is what lands in embeddings.model.
VISUAL_MODELS: dict[str, dict] = {
    "dinov2-base": {"hf_id": "facebook/dinov2-base", "dim": 768,
                    "approx_download_mb": 350, "note": N_("DINOv2 ViT-B/14・視覺相似品質檔"),
                    "license": licenses.APACHE_2},
}
# Env var seeds the *initial* default only; the live choice is a DB setting.
DEFAULT_VISUAL_MODEL = os.environ.get("LIS_VISUAL_MODEL", "dinov2-base")
if DEFAULT_VISUAL_MODEL not in VISUAL_MODELS:
    DEFAULT_VISUAL_MODEL = "dinov2-base"
DISABLED_KEY = "off"

_lock = threading.Lock()
_state: dict = {}
# Idle eviction tracking (see model_residency): last-used timestamp and active call count.
_last_used: float = 0.0
_active = 0


def active_key() -> str:
    """Resolve legacy selections, including off, to the supported model."""
    k = db.get_setting("visual_model", DEFAULT_VISUAL_MODEL)
    return k if k in VISUAL_MODELS else DEFAULT_VISUAL_MODEL


def selected_key() -> str:
    """UI-facing selection."""
    return active_key()


def set_active_key(key: str) -> None:
    if key not in VISUAL_MODELS:
        raise ValueError(f"unknown visual model {key}")
    db.set_setting("visual_model", key)
    from . import model_residency
    model_residency.request_preload("dino")


def unload() -> None:
    """Release the in-memory DINO checkpoint without deleting cached model
    files or any vectors. Re-enabling a model is therefore a true hot plug."""
    with _lock:
        had_torch = _state.get("torch")
        _state.clear()
    if had_torch is not None:
        try:
            import gc
            gc.collect()
            if had_torch.cuda.is_available():
                had_torch.cuda.empty_cache()
        except Exception:
            pass


def unload_idle(max_idle_seconds: float, *, now: float | None = None) -> bool:
    """Release the checkpoint after ``max_idle_seconds`` without use."""
    if max_idle_seconds <= 0:
        return False
    with _lock:
        if "model" not in _state or _active:
            return False
        if (time.monotonic() if now is None else now) - _last_used < max_idle_seconds:
            return False
    unload()
    return True


@contextmanager
def _lease():
    global _active, _last_used
    with _lock:
        _active += 1
    try:
        yield
    finally:
        with _lock:
            _active -= 1
            _last_used = time.monotonic()


def _load(key: str | None = None) -> dict:
    global _last_used
    key = key or active_key()
    if key is None:
        raise RuntimeError("DINOv2 is disabled")
    if key not in VISUAL_MODELS:
        raise ValueError(f"unknown visual model {key}")
    with _lock:
        if _state.get("key") != key:   # switched models → drop the old one
            _state.clear()
        _last_used = time.monotonic()
        if "model" not in _state:
            import torch
            from transformers import AutoImageProcessor, AutoModel

            from . import models as clip_models  # reuse device override + thread cap
            clip_models._cap_cpu_threads(torch)
            device = clip_models.get_device()
            hf_id = VISUAL_MODELS[key]["hf_id"]
            with clip_models.loading_marker(key):
                processor = AutoImageProcessor.from_pretrained(
                    hf_id, cache_dir=str(db.MODELS_DIR), backend="torchvision")
                model = AutoModel.from_pretrained(hf_id, cache_dir=str(db.MODELS_DIR))
                model.eval().to(device)
            _state.update(key=key, torch=torch, model=model,
                          processor=processor, device=device)
    return _state


def is_loaded(key: str | None = None) -> bool:
    """True if a DINO model is loaded in memory; when ``key`` is given, it must match that key."""
    return "model" in _state and (key is None or _state.get("key") == key)


def embed_images(images: list[Image.Image], key: str | None = None) -> np.ndarray:
    """Return L2-normalized float32 embeddings, shape (n, dim). Interface
    matches models.embed_images so the indexer treats it the same way."""
    with _lease():
        return _embed_images(images, key)


def _embed_images(images: list[Image.Image], key: str | None) -> np.ndarray:
    s = _load(key)
    torch = s["torch"]
    inputs = s["processor"](images=images, return_tensors="pt").to(s["device"])
    with torch.no_grad():
        out = s["model"](**inputs)
        # pooler_output = CLS token after layernorm; the standard DINOv2
        # retrieval embedding. Fall back to raw CLS if a variant lacks a pooler.
        feats = out.pooler_output if getattr(out, "pooler_output", None) is not None \
            else out.last_hidden_state[:, 0]
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype(np.float32)


def embed_images_with_patches(images: list[Image.Image],
                              key: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """One forward pass returning both the CLS vector and the patch grid.

    ``embed_images`` throws the patch tokens away, but they are what makes the
    scene axis free: masking the person patches and average-pooling the rest
    yields a background embedding without a second forward pass and without
    painting a rectangle into the pixels (a filled/blurred box is itself a
    strong visual structure, so DINO would start matching *person layout*
    instead of the background — see legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md D5).

    Returns (cls (n,dim) L2-normalized, patches (n,gh,gw,dim) raw, geometry).
    ``geometry`` describes the processor's resize/crop and the patch grid so a
    caller can map a bbox in *original image* coordinates onto grid cells.
    """
    with _lease():
        return _embed_images_with_patches(images, key)


def _embed_images_with_patches(images: list[Image.Image],
                               key: str | None) -> tuple[np.ndarray, np.ndarray, dict]:
    s = _load(key)
    torch = s["torch"]
    processor, model = s["processor"], s["model"]
    inputs = processor(images=images, return_tensors="pt").to(s["device"])
    with torch.no_grad():
        out = model(**inputs)
        hidden = out.last_hidden_state                     # (n, 1+prefix+P, dim)
        feats = out.pooler_output if getattr(out, "pooler_output", None) is not None \
            else hidden[:, 0]
        feats = feats / feats.norm(dim=-1, keepdim=True)

    patch = int(getattr(model.config, "patch_size", 14))
    pixel_h, pixel_w = int(inputs["pixel_values"].shape[-2]), int(inputs["pixel_values"].shape[-1])
    gh, gw = pixel_h // patch, pixel_w // patch
    # Take the *trailing* gh*gw tokens: this stays correct for checkpoints that
    # carry register tokens between CLS and the patches.
    tokens = hidden[:, hidden.shape[1] - gh * gw:, :]
    patches = tokens.reshape(tokens.shape[0], gh, gw, tokens.shape[-1])

    size = getattr(processor, "size", None) or {}
    crop = getattr(processor, "crop_size", None) or {}
    geometry = {
        "patch": patch, "grid": (gh, gw),
        "do_resize": bool(getattr(processor, "do_resize", True)),
        "shortest_edge": size.get("shortest_edge"),
        "resize_hw": (size.get("height"), size.get("width")),
        "do_center_crop": bool(getattr(processor, "do_center_crop", True)),
        "crop_hw": (crop.get("height", pixel_h), crop.get("width", pixel_w)),
        "pixel_hw": (pixel_h, pixel_w),
    }
    return (feats.cpu().numpy().astype(np.float32),
            patches.cpu().numpy().astype(np.float32), geometry)


# Below this share of a cell, a garment mask is treated as spill from the
# neighbouring cell rather than as garment. It is a *garment* threshold, not a
# property of the geometry — see ``patch_coverage``.
GARMENT_MIN_PATCH_WEIGHT = 0.20
# Thin straps, chokers or lace can cover 10–19% of every DINO patch without any
# single cell reaching 0.20. Kept strictly above CLOTH_SAM2_EXPOSED_WEIGHT
# (0.08) so down-weighted bare skin never revives through this fallback.
GARMENT_THIN_PATCH_FLOOR = 0.10
# DINOv2's default processor resizes shortest_edge=256 then centre-crops 224.
# Letterboxing non-square garment/silhouette crops with this factor keeps the
# full long edge inside the 224×224 window instead of chopping off top/bottom/sides.
DINO_LETTERBOX_OVERPAD = 256.0 / 224.0


def letterbox_masked_pair(image: Image.Image, mask: np.ndarray,
                          fill: tuple[int, int, int] = (127, 127, 127),
                          overpad: float = DINO_LETTERBOX_OVERPAD
                          ) -> tuple[Image.Image, np.ndarray]:
    """Pad a non-square ``(image, mask)`` onto a centered square canvas.

    Without this, DINOv2's ``shortest_edge=256 → center_crop=224`` chops away
    most of a tall standing silhouette (shoulders/chest and calves/stockings) or
    the left/right cups of a wide top. Padding the mask with zeros at the exact
    same offset ensures the border cells receive zero pooling weight.
    """
    mask_arr = np.asarray(mask)
    w, h = image.size
    if w <= 0 or h <= 0 or (w == h and overpad <= 1.0):
        return image, mask_arr
    if w == h:
        return image, mask_arr
    side = max(w, h, int(np.ceil(max(w, h) * max(1.0, float(overpad)))))
    left = (side - w) // 2
    top = (side - h) // 2
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image.convert("RGB"), (left, top))
    padded_mask = np.zeros((side, side), dtype=mask_arr.dtype)
    padded_mask[top:top + h, left:left + w] = mask_arr
    return canvas, padded_mask


def patch_coverage(mask: np.ndarray, geometry: dict) -> np.ndarray:
    """Fraction of each DINO patch cell covered by an image-space mask.

    Pure geometry: walks the mask through exactly the resize and centre crop
    the processor applied to the pixels, then box-filters it down to the patch
    grid. The result is in [0, 1] with **no threshold applied**. Accepts both
    boolean inclusion masks and float32 soft-weight masks in [0, 1].

    Keeping this separate from any threshold is a correctness requirement, not
    tidiness. The background axis wants ``1 - coverage``; if a foreground
    threshold had already zeroed the cells under 20%, those cells would come
    back out of the complement as *full* background weight, quietly promoting
    every sliver of a person's outline to clean background (never zero low
    foreground weights before taking the complement).
    """
    raw = np.asarray(mask)
    if raw.dtype == np.bool_:
        quantized = raw.astype(np.uint8) * 255
    else:
        quantized = np.round(np.clip(raw.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    image = Image.fromarray(quantized, "L")
    width, height = image.size
    shortest = geometry.get("shortest_edge") if geometry.get("do_resize", True) else None
    resize_h, resize_w = geometry.get("resize_hw", (None, None))
    if shortest:
        scale = float(shortest) / min(width, height)
        target = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    elif resize_h and resize_w:
        target = (int(resize_w), int(resize_h))
    else:
        pixel_h, pixel_w = geometry["pixel_hw"]
        target = (int(pixel_w), int(pixel_h))
    image = image.resize(target, Image.Resampling.NEAREST)
    if geometry.get("do_center_crop", True):
        crop_h, crop_w = geometry["crop_hw"]
        left = (image.width - int(crop_w)) // 2
        top = (image.height - int(crop_h)) // 2
        image = image.crop((left, top, left + int(crop_w), top + int(crop_h)))
    gh, gw = geometry["grid"]
    # BOX yields the fraction of masked pixels represented by each DINO cell.
    coverage = np.asarray(image.resize((gw, gh), Image.Resampling.BOX),
                          dtype=np.float32) / 255.0
    return np.clip(coverage, 0.0, 1.0)


def _mask_patch_weights(mask: np.ndarray, geometry: dict,
                        min_weight: float = GARMENT_MIN_PATCH_WEIGHT) -> np.ndarray:
    """``patch_coverage`` with the garment axis' small-sliver cut applied."""
    raw = patch_coverage(mask, geometry)
    weights = raw.copy()
    weights[weights < min_weight] = 0.0
    if float(weights.sum()) <= 0.0 and min_weight > GARMENT_THIN_PATCH_FLOOR:
        thin = raw.copy()
        thin[thin < GARMENT_THIN_PATCH_FLOOR] = 0.0
        return thin
    return weights


def embed_masked_images(images: list[Image.Image], masks: list[np.ndarray],
                        key: str | None = None) -> list[np.ndarray | None]:
    """DINO garment vectors pooled only from patches covered by each mask.

    Non-square crops are letterboxed onto a square canvas together with their
    masks so DINOv2's centre crop preserves the full garment or silhouette
    extent. A weighted patch mean keeps boundary cells proportional instead of
    letting one sliver of sleeve give a mostly-skin patch full voting power.
    ``None`` means no usable garment patch survived.
    """
    if len(images) != len(masks):
        raise ValueError("images and masks must have the same length")
    if not images:
        return []
    prepared_images: list[Image.Image] = []
    prepared_masks: list[np.ndarray] = []
    for img, mask in zip(images, masks):
        p_img, p_mask = letterbox_masked_pair(img, mask)
        prepared_images.append(p_img)
        prepared_masks.append(p_mask)
    _, patches, geometry = embed_images_with_patches(prepared_images, key=key)
    vectors: list[np.ndarray | None] = []
    for tokens, mask in zip(patches, prepared_masks):
        weights = _mask_patch_weights(mask, geometry)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0:
            vectors.append(None)
            continue
        pooled = (tokens * weights[..., None]).sum(axis=(0, 1)) / total
        norm = float(np.linalg.norm(pooled))
        vectors.append((pooled / norm).astype(np.float32)
                       if np.isfinite(norm) and norm > 0 else None)
    return vectors


def indexed_count(key: str | None = None) -> int:
    key = key or active_key()
    if key is None:
        return 0
    row = db.query("SELECT COUNT(*) c FROM embeddings e JOIN images i ON i.id=e.image_id "
                   "WHERE e.model=? AND i.missing=0 AND i.indexed_at IS NOT NULL", (key,))
    return row[0]["c"]


def load_with_progress(progress_cb=None, key: str | None = None) -> dict:
    """Load the active DINOv2 checkpoint, reporting first-run download progress
    by watching the HF cache grow (transformers has no byte-level callback) —
    mirrors models.load_with_progress so the scan UI shows one honest
    "loading model" bar for both first download and every later in-memory load."""
    key = key or active_key()
    if key is None:
        raise RuntimeError("DINOv2 is disabled")
    if _state.get("key") == key and "model" in _state or progress_cb is None:
        return _load(key)
    approx_mb = float(VISUAL_MODELS[key].get("approx_download_mb", 100))
    with util.watch_dir_bytes(
        db.MODELS_DIR,
        approx_mb,
        key,
        progress_cb,
        close_db_thread=False,
        join_timeout=1,
    ):
        return _load(key)


def status() -> dict:
    from . import i18n, jobs, licenses

    total = db.query(
        "SELECT COUNT(*) c FROM images WHERE missing=0 AND indexed_at IS NOT NULL")[0]["c"]
    active = selected_key()
    models_list = [{
        "key": key,
        "note": i18n.tr(spec["note"]),
        "dim": spec["dim"],
        "approx_download_mb": spec.get("approx_download_mb"),
        "license": licenses.localized(spec["license"]),
        "indexed": indexed_count(key),   # retained even when not active
        "active": key == active,
    } for key, spec in VISUAL_MODELS.items()]
    return {
        "active": active,
        "enabled": active != DISABLED_KEY,
        "total": total,
        "models": models_list,
        "job": jobs.get_latest("backfill_visual"),
    }
