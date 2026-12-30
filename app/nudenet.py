"""NudeNet 640m — a box-level nudity detector; app/nudenet_index.py builds the
exposure index the search filters read on top of it.

Why ~120 lines of our own instead of ``pip install nudenet``: the upstream
package is AGPL-3.0 code, while the model file itself is a plain Ultralytics
YOLOv8 export (its metadata says so).  Decoding such an export is the standard
pipeline — square pad → 1×3×640×640 → (1, 4+18, 8400) → NMS — which this
module implements with numpy on the onnxruntime the project already ships
for RTMPose.  No upstream code is copied; only the numeric conventions are
matched so that results stay comparable with what people report for NudeNet:

  * the crop is padded to a square with black on the right/bottom, resized
    to 640, RGB, scaled to 0–1;
  * a candidate needs class score ≥ 0.2, then class-agnostic NMS keeps boxes
    with score ≥ 0.25 and suppresses overlaps at IoU ≥ 0.45.

What it can and cannot say: the 18 classes are coarse *exposed / covered*
verdicts per body area (breasts, genitalia, buttocks, anus, belly, armpits,
feet, faces).  "FEMALE_BREAST_EXPOSED" is the closest thing in the whole
candidate set to "nipple visible", but it is a box, not a pixel mask, and
there is no class for cleavage, side-boob or sheer fabric.

License: the weights' own metadata declares "AGPL-3.0 License" — see
docs/MODEL-LICENSES.md §1.3 note E.  Experiment only: default off, never
written into any search vector, never redistributed by this repository.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from . import db, downloads, licenses, util
from .i18n import N_

LABELS = (
    "FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED",
    "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE",
    "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)
INPUT_SIZE = 640
# Upstream defaults; kept as constants so the stored boxes are reproducible.
CANDIDATE_SCORE = 0.2
NMS_SCORE = 0.25
NMS_IOU = 0.45

# The release asset behind github.com/…/releases/download/ redirects to a
# login page (the repository's downloads are gated), so the API asset
# endpoint is the only URL that turns into bytes — and only with the
# octet-stream Accept header.
MODEL = {
    "key": "640m",
    "filename": "640m.onnx",
    "url": "https://api.github.com/repos/notAI-tech/NudeNet/releases/assets/176832019",
    "release": "https://github.com/notAI-tech/NudeNet/releases/tag/v3.4-weights",
    "sha256": "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb",
    "size_bytes": 103_538_690,
    "approx_download_mb": 99,
    "note": N_("NudeNet v3.4 640m・18 類露／遮框"),
    "license": licenses.AGPL_3_WEIGHTS,
}
MODEL_DIR = db.MODELS_DIR / "nudenet"

_state: dict = {}
_lock = threading.Lock()


def model_path() -> Path:
    return MODEL_DIR / MODEL["filename"]


def is_downloaded() -> bool:
    path = model_path()
    return path.is_file() and path.stat().st_size > 0


def download(progress_cb=None) -> Path:
    """Fetch the pinned weights into data/models/nudenet (resumable, verified).

    A file already on disk is verified too: the offline model pack copies
    files by hand and never goes through the download path."""
    path = model_path()
    if is_downloaded():
        downloads.verify_installed(path, MODEL["sha256"], MODEL["filename"])
        return path

    def relay(p: dict) -> None:
        if progress_cb and p.get("phase") == "downloading_model":
            total = p.get("download_total") or MODEL["size_bytes"]
            progress_cb({"pct": int(p["downloaded"] / total * 100) if total else 0,
                         "mb_done": p["downloaded"] // (1 << 20), "mb_total": total // (1 << 20)})

    return downloads.fetch(MODEL["url"], path, expected_bytes=MODEL["size_bytes"], sha256=MODEL["sha256"],
                           progress_cb=relay, headers={"Accept": "application/octet-stream"})


def load():
    """Singleton onnxruntime session (CUDA when that provider exists, else CPU)."""
    with _lock:
        session = _state.get("session")
        if session is not None:
            return session
        path = download()
        session, active_provider = util.onnx_session(path)
        _state["session"] = session
        _state["input"] = session.get_inputs()[0].name
        _state["provider"] = active_provider
        return session


def provider() -> str | None:
    return _state.get("provider")


def unload() -> None:
    with _lock:
        _state.clear()


# ---------- pre / post processing ----------

def preprocess(image: Image.Image) -> tuple[np.ndarray, int]:
    """Square-pad (black, right/bottom) and resize to the model input.
    Returns the 1×3×S×S float tensor and the side of the padded square in
    source pixels, which is all that is needed to map boxes back."""
    rgb = image.convert("RGB")
    side = max(rgb.size)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(rgb, (0, 0))
    resized = square.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    data = np.asarray(resized, dtype=np.float32) / 255.0
    return np.ascontiguousarray(data.transpose(2, 0, 1)[None]), side


def nms(boxes: np.ndarray, scores: np.ndarray, score_threshold: float = NMS_SCORE, iou_threshold: float = NMS_IOU) -> list[int]:
    """Class-agnostic greedy NMS over xyxy boxes; returns kept indices in
    descending score order.  Class-agnostic on purpose: an EXPOSED and a
    COVERED box on the same breast are two answers to one question, and only
    the more confident one should survive."""
    return util.nms_boxes(boxes, scores, iou_threshold, score_threshold)


def decode(output: np.ndarray, side: int, width: int, height: int,
           candidate_score: float = CANDIDATE_SCORE, nms_score: float = NMS_SCORE,
           iou_threshold: float = NMS_IOU) -> list[dict]:
    """Turn one (4+18, N) prediction into boxes normalised to the source
    image.  ``side`` is the padded square's size in source pixels."""
    pred = np.asarray(output, dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.shape[0] != 4 + len(LABELS):
        raise ValueError(f"unexpected NudeNet output shape {pred.shape}")
    pred = pred.T  # (N, 22)
    class_scores = pred[:, 4:]
    best = class_scores.argmax(axis=1)
    score = class_scores[np.arange(len(pred)), best]
    keep = score >= candidate_score
    if not keep.any():
        return []
    pred, best, score = pred[keep], best[keep], score[keep]
    scale = side / INPUT_SIZE
    cx, cy, w, h = (pred[:, i] * scale for i in range(4))
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    out = []
    for i in nms(boxes, score, nms_score, iou_threshold):
        x0, y0, x1, y1 = boxes[i]
        x0, x1 = (float(np.clip(v / width, 0.0, 1.0)) for v in (x0, x1))
        y0, y1 = (float(np.clip(v / height, 0.0, 1.0)) for v in (y0, y1))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        out.append({"label": LABELS[int(best[i])], "score": round(float(score[i]), 4),
                    "box": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]})
    return out


def detect(image: Image.Image) -> list[dict]:
    """Boxes for one image, normalised to its own width/height:
    ``[{"label", "score", "box": [x0, y0, x1, y1]}, …]`` in descending score."""
    session = load()
    tensor, side = preprocess(image)
    output = session.run(None, {_state["input"]: tensor})[0]
    return decode(output, side, image.width, image.height)
