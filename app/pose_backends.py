"""Multi-model comparison backend for pose analysis.

This module serves visual comparison only: it runs the selected model on a
single image and returns skeleton coordinates **without writing to
pose_instances or affecting existing indexes and search**. It lets you compare
how well each model size handles side views and extreme poses before switching
the indexing model.

Model downloads and session caching reuse app/pose.py — the indexing pipeline
implementation — so both paths share the same weights and download policy and
the skeleton shown in the panel always matches what indexing produces.

Detection parameters (num_poses / min_detection_confidence) intentionally reuse
pose_config.yaml so the preview reflects what rebuilding the index with that
model would produce.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PIL import Image

from . import licenses, pose, util
from .i18n import tr

# Halpe-26 edges. Relative to COCO-17 it adds 17=head / 18=neck / 19=hip center
# and foot points (20-25: big toe / small toe / heel), so the 14-bone descriptor
# no longer needs interpolated midpoints.
EDGES_HALPE26 = [
    (15, 13), (13, 11), (11, 19), (16, 14), (14, 12), (12, 19),
    (17, 18), (18, 19), (18, 5), (5, 7), (7, 9), (18, 6), (6, 8), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (15, 20), (15, 22), (15, 24), (16, 21), (16, 23), (16, 25),
]

BACKENDS = {
    "rtmpose_m": {"label": "RTMPose-m (Halpe-26)", "variant": "rtmpose_m"},
    "rtmpose_l": {"label": "RTMPose-l (Halpe-26)", "variant": "rtmpose_l"},
}

_lock = threading.Lock()
_sessions: dict = {}


def model_ready(backend_id: str) -> bool:
    variant = BACKENDS[backend_id]["variant"]
    if not pose._model_path(variant).is_file():
        return False
    if not pose._model_path(pose.DETECTOR_MODEL).is_file():
        return False
    try:
        import rtmlib  # noqa: F401
    except ImportError:
        return False
    return True


def list_backends() -> list[dict]:
    """List of pose models with licence metadata.

    `detector` is included intentionally: every backend first runs the same
    YOLOX person detector, whose licence warrants the most attention (trained
    on non-commercial Human-Art). Showing only RTMPose's licence would make the
    UI look cleaner than it really is.
    """
    return [{"id": bid, "label": spec["label"], "installed": model_ready(bid),
             "license": licenses.localized(pose.MODEL_LICENSES[spec["variant"]]),
             "detector": {"id": pose.DETECTOR_MODEL,
                          "license": licenses.localized(pose.MODEL_LICENSES[pose.DETECTOR_MODEL])}}
            for bid, spec in BACKENDS.items()]


def _detect(rgb: Image.Image, variant: str) -> list[dict]:
    """Run one variant on an already-downscaled image.

    Sessions are cached per variant here rather than reusing pose._detector,
    which only ever holds the one variant named in pose_config.yaml -- the
    whole point of this module is running the OTHER one side by side without
    evicting the indexing pipeline's warm session.
    """
    try:
        from rtmlib import RTMPose, YOLOX
    except ImportError as exc:
        raise RuntimeError(
            tr("RTMPose 需要 rtmlib 套件,請執行 pip install -r requirements.txt")
        ) from exc
    util.prepare_ort_gpu()
    import onnxruntime as ort

    cfg = pose.config()
    num_poses = int(cfg["num_poses"])
    device = ("cuda" if "CUDAExecutionProvider" in ort.get_available_providers()
              else "cpu")
    key = (variant, device)
    with _lock:
        if key not in _sessions:
            det_path = pose._ensure_model(pose.DETECTOR_MODEL)
            pose_path = pose._ensure_model(variant)
            detector = YOLOX(onnx_model=str(det_path), model_input_size=(416, 416),
                             backend="onnxruntime", device=device)
            estimator = RTMPose(onnx_model=str(pose_path), model_input_size=(192, 256),
                                to_openpose=False, backend="onnxruntime", device=device)
            _sessions[key] = (detector, estimator)
        detector, estimator = _sessions[key]

    # rtmlib follows OpenCV's BGR convention; this is the only colour-order conversion needed.
    bgr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[:, :, ::-1])
    h, w = bgr.shape[:2]
    bboxes = pose.person_boxes(detector, bgr, float(cfg["min_detection_confidence"]),
                               num_poses)
    if len(bboxes) == 0:
        return []
    keypoints, scores = estimator(bgr, bboxes=bboxes)

    people = []
    for box, kp, sc in zip(bboxes, keypoints, scores):
        pts = [[round(float(x) / w, 5), round(float(y) / h, 5), round(float(s), 3)]
               for (x, y), s in zip(kp, sc)]
        people.append({
            "bbox": [round(float(box[0]) / w, 5), round(float(box[1]) / h, 5),
                     round(float(box[2]) / w, 5), round(float(box[3]) / h, 5)],
            "score": round(float(np.mean(sc)), 3),
            "keypoints": pts,
        })
    return people


def analyze(rgb: Image.Image, backend_id: str) -> dict:
    """Run the selected model on an EXIF-oriented RGB image and return 0..1 normalised skeletons.

    Downscales to DETECT_MAX_SIDE first (matching pose.detect_image); keypoints
    are normalised so coordinates are unaffected, while elapsed_ms stays comparable."""
    spec = BACKENDS[backend_id]
    small = rgb.copy()
    small.thumbnail((pose.DETECT_MAX_SIDE, pose.DETECT_MAX_SIDE))
    started = time.perf_counter()
    people = _detect(small, spec["variant"])
    elapsed = int((time.perf_counter() - started) * 1000)
    return {"backend": backend_id, "label": spec["label"], "elapsed_ms": elapsed,
            "edges": [list(e) for e in EDGES_HALPE26], "people": people}
