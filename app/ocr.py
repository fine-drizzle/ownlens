"""PP-OCRv6 (small) text detection + recognition on the project's onnxruntime.

Why our own ~250 lines instead of ``pip install rapidocr``: the package pulls
in omegaconf (whose current releases need antlr4 built from source — the
binary-only resolver falls back to a 2019 release), colorlog, pyclipper and
shapely, and it downloads models at run time from modelscope on first use.
Both break legacy/docs/PLAN-DISTRIBUTION.md: install failure rate is a first-class
quality metric, and model downloads must be an explicit user action.

The weights are RapidOCR's ONNX exports of PaddleOCR's PP-OCRv6 small models
(Apache-2.0, like PaddleOCR itself).  The pipeline follows RapidOCR 3.9.2's
numeric conventions so results stay comparable:

  * the picture is shrunk to ≤ 2000 px on its long side (multiples of 32);
  * detection resizes so the short side is ≥ 736, normalises (x/255-0.5)/0.5,
    and runs DB post-processing: threshold 0.3, 2×2 dilation, box score ≥ 0.5,
    unclip ratio 1.6;
  * each box is perspective-cropped (rotated 90° when taller than 1.5× its
    width) and recognised at height 48 in batches of 6, CTC-decoded with the
    character list embedded in the model;
  * lines scoring < 0.5 or decoding to whitespace are dropped.

The one deliberate simplification: DB's "unclip" offsets the min-area
rectangle with pyclipper and takes the min-area rectangle of the result
again.  For a rectangle that round-trip is exactly the rectangle grown by the
offset distance on every side, which is what ``_unclip_rect`` computes.

No text-direction classifier (RapidOCR's ``use_cls``): it only fixes text
upside down by 180°, rare in photos, and would be a third model to download.
"""
from __future__ import annotations


import math
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import db, downloads, licenses, util
from .i18n import N_, tr

_BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6"
FILES = {
    "det": {"filename": "PP-OCRv6_det_small.onnx", "url": f"{_BASE}/det/PP-OCRv6_det_small.onnx",
            "sha256": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
            "size_bytes": 9_929_594},
    "rec": {"filename": "PP-OCRv6_rec_small.onnx", "url": f"{_BASE}/rec/PP-OCRv6_rec_small.onnx",
            "sha256": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
            "size_bytes": 21_234_383},
}
MODEL = {
    "key": "ppocrv6-small",
    "release": "https://www.modelscope.cn/models/RapidAI/RapidOCR",
    "approx_download_mb": 30,
    "note": N_("PP-OCRv6 small 偵測＋辨識・中（繁／簡）英日"),
    "license": licenses.APACHE_2,
}
MODEL_DIR = db.MODELS_DIR / "ocr"

# Pipeline constants (RapidOCR 3.9.2 defaults), kept here so stored text is reproducible.
MAX_SIDE = 2000
MIN_SIDE = 30
DET_LIMIT_SIDE = 736
DET_THRESH = 0.3
DET_BOX_THRESH = 0.5
DET_MAX_CANDIDATES = 1000
DET_UNCLIP_RATIO = 1.6
DET_MIN_SIZE = 3
REC_HEIGHT = 48
REC_WIDTH = 320
REC_BATCH = 6
# CUDA only: recognition inputs are padded to these widths so each session
# only ever sees a few shapes.
REC_WIDTHS = (320, 640, 1280, 2560)
TEXT_SCORE = 0.5
_LINE_Y_TOLERANCE = 10

_state: dict = {}
_lock = threading.Lock()


def model_path(part: str) -> Path:
    return MODEL_DIR / FILES[part]["filename"]


def is_downloaded() -> bool:
    return all(model_path(p).is_file() and model_path(p).stat().st_size > 0 for p in FILES)


def download(progress_cb=None) -> None:
    """Fetch both pinned files into data/models/ocr (resumable, verified)."""
    total = sum(f["size_bytes"] for f in FILES.values())
    done_before = 0
    for part, spec in FILES.items():
        path = model_path(part)
        if path.is_file() and path.stat().st_size > 0:
            downloads.verify_installed(path, spec["sha256"], spec["filename"])
            done_before += spec["size_bytes"]
            continue

        def relay(p: dict, base=done_before) -> None:
            if progress_cb and p.get("phase") == "downloading_model":
                got = base + int(p["downloaded"])
                progress_cb({"pct": int(got / total * 100), "mb_done": got // (1 << 20),
                             "mb_total": total // (1 << 20)})

        downloads.fetch(spec["url"], path, expected_bytes=spec["size_bytes"], sha256=spec["sha256"],
                        progress_cb=relay)
        done_before += spec["size_bytes"]


def load() -> None:
    """Both onnxruntime sessions (CUDA when that provider exists, else CPU)."""
    with _lock:
        if _state.get("det") is not None:
            return
        download()

        def make(kind):
            session, _ = util.onnx_session(model_path(kind), cudnn_heuristic=True)
            return session

        det, active_provider = util.onnx_session(model_path("det"), cudnn_heuristic=True)
        rec = make("rec")
        _state["make"], _state["pool"] = make, {}
        chars = rec.get_modelmeta().custom_metadata_map.get("character")
        if not chars:
            raise RuntimeError(tr("OCR 辨識模型缺少內嵌字元表"))
        # CTC: index 0 is blank, the list follows, and a trailing space.
        _state["charset"] = ["blank", *chars.splitlines(), " "]
        _state["det"], _state["rec"] = det, rec
        _state["det_input"] = det.get_inputs()[0].name
        _state["rec_input"] = rec.get_inputs()[0].name
        _state["provider"] = active_provider


def provider() -> str | None:
    return _state.get("provider")


def unload() -> None:
    with _lock:
        _state.clear()


# ---------- geometry helpers ----------

def _resize_32(img: np.ndarray, ratio: float, *, min_side: int = 0) -> np.ndarray | None:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return None
    rh = int(round(int(h * ratio) / 32) * 32)
    rw = int(round(int(w * ratio) / 32) * 32)
    if min_side > 0:
        rh = max(min_side, rh)
        rw = max(min_side, rw)
    if rh <= 0 or rw <= 0:
        return None
    return cv2.resize(img, (rw, rh))


def bound_image(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Shrink to ≤ MAX_SIDE, grow to ≥ MIN_SIDE.  Returns the image and the
    factors that map its coordinates back to the source (source = x * ratio)."""
    h, w = img.shape[:2]
    ratio_h = ratio_w = 1.0
    if max(h, w) > MAX_SIDE:
        img = _resize_32(img, MAX_SIDE / max(h, w), min_side=32)
        ratio_h, ratio_w = h / img.shape[0], w / img.shape[1]
    h2, w2 = img.shape[:2]
    if min(h2, w2) < MIN_SIDE:
        img = _resize_32(img, MIN_SIDE / min(h2, w2), min_side=32)
        ratio_h, ratio_w = h / img.shape[0], w / img.shape[1]
    return img, ratio_h, ratio_w


def _mini_box(points: np.ndarray) -> tuple[np.ndarray, float, tuple]:
    rect = cv2.minAreaRect(points)
    pts = sorted(list(cv2.boxPoints(rect)), key=lambda p: p[0])
    i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
    i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
    return np.array([pts[i1], pts[i2], pts[i3], pts[i4]]), min(rect[1]), rect


def _unclip_rect(rect: tuple, ratio: float = DET_UNCLIP_RATIO) -> np.ndarray:
    (cx, cy), (w, h), angle = rect
    distance = (w * h) * ratio / max(2 * (w + h), 1e-9)
    return cv2.boxPoints(((cx, cy), (w + 2 * distance, h + 2 * distance), angle))


def _box_score(pred: np.ndarray, box: np.ndarray) -> float:
    h, w = pred.shape
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    shifted = box.copy()
    shifted[:, 0] -= xmin
    shifted[:, 1] -= ymin
    cv2.fillPoly(mask, shifted.reshape(1, -1, 2).astype(np.int32), 1)
    return float(cv2.mean(pred[ymin:ymax + 1, xmin:xmax + 1], mask)[0])


def _order_clockwise(pts: np.ndarray) -> np.ndarray:
    xs = pts[np.argsort(pts[:, 0]), :]
    left, right = xs[:2], xs[2:]
    tl, bl = left[np.argsort(left[:, 1]), :]
    tr, br = right[np.argsort(right[:, 1]), :]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def db_postprocess(pred: np.ndarray, src_h: int, src_w: int) -> list[tuple[np.ndarray, float]]:
    """DB probability map (H×W) → [(4×2 box in source pixels, score)]."""
    height, width = pred.shape
    bitmap = cv2.dilate((pred > DET_THRESH).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(bitmap * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in contours[:DET_MAX_CANDIDATES]:
        points, short, _ = _mini_box(contour)
        if short < DET_MIN_SIZE:
            continue
        score = _box_score(pred, points.reshape(-1, 2))
        if score < DET_BOX_THRESH:
            continue
        _, _, rect = _mini_box(points.astype(np.float32))
        box, short, _ = _mini_box(_unclip_rect(rect).astype(np.float32))
        if short < DET_MIN_SIZE + 2:
            continue
        box[:, 0] = np.clip(np.round(box[:, 0] / width * src_w), 0, src_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / height * src_h), 0, src_h)
        box = _order_clockwise(box.astype(np.int32).astype(np.float32))
        box[:, 0] = np.clip(box[:, 0], 0, src_w - 1).astype(np.int32)
        box[:, 1] = np.clip(box[:, 1], 0, src_h - 1).astype(np.int32)
        if int(np.linalg.norm(box[0] - box[1])) <= 3 or int(np.linalg.norm(box[0] - box[3])) <= 3:
            continue
        out.append((box, score))
    return out


def sort_boxes(items: list) -> list:
    """Top-to-bottom, then left-to-right within a line (10 px tolerance)."""
    if not items:
        return items
    ys = np.array([b[0][0, 1] for b in items])
    order = np.argsort(ys, kind="stable")
    ys_sorted = ys[order]
    line_ids = np.concatenate([[0], np.cumsum(np.diff(ys_sorted) >= _LINE_Y_TOLERANCE)])
    xs = np.array([items[i][0][0, 0] for i in order])
    final = np.lexsort((xs, line_ids))
    return [items[order[i]] for i in final]


def crop_line(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    target = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(box.astype(np.float32), target)
    out = cv2.warpPerspective(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if out.shape[0] / max(out.shape[1], 1) >= 1.5:
        out = np.rot90(out)
    return out


def _on_cuda() -> bool:
    return _state.get("provider") == "CUDAExecutionProvider"


def _run(kind: str, tensor: np.ndarray) -> np.ndarray:
    """One model call.  On CUDA a session keeps only the plan for the last
    input shape it saw (~2 s to rebuild).  Recognition pads to a few fixed
    widths and keeps one session per width.  Detection cannot be padded: the
    backbone's global pooling makes a padded margin change what it finds, so
    it runs at the exact size and callers feed same-sized photos together."""
    if not _on_cuda() or kind == "det":
        return _state[kind].run(None, {_state[kind + "_input"]: tensor})[0]
    key = (kind, tensor.shape[2:])
    with _lock:
        session = _state["pool"].get(key)
        if session is None:
            session = _state["pool"][key] = _state["make"](kind)
    return session.run(None, {_state[kind + "_input"]: tensor})[0]


# ---------- the two models ----------

def detect(img: np.ndarray) -> list[tuple[np.ndarray, float]]:
    h, w = img.shape[:2]
    ratio = DET_LIMIT_SIDE / min(h, w) if min(h, w) < DET_LIMIT_SIDE else 1.0
    resized = _resize_32(img, ratio)
    if resized is None:
        return []
    tensor = ((resized.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    pred = _run("det", np.ascontiguousarray(tensor))[0, 0]
    return sort_boxes(db_postprocess(pred, h, w))


def _rec_tensor(img: np.ndarray, max_ratio: float) -> np.ndarray:
    width = int(REC_HEIGHT * max_ratio)
    h, w = img.shape[:2]
    resized_w = min(width, int(math.ceil(REC_HEIGHT * w / float(h))))
    resized = cv2.resize(img, (resized_w, REC_HEIGHT)).astype(np.float32)
    resized = (resized.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    out = np.zeros((3, REC_HEIGHT, width), dtype=np.float32)
    out[:, :, :resized_w] = resized
    return out


def ctc_decode(pred: np.ndarray, charset: list[str]) -> list[tuple[str, float]]:
    """(B, T, C) probabilities → [(text, mean confidence of kept steps)]."""
    idx, prob = pred.argmax(axis=2), pred.max(axis=2)
    out = []
    for row, conf in zip(idx, prob):
        keep = np.ones(len(row), dtype=bool)
        keep[1:] = row[1:] != row[:-1]
        keep &= row != 0
        chars = [charset[i] for i in row[keep] if i < len(charset)]
        scores = conf[keep]
        out.append(("".join(chars), round(float(scores.mean()), 5) if len(scores) else 0.0))
    return out


def recognize(crops: list[np.ndarray]) -> list[tuple[str, float]]:
    ratios = [c.shape[1] / float(c.shape[0]) for c in crops]
    order = np.argsort(ratios)
    results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
    for start in range(0, len(crops), REC_BATCH):
        batch = order[start:start + REC_BATCH]
        max_ratio = max(REC_WIDTH / REC_HEIGHT, *(ratios[i] for i in batch))
        tensor = np.stack([_rec_tensor(crops[i], max_ratio) for i in batch])
        n = len(batch)
        if _on_cuda():
            wide = next((b for b in REC_WIDTHS if b >= tensor.shape[3]), tensor.shape[3])
            padded = np.zeros((REC_BATCH, 3, REC_HEIGHT, wide), dtype=np.float32)
            padded[:n, :, :, :tensor.shape[3]] = tensor
            tensor = padded
        pred = _run("rec", tensor)[:n]
        for i, res in zip(batch, ctc_decode(pred, _state["charset"])):
            results[i] = res
    return results


def read_text(image: Image.Image) -> list[dict]:
    """Text lines of one picture, reading order:
    ``[{"text", "score", "box": [[x, y] × 4]}]`` with the box corners
    (clockwise from top-left) normalised to the image's width/height."""
    load()
    rgb = np.asarray(image.convert("RGB"))
    src_h, src_w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    work, ratio_h, ratio_w = bound_image(bgr)
    boxes = detect(work)
    if not boxes:
        return []
    texts = recognize([crop_line(work, box) for box, _ in boxes])
    lines = []
    for (box, _), (text, score) in zip(boxes, texts):
        if score < TEXT_SCORE or not text.strip():
            continue
        corners = [[round(min(max(float(x) * ratio_w / src_w, 0.0), 1.0), 4),
                    round(min(max(float(y) * ratio_h / src_h, 0.0), 1.0), 4)] for x, y in box]
        lines.append({"text": text, "score": round(score, 4), "box": corners})
    return lines
