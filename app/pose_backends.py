"""「姿態分析」的多模型比較後端。

這個模組只服務目視比較:即時對單張圖跑指定模型、回傳骨架座標,**不寫進
pose_instances、不影響既有索引與搜尋**。用途是在換索引用的模型前,先自己看
側面/極端姿勢下哪個大小的骨架比較合理。

模型檔的下載與 session 快取都借用 app/pose.py——那裡是索引管線的實作,兩邊
用同一份權重、同一套下載紀律,才不會出現「面板看到的骨架」與「索引存下的
骨架」來自不同東西的情況。

偵測參數(num_poses / min_detection_confidence)刻意沿用 pose_config.yaml,
這樣看到的結果就是「如果拿這個模型重建索引會長什麼樣」。
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PIL import Image

from . import licenses, pose
from .i18n import tr

# Halpe-26 連線。相對 COCO-17 多了 17=head / 18=neck / 19=hip(中心) 與腳掌
# (20-25:大拇趾/小趾/腳跟),所以 14 根骨骼的描述子不必再靠插值中點。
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
    """姿態模型清單,含授權。

    `detector` 是刻意一起回的:每個 backend 都先跑同一個 YOLOX 人框偵測器,
    而那顆才是授權上最需要注意的一個(訓練自非商用的 Human-Art)。只列
    RTMPose 的授權會讓畫面看起來比實際乾淨。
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

    # rtmlib 走 cv2 慣例吃 BGR;這裡是唯一需要轉色序的地方。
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
    """對一張已 EXIF 轉正的 RGB 圖跑指定模型,回傳 0..1 正規化的骨架。

    偵測前先縮到 DETECT_MAX_SIDE(與 pose.detect_image 同一條規則),關鍵點是
    比例座標所以不受影響,但 elapsed_ms 才有可比性。"""
    spec = BACKENDS[backend_id]
    small = rgb.copy()
    small.thumbnail((pose.DETECT_MAX_SIDE, pose.DETECT_MAX_SIDE))
    started = time.perf_counter()
    people = _detect(small, spec["variant"])
    elapsed = int((time.perf_counter() - started) * 1000)
    return {"backend": backend_id, "label": spec["label"], "elapsed_ms": elapsed,
            "edges": [list(e) for e in EDGES_HALPE26], "people": people}
