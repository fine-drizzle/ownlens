"""Optional, entirely local face recognition.

SCRFD detects faces and ArcFace produces one L2-normalized identity vector per
face.  The official InsightFace ``buffalo_l`` ONNX package is downloaded only
when the user enables this feature; normal scans never import ONNX Runtime or
touch the network while it is disabled.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from . import artifacts, db, downloads, jobs, licenses, util
from .image_io import oriented_rgb
from .infrastructure.resources import artifact_leases

MODEL_KEY = "insightface-buffalo_l"
MODEL_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/"
    "buffalo_l.zip"
)
MODEL_DIR = db.MODELS_DIR / "insightface" / "buffalo_l"
APPROX_DOWNLOAD_MB = 275
# Archive and extracted files coexist during install; check peak disk usage, not download size.
PEAK_DISK_MB = 600
DETECTOR_FILE = "det_10g.onnx"
RECOGNIZER_FILE = "w600k_r50.onnx"
# Pinned SHA-256 digests (see docs/MODEL-LICENSES.md). Verify the archive before
# extraction and both ONNX files before moving into MODEL_DIR: onnxruntime executes
# whatever graph it is given, and the download mirror is user-configurable, so TLS alone
# is not sufficient.
MODEL_SHA256 = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
FILE_SHA256 = {
    DETECTOR_FILE: "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    RECOGNIZER_FILE: "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
}
# ArcFace embeddings from a blurred/profile face can still have a deceptively high cosine score.
# Keep automatic grouping conservative: a missed match is easy to merge in the People
# view, while a wrong merge contaminates an identity and makes later assignments less reliable.
DEFAULT_CLUSTER_THRESHOLD = 0.65
DEFAULT_DETECTION_THRESHOLD = 0.55
# Detection confidence alone does not establish usable identity evidence. These
# conservative gates apply before ArcFace, equally to photos and video thumbs.
MIN_IDENTITY_DETECTION_SCORE = 0.80
MIN_FACE_SIDE = 40
MIN_EYE_DISTANCE = 16
MIN_FACE_SHARPNESS = 35.0  # Laplacian variance on the aligned 112px face
MIN_IDENTITY_MARGIN = 0.08
MIN_MEMBER_SUPPORT = 0.75

# User clustering decision kinds. merge/split expand to must-link / cannot-link
# constraints; confirm (naming) also supplies threshold calibration samples.
DECISION_KINDS = ("merge", "split", "confirm")

_session_lock = threading.Lock()
_detector = None
_recognizer = None
_similarity_cache_lock = threading.Lock()
_similarity_cache: dict[str, dict[int, tuple[np.ndarray, ...]]] = {}


def invalidate_similarity_cache() -> None:
    """Discard derived ArcFace matrices after face rows change."""
    with _similarity_cache_lock:
        _similarity_cache.clear()


def _similarity_matrix(kind: str) -> dict[int, tuple[np.ndarray, ...]]:
    """Load ArcFace rows once, grouped by vector dimension."""
    with _similarity_cache_lock:
        cached = _similarity_cache.get(kind)
        if cached is not None:
            return cached
        # Last column holds faces.id / video_faces.id. It is NOT a stable identity
        # (reindexing reassigns IDs; see face_key), only a within-query handle linking
        # scores back to the face row for composition search under the same cache generation.
        if kind == "image":
            rows = db.query("""SELECT f.image_id, f.id, f.embedding FROM faces f
                               JOIN images i ON i.id=f.image_id WHERE i.missing=0""")
            keys = [(int(r["image_id"]), int(r["id"])) for r in rows]
        else:
            # Reference-only frames are not candidates; read their face rows directly when querying.
            rows = db.query("""SELECT vf.video_id, vf.ts, vf.id, vf.embedding FROM video_faces vf
                               JOIN videos v ON v.id=vf.video_id WHERE v.missing=0
                                 AND """ + db.not_reference_frame("vf"))
            keys = [(int(r["video_id"]), float(r["ts"]), int(r["id"])) for r in rows]
        buckets: dict[int, list[tuple[tuple, np.ndarray]]] = {}
        for key, row in zip(keys, rows):
            vector = _unit(row["embedding"])
            if vector.size:
                buckets.setdefault(vector.size, []).append((key, vector))
        cached = {}
        for dim, items in buckets.items():
            columns = tuple(np.asarray([item[0][i] for item in items])
                            for i in range(len(items[0][0])))
            cached[dim] = (*columns, np.vstack([item[1] for item in items]))
        _similarity_cache[kind] = cached
        return cached


def _matrix_scores(query: list[np.ndarray], kind: str, exclude=None) -> dict[tuple, float]:
    """Vectorised best ArcFace score, collapsed to photo or frame keys."""
    out: dict[tuple, float] = {}
    for dim, packed in _similarity_matrix(kind).items():
        qvecs = [q for q in query if q.size == dim]
        if not qvecs:
            continue
        *columns, matrix = packed
        scores = (matrix @ np.stack(qvecs).T).max(axis=1)
        if kind == "image":
            ids = columns[0].astype(np.int64, copy=False)
            unique, inverse = np.unique(ids, return_inverse=True)
            best = np.full(len(unique), -np.inf, dtype=np.float32)
            np.maximum.at(best, inverse, scores)
            for image_id, score in zip(unique, best):
                if exclude is None or int(image_id) != int(exclude):
                    out[(int(image_id),)] = float(score)
        else:
            vids = columns[0].astype(np.int64, copy=False)
            ts = columns[1].astype(np.float64, copy=False)
            for video_id, timestamp, score in zip(vids, ts, scores):
                key = (int(video_id), float(timestamp))
                if key != exclude:
                    out[key] = max(out.get(key, -1.0), float(score))
    return out


def face_scores(query: list[np.ndarray], kind: str,
                exclude_face_id: int | None = None) -> dict[int, float]:
    """Per-face scores: {faces.id or video_faces.id: best cosine}, **not collapsed per media**.

    `_matrix_scores` collapses multiple faces in a photo to one media score
    (right for neighborhood person axis). Composition search must keep each face's
    score separate to bind face and clothing to the **same person**.
    `kind` is "image" or "frame"; IDs are valid only within the same query (see _similarity_matrix).
    """
    out: dict[int, float] = {}
    for dim, packed in _similarity_matrix(kind).items():
        qvecs = [q for q in query if q.size == dim]
        if not qvecs:
            continue
        *columns, matrix = packed
        scores = (matrix @ np.stack(qvecs).T).max(axis=1)
        face_ids = columns[-1].astype(np.int64, copy=False)
        for face_id, score in zip(face_ids, scores):
            if exclude_face_id is not None and int(face_id) == int(exclude_face_id):
                continue
            out[int(face_id)] = float(score)
    return out


def face_vector(face_id: int, kind: str) -> np.ndarray | None:
    """ArcFace embedding for one face (composition search reference), or None if missing."""
    table = "faces" if kind == "image" else "video_faces"
    rows = db.query(f"SELECT embedding FROM {table} WHERE id=?", (int(face_id),))
    if not rows:
        return None
    vector = _unit(rows[0]["embedding"])
    return vector if vector.size else None


def is_enabled() -> bool:
    return db.get_setting("face_enabled", "false").lower() == "true"


def set_enabled(enabled: bool) -> None:
    db.set_setting("face_enabled", "true" if enabled else "false")


def cluster_threshold() -> float:
    try:
        value = float(db.get_setting("face_cluster_threshold", str(DEFAULT_CLUSTER_THRESHOLD)))
        if np.isfinite(value) and 0.0 < value <= 1.0:
            return value
    except (TypeError, ValueError):
        pass
    return DEFAULT_CLUSTER_THRESHOLD


def _model_paths() -> tuple[Path, Path]:
    return MODEL_DIR / DETECTOR_FILE, MODEL_DIR / RECOGNIZER_FILE


def model_ready() -> bool:
    return all(p.is_file() for p in _model_paths())


def _download_model(progress_cb: Callable[[dict], None] | None = None) -> None:
    if model_ready():
        # Also verify files already on disk: offline model packs (scripts/pack-models.py)
        # are copied manually and bypass the download path.
        for name, path in zip((DETECTOR_FILE, RECOGNIZER_FILE), _model_paths()):
            downloads.verify_installed(path, FILE_SHA256[name], name)
        return
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    downloads.ensure_space(PEAK_DISK_MB * 1024 * 1024, MODEL_DIR.parent)
    archive = MODEL_DIR.parent / "buffalo_l.zip"
    extract_root = MODEL_DIR.parent / "_buffalo_l_extract"
    try:
        # Resume, retries, and user-facing errors live in downloads.fetch; here we only extract.
        # An interrupted buffalo_l.zip.part is kept so the next run resumes instead of restarting 275MB.
        downloads.fetch(MODEL_URL, archive,
                        expected_bytes=APPROX_DOWNLOAD_MB * 1024 * 1024,
                        sha256=MODEL_SHA256, progress_cb=progress_cb)
        if extract_root.exists():
            shutil.rmtree(extract_root)
        extract_root.mkdir(parents=True)
        with zipfile.ZipFile(archive) as zf:
            root = extract_root.resolve()
            for member in zf.infolist():
                target = (extract_root / member.filename).resolve()
                if root != target and root not in target.parents:
                    raise RuntimeError("unsafe path in InsightFace model archive")
            zf.extractall(extract_root)
        found_det = next(extract_root.rglob(DETECTOR_FILE), None)
        found_rec = next(extract_root.rglob(RECOGNIZER_FILE), None)
        if not found_det or not found_rec:
            raise RuntimeError("buffalo_l archive does not contain the expected ONNX models")
        downloads.verify_sha256(found_det, FILE_SHA256[DETECTOR_FILE], DETECTOR_FILE)
        downloads.verify_sha256(found_rec, FILE_SHA256[RECOGNIZER_FILE], RECOGNIZER_FILE)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for src, name in ((found_det, DETECTOR_FILE), (found_rec, RECOGNIZER_FILE)):
            tmp = MODEL_DIR / (name + ".tmp")
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, MODEL_DIR / name)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
    finally:
        shutil.rmtree(extract_root, ignore_errors=True)
        archive.unlink(missing_ok=True)


def _load_sessions(progress_cb: Callable[[dict], None] | None = None):
    global _detector, _recognizer
    if _detector is not None and _recognizer is not None:
        return _detector, _recognizer
    with _session_lock:
        if _detector is not None and _recognizer is not None:
            return _detector, _recognizer
        _download_model(progress_cb)
        detector_path, recognizer_path = _model_paths()
        try:
            _detector, _ = util.onnx_session(detector_path, use_session_options=False)
            _recognizer, _ = util.onnx_session(recognizer_path, use_session_options=False)
        except ImportError as exc:
            raise RuntimeError(
                "Face recognition requires onnxruntime; run the project installer again"
            ) from exc
    return _detector, _recognizer


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    return np.column_stack((points[:, 0] - distance[:, 0],
                            points[:, 1] - distance[:, 1],
                            points[:, 0] + distance[:, 2],
                            points[:, 1] + distance[:, 3]))


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, distance.shape[1], 2):
        out.extend((points[:, 0] + distance[:, i],
                    points[:, 1] + distance[:, i + 1]))
    return np.stack(out, axis=1).reshape((-1, 5, 2))


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.4) -> list[int]:
    return util.nms_boxes(
        boxes,
        scores,
        threshold,
        None,
        offset=1.0,
        inclusive_threshold=True,
        eps=1e-8,
    )


def _output_groups(session, outputs: list[np.ndarray]) -> tuple[list, list, list]:
    names = [o.name.lower() for o in session.get_outputs()]
    score = [v for n, v in zip(names, outputs) if "score" in n or "cls" in n]
    bbox = [v for n, v in zip(names, outputs) if "bbox" in n or "box" in n]
    kps = [v for n, v in zip(names, outputs) if "kps" in n or "landmark" in n]
    if len(score) >= 3 and len(bbox) >= 3:
        return score[:3], bbox[:3], kps[:3]
    if len(outputs) >= 9:
        return outputs[:3], outputs[3:6], outputs[6:9]
    raise RuntimeError("unsupported SCRFD output layout")


def _detect(rgb: np.ndarray, session, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Face recognition requires opencv-python") from exc
    height, width = rgb.shape[:2]
    input_size = (640, 640)
    ratio = height / max(width, 1)
    model_ratio = input_size[1] / input_size[0]
    if ratio > model_ratio:
        new_h, new_w = input_size[1], int(input_size[1] / ratio)
    else:
        new_w, new_h = input_size[0], int(input_size[0] * ratio)
    scale = new_h / max(height, 1)
    bgr = rgb[:, :, ::-1]
    resized = cv2.resize(bgr, (new_w, new_h))
    canvas = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, input_size,
                                 (127.5, 127.5, 127.5), swapRB=True)
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    scores_out, boxes_out, kps_out = _output_groups(session, outputs)
    all_scores, all_boxes, all_kps = [], [], []
    for level, stride in enumerate((8, 16, 32)):
        scores = np.asarray(scores_out[level]).reshape(-1)
        bbox_pred = np.asarray(boxes_out[level]).reshape((-1, 4)) * stride
        kps_pred = (np.asarray(kps_out[level]).reshape((-1, 10)) * stride
                    if level < len(kps_out) else None)
        grid_h, grid_w = input_size[1] // stride, input_size[0] // stride
        base = np.stack(np.mgrid[:grid_h, :grid_w][::-1], axis=-1).astype(np.float32)
        base = (base * stride).reshape((-1, 2))
        anchors = max(1, scores.size // max(base.shape[0], 1))
        centers = np.repeat(base, anchors, axis=0)
        count = min(scores.size, bbox_pred.shape[0], centers.shape[0])
        positive = np.where(scores[:count] >= threshold)[0]
        if not positive.size:
            continue
        all_scores.append(scores[positive])
        all_boxes.append(_distance2bbox(centers[positive], bbox_pred[positive]))
        if kps_pred is not None:
            all_kps.append(_distance2kps(centers[positive], kps_pred[positive]))
    if not all_boxes:
        return (np.empty((0, 4), np.float32), np.empty((0,), np.float32),
                np.empty((0, 5, 2), np.float32))
    boxes = np.concatenate(all_boxes) / scale
    scores = np.concatenate(all_scores)
    landmarks = np.concatenate(all_kps) / scale
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, width - 1)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0, height - 1)
    keep = _nms(boxes, scores)
    return boxes[keep], scores[keep], landmarks[keep]


def _identity_geometry(box: np.ndarray, score: float, kps: np.ndarray) -> bool:
    """Reject tiny, weak, malformed and strongly turned/occluded detections.

    Project landmarks onto the eye line so camera roll is not mistaken for yaw.
    All distances here are source pixels, before a small face can be upscaled.
    """
    if (box.shape != (4,) or kps.shape != (5, 2)
            or not np.isfinite(box).all() or not np.isfinite(kps).all()
            or not np.isfinite(score) or score < MIN_IDENTITY_DETECTION_SCORE):
        return False
    size = box[2:] - box[:2]
    if np.min(size) < MIN_FACE_SIDE:
        return False
    if np.any(kps < box[:2] - size * 0.1) or np.any(kps > box[2:] + size * 0.1):
        return False
    eye = kps[1] - kps[0]
    distance = float(np.linalg.norm(eye))
    if distance < MIN_EYE_DISTANCE:
        return False
    horizontal = eye / distance
    vertical = np.array([-horizontal[1], horizontal[0]])
    relative = (kps - kps[0]) / distance
    x, y = relative @ horizontal, relative @ vertical
    return bool(0.25 <= x[2] <= 0.75
                and 0.2 <= y[2] <= 1.2
                and 0.7 <= y[3] <= 2.5 and 0.7 <= y[4] <= 2.5
                and y[2] < min(y[3], y[4])
                and 0.35 <= x[4] - x[3] <= 1.5)


def _aligned_face(rgb: np.ndarray, landmarks: np.ndarray,
                  bbox: np.ndarray) -> np.ndarray | None:
    import cv2
    reference = np.array([
        [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041],
    ], dtype=np.float32)
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32), reference, method=cv2.LMEDS)
    if matrix is None or not np.isfinite(matrix).all():
        # A generic box crop can include clothes/background. Never use it as
        # identity evidence when the facial landmarks cannot be aligned.
        return None
    return cv2.warpAffine(rgb, matrix, (112, 112), borderValue=0)


def _clear_face(aligned: np.ndarray) -> bool:
    import cv2
    # Exclude the warp border, hair and shoulders from the blur measurement.
    gray = cv2.cvtColor(aligned[20:100, 20:92], cv2.COLOR_RGB2GRAY)
    return bool(float(gray.std()) >= 12.0
                and float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= MIN_FACE_SHARPNESS)


def _embed_face(face_rgb: np.ndarray, session) -> np.ndarray:
    arr = face_rgb.astype(np.float32)
    arr = ((arr - 127.5) / 127.5).transpose(2, 0, 1)[None, ...]
    result = session.run(None, {session.get_inputs()[0].name: arr})[0]
    vector = np.asarray(result, dtype=np.float32).reshape(-1)
    if float(np.linalg.norm(vector)) <= 1e-8:
        raise RuntimeError("ArcFace returned an empty embedding")
    return util.l2_normalize(vector, eps=1e-8)


def detect_and_embed(image: Image.Image,
                     progress_cb: Callable[[dict], None] | None = None) -> list[dict]:
    detector, recognizer = _load_sessions(progress_cb)
    rgb = np.asarray(image.convert("RGB"))
    boxes, scores, landmarks = _detect(
        rgb, detector,
        float(db.get_setting("face_detection_threshold", str(DEFAULT_DETECTION_THRESHOLD))))
    h, w = rgb.shape[:2]
    found = []
    for box, score, kps in zip(boxes, scores, landmarks):
        if not _identity_geometry(box, float(score), kps):
            continue
        aligned = _aligned_face(rgb, kps, box)
        if aligned is None or not _clear_face(aligned):
            continue
        vector = _embed_face(aligned, recognizer)
        found.append({
            "bbox": [float(box[0] / w), float(box[1] / h),
                     float(box[2] / w), float(box[3] / h)],
            "landmarks": [[float(x / w), float(y / h)] for x, y in kps],
            "embedding": vector,
            "det_score": float(score),
        })
    return found


def _unit(blob: bytes) -> np.ndarray:
    return util.l2_normalize(util.from_f32_blob(blob), eps=1e-8)


def _ts_ms(ts: float) -> int:
    """Integer millisecond timestamp for a video frame, matching thumbnail URLs."""
    return round(float(ts) * 1000)


def face_key(*, image_id: int | None = None, video_id: int | None = None,
             ts: float | None = None, face_idx: int = 0) -> str:
    """Stable natural key for a face.

    ``faces.id`` / ``video_faces.id`` are **unstable**: ``run_index_job()``
    deletes and reinserts per image, rotating row IDs on reindex. The natural
    constraints ``UNIQUE(image_id, face_idx)`` and ``UNIQUE(video_id, ts, face_idx)``
    are stable — this helper makes them explicit rather than ad-hoc strings.

    Format: ``i:<image_id>:<face_idx>`` / ``v:<video_id>:<ts_ms>:<face_idx>``
    """
    if image_id is not None:
        return f"i:{int(image_id)}:{int(face_idx)}"
    if video_id is not None and ts is not None:
        return f"v:{int(video_id)}:{_ts_ms(ts)}:{int(face_idx)}"
    raise ValueError("face_key needs image_id, or both video_id and ts")


def parse_face_key(key: str) -> dict:
    """Inverse of ``face_key()``.

    Video keys return integer ``ts_ms`` rather than float ``ts`` (lossless);
    match back against ``video_faces`` using ``round(ts * 1000) == ts_ms``.
    """
    parts = str(key).split(":")
    if len(parts) == 3 and parts[0] == "i":
        return {"type": "image", "image_id": int(parts[1]), "face_idx": int(parts[2])}
    if len(parts) == 4 and parts[0] == "v":
        return {"type": "video_frame", "video_id": int(parts[1]),
                "ts_ms": int(parts[2]), "face_idx": int(parts[3])}
    raise ValueError(f"malformed face key: {key!r}")


def person_face_keys(person_id: int) -> list[str]:
    """Snapshot of ``face_key`` values for all faces currently assigned to a person."""
    keys = [face_key(image_id=r["image_id"], face_idx=r["face_idx"])
            for r in db.query(
                "SELECT image_id, face_idx FROM faces WHERE person_id=? ORDER BY id",
                (person_id,))]
    keys += [face_key(video_id=r["video_id"], ts=r["ts"], face_idx=r["face_idx"])
             for r in db.query(
                 "SELECT video_id, ts, face_idx FROM video_faces "
                 "WHERE person_id=? ORDER BY id", (person_id,))]
    return keys


def record_decision(kind: str, payload: dict) -> int:
    """Append a clustering decision to the append-only `person_decisions` log.

    Records only — expanding decisions into constraints happens during re-clustering.
    """
    if kind not in DECISION_KINDS:
        raise ValueError(f"unknown decision kind: {kind!r}")
    return db.execute(
        "INSERT INTO person_decisions(kind, payload, created_at) VALUES (?,?,?)",
        (kind, json.dumps(payload, ensure_ascii=False), db.now()))


def _decision_summary(kind: str, payload: dict) -> dict:
    """Compact summary for listings, avoiding sending full face_key snapshots to the frontend."""
    if kind == "merge":
        groups = payload.get("groups") or []
        return {"groups": len(groups), "faces": sum(len(g) for g in groups)}
    if kind == "split":
        return {"out": len(payload.get("out") or []),
                "stay": len(payload.get("stay") or [])}
    return {"name": payload.get("name"), "faces": len(payload.get("members") or [])}


def list_decisions(limit: int = 200) -> list[dict]:
    rows = db.query(
        "SELECT id, kind, payload, created_at, undone_at FROM person_decisions "
        "ORDER BY id DESC LIMIT ?", (int(limit),))
    out = []
    for row in rows:
        try:
            payload = json.loads(row["payload"])
        except ValueError:
            payload = {}
        out.append({"id": row["id"], "kind": row["kind"],
                    "created_at": row["created_at"], "undone_at": row["undone_at"],
                    "summary": _decision_summary(row["kind"], payload)})
    return out


def undo_decision(decision_id: int) -> bool:
    """Mark a decision as undone.

    Does **not** move faces back immediately — it revokes the decision for future
    re-clustering runs. Returns True if this call changed state (False if already undone).
    """
    rows = db.query("SELECT undone_at FROM person_decisions WHERE id=?", (decision_id,))
    if not rows:
        raise KeyError(decision_id)
    if rows[0]["undone_at"]:
        return False
    db.execute("UPDATE person_decisions SET undone_at=? WHERE id=?",
               (db.now(), decision_id))
    return True


def _repair_people() -> None:
    db.execute(
        "UPDATE persons SET cover_face_id=(SELECT MIN(id) FROM faces WHERE person_id=persons.id) "
        "WHERE cover_face_id IS NULL OR NOT EXISTS "
        "(SELECT 1 FROM faces WHERE id=persons.cover_face_id AND person_id=persons.id)")
    db.execute("DELETE FROM persons WHERE NOT EXISTS "
               "(SELECT 1 FROM faces WHERE person_id=persons.id) AND NOT EXISTS "
               "(SELECT 1 FROM video_faces WHERE person_id=persons.id)")


def repair_people() -> None:
    _repair_people()


def assign_unassigned(*, checkpoint=None) -> int:
    """Greedy incremental clustering, preserving all existing manual decisions."""
    people: dict[int, list[np.ndarray]] = {}
    for table in ("faces", "video_faces"):
        for row in db.query(
                f"SELECT person_id, embedding, det_score FROM {table} "
                "WHERE person_id IS NOT NULL ORDER BY id"):
            vector = _identity_vector(row)
            if vector is not None:
                people.setdefault(row["person_id"], []).append(vector)
    centroids = {pid: np.mean(vs, axis=0) for pid, vs in people.items()}
    centroids = {pid: v / max(float(np.linalg.norm(v)), 1e-8)
                 for pid, v in centroids.items()}
    assigned = 0
    pending = [dict(r) | {"table": "faces", "source": ("image", r["image_id"])}
               for r in db.query(
                   "SELECT id, image_id, embedding, det_score FROM faces "
                   "WHERE person_id IS NULL ORDER BY id")]
    pending += [dict(r) | {"table": "video_faces",
                           "source": ("video_frame", r["video_id"], float(r["ts"]))}
                for r in db.query(
                 "SELECT id, video_id, ts, embedding, det_score FROM video_faces vf "
                 f"WHERE person_id IS NULL AND {db.not_reference_frame('vf')} ORDER BY id")]
    threshold = cluster_threshold()
    for row in pending:
        if checkpoint is not None:
            checkpoint()
        vector = _identity_vector(row)
        # Legacy weak detections remain available for manual review, but must
        # neither join an identity nor seed a new one automatically.
        if vector is None:
            continue
        if row["table"] == "faces":
            used = {r["person_id"] for r in db.query(
                "SELECT person_id FROM faces WHERE image_id=? AND person_id IS NOT NULL",
                (row["image_id"],))}
        else:
            used = {r["person_id"] for r in db.query(
                "SELECT person_id FROM video_faces WHERE video_id=? AND ts=? "
                "AND person_id IS NOT NULL", (row["video_id"], row["ts"]))}
        # Keep co-occurring identities in the ambiguity comparison: excluding
        # the closest person must not force an uncertain face into the runner-up.
        ranked = sorted(((float(vector @ c), pid) for pid, c in centroids.items()
                         if vector.size == c.size), reverse=True)
        confident = (ranked and ranked[0][0] >= threshold
                     and ranked[0][1] not in used
                     and (len(ranked) == 1
                          or ranked[0][0] - ranked[1][0] >= MIN_IDENTITY_MARGIN))
        if confident:
            # A normalized mean can look close even when its constituent faces
            # disagree. Require support from most members to stop bridge/drift
            # matches from gradually contaminating an identity.
            members = people[ranked[0][1]]
            support = sum(float(vector @ v) >= threshold for v in members) / len(members)
            confident = support >= MIN_MEMBER_SUPPORT
        if confident:
            pid = ranked[0][1]
        else:
            pid = db.execute(
                "INSERT INTO persons(name, created_at, user_named) VALUES (NULL,?,0)",
                (db.now(),))
        db.execute(f"UPDATE {row['table']} SET person_id=? WHERE id=?", (pid, row["id"]))
        people.setdefault(pid, []).append(vector)
        centroid = np.mean(people[pid], axis=0)
        centroids[pid] = centroid / max(float(np.linalg.norm(centroid)), 1e-8)
        assigned += 1
    _repair_people()
    return assigned


def _identity_vector(row) -> np.ndarray | None:
    """Only finite, nonzero vectors from confident detections can seed groups."""
    score = row["det_score"]
    if score is None or not np.isfinite(score) or score < MIN_IDENTITY_DETECTION_SCORE:
        return None
    vector = _unit(row["embedding"])
    if not vector.size or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-8:
        return None
    return vector


def run_index_job(context: jobs.JobContext) -> None:
    context.checkpoint()
    progress_cb = context.report_progress
    if not is_enabled():
        return
    image_rows = db.query(
        """SELECT i.id, i.path, i.size, i.mtime FROM images i
           WHERE i.missing=0 AND i.indexed_at IS NOT NULL
             AND NOT EXISTS (
               SELECT 1 FROM artifact_status a
               WHERE a.entity_type='image' AND a.entity_id=i.id
                 AND a.artifact='face' AND a.model=? AND a.state='ready')
           ORDER BY i.id""", (MODEL_KEY,))
    frame_rows = db.query(
        """SELECT DISTINCT f.video_id, f.ts, v.path
           FROM video_frames f JOIN videos v ON v.id=f.video_id
           WHERE v.missing=0 AND f.thumb=1
             AND NOT EXISTS (SELECT 1 FROM video_face_scans s
                             WHERE s.video_id=f.video_id AND s.ts=f.ts)
           ORDER BY f.video_id, f.ts""")
    progress = {"phase": "loading_model",
                "total": len(image_rows) + len(frame_rows), "done": 0,
                "image_total": len(image_rows), "frame_total": len(frame_rows),
                "faces_found": 0, "errors": [], "current": ""}
    progress_cb(progress)
    if image_rows or frame_rows:
        def model_progress(info):
            context.checkpoint()
            progress.update(info)
            progress_cb(progress)

        _load_sessions(model_progress)
    progress.pop("downloaded", None)
    progress.pop("download_total", None)

    class _FaceDisabled(Exception):
        pass

    def _process_image(chunk, state):
        row = chunk[0]
        if not is_enabled():
            raise _FaceDisabled()
        state["current"] = util.basename(row["path"])
        fingerprint = artifacts.source_fingerprint(row["size"], row["mtime"])
        artifacts.running("image", row["id"], "face", model=MODEL_KEY,
                          fingerprint=fingerprint)
        try:
            with Image.open(row["path"]) as original:
                image = oriented_rgb(original)
                found = detect_and_embed(image)
            context.checkpoint()
            with db.transaction():
                db.execute("DELETE FROM faces WHERE image_id=?", (row["id"],))
                db.executemany(
                    """INSERT INTO faces
                       (image_id, face_idx, bbox, landmarks, embedding, det_score)
                       VALUES (?,?,?,?,?,?)""",
                    [(row["id"], idx, json.dumps(item["bbox"]),
                      json.dumps(item["landmarks"]),
                      np.asarray(item["embedding"], dtype=np.float32).tobytes(),
                      item["det_score"]) for idx, item in enumerate(found)])
                artifacts.ready("image", row["id"], "face", model=MODEL_KEY,
                                fingerprint=fingerprint,
                                detail={"faces": len(found)})
            invalidate_similarity_cache()
            state["faces_found"] += len(found)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            state["errors"].append(f"{util.basename(row['path'])}: {exc}")
            artifacts.failed("image", row["id"], "face", str(exc), model=MODEL_KEY,
                             fingerprint=fingerprint)

    def _process_frame(chunk, state):
        row = chunk[0]
        if not is_enabled():
            raise _FaceDisabled()
        video_id = int(row["video_id"])
        snapshot_ts = float(row["ts"])
        state["current"] = f"{util.basename(row['path'])} @ {snapshot_ts:.1f}s"
        try:
            # The candidate list is only a snapshot.  Wait for the per-video
            # lease, then re-read the frame row and source path before doing
            # any decode, inference, or derived-row write.
            with artifact_leases.write(video_id, checkpoint=context.checkpoint):
                context.checkpoint()
                fresh = db.query(
                    "SELECT f.ts, v.path FROM video_frames f "
                    "JOIN videos v ON v.id=f.video_id "
                    "WHERE f.video_id=? AND f.ts=? AND f.thumb=1 AND v.missing=0",
                    (video_id, snapshot_ts),
                )
                if fresh:
                    ts = float(fresh[0]["ts"])
                    ms = round(ts * 1000)
                    thumb = db.VIDEO_THUMB_DIR / f"{video_id}_{ms}.jpg"
                    context.checkpoint()
                    with Image.open(thumb) as original:
                        found = detect_and_embed(oriented_rgb(original))
                    context.checkpoint()
                    with db.transaction():
                        db.execute("DELETE FROM video_faces WHERE video_id=? AND ts=?",
                                   (video_id, ts))
                        db.executemany(
                            """INSERT INTO video_faces
                               (video_id, ts, face_idx, bbox, landmarks, embedding, det_score)
                               VALUES (?,?,?,?,?,?,?)""",
                            [(video_id, ts, idx, json.dumps(item["bbox"]),
                              json.dumps(item["landmarks"]),
                              np.asarray(item["embedding"], dtype=np.float32).tobytes(),
                              item["det_score"]) for idx, item in enumerate(found)])
                        db.execute(
                            "INSERT OR REPLACE INTO video_face_scans(video_id, ts, scanned_at) "
                            "VALUES (?,?,?)", (video_id, ts, db.now()))
                    invalidate_similarity_cache()
                    state["faces_found"] += len(found)
                else:
                    state["stale_frames"] = state.get("stale_frames", 0) + 1
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            state["errors"].append(
                f"{util.basename(row['path'])} @ {snapshot_ts:.1f}s: {exc}")

    try:
        util.run_resumable_batch_job(
            context, image_rows, 1, _process_image,
            phase="detecting", progress=progress, on_progress=progress_cb,
        )
        util.run_resumable_batch_job(
            context, frame_rows, 1, _process_frame,
            phase="detecting_video_frames", progress=progress, on_progress=progress_cb,
        )
    except _FaceDisabled:
        return
    progress["phase"] = "clustering"
    progress["current"] = ""
    context.checkpoint()
    progress_cb(progress)
    progress["assigned"] = assign_unassigned(checkpoint=context.checkpoint)
    progress["phase"] = "done"
    progress_cb(progress)


def start_index() -> int | None:
    if jobs.has_active("face_index"):
        return None
    return jobs.enqueue("face_index")


def status() -> dict:
    total_images = db.query(
        "SELECT COUNT(*) n FROM images WHERE missing=0 AND indexed_at IS NOT NULL")[0]["n"]
    indexed_images = db.query(
        """SELECT COUNT(*) n FROM artifact_status a
           JOIN images i ON i.id=a.entity_id
           WHERE a.entity_type='image' AND a.artifact='face' AND a.model=?
             AND a.state='ready' AND i.missing=0 AND i.indexed_at IS NOT NULL""",
        (MODEL_KEY,))[0]["n"]
    total_frames = db.query(
        """SELECT COUNT(*) n FROM (
             SELECT DISTINCT f.video_id, f.ts FROM video_frames f
             JOIN videos v ON v.id=f.video_id WHERE v.missing=0 AND f.thumb=1
           )""")[0]["n"]
    indexed_frames = db.query(
        """SELECT COUNT(*) n FROM video_face_scans s JOIN videos v ON v.id=s.video_id
           WHERE v.missing=0""")[0]["n"]
    return {
        "enabled": is_enabled(), "model": MODEL_KEY, "model_ready": model_ready(),
        "total": total_images + total_frames,
        "indexed": indexed_images + indexed_frames,
        "total_images": total_images, "indexed_images": indexed_images,
        "total_frames": total_frames, "indexed_frames": indexed_frames,
        "images_with_faces": db.query("SELECT COUNT(DISTINCT image_id) n FROM faces")[0]["n"],
        "videos_with_faces": db.query(
            "SELECT COUNT(DISTINCT video_id) n FROM video_faces")[0]["n"],
        "faces": (db.query("SELECT COUNT(*) n FROM faces")[0]["n"]
                  + db.query("SELECT COUNT(*) n FROM video_faces")[0]["n"]),
        "persons": db.query("SELECT COUNT(*) n FROM persons")[0]["n"],
        "job": jobs.get_latest("face_index"),
        # Structured license metadata (app/licenses.py) so the UI renders license chips consistently.
        "license": licenses.localized(licenses.NONCOMMERCIAL),
    }


def image_face_summary(image_id: int) -> dict:
    rows = db.query(
        """SELECT f.id, f.face_idx, f.bbox, f.det_score, f.person_id, p.name
           FROM faces f LEFT JOIN persons p ON p.id=f.person_id
           WHERE f.image_id=? ORDER BY f.face_idx""", (image_id,))
    return {"indexed": bool(db.query(
                "SELECT 1 FROM artifact_status WHERE entity_type='image' AND entity_id=? "
                "AND artifact='face' AND model=? AND state='ready'", (image_id, MODEL_KEY))),
            "faces": [{"id": r["id"], "face_idx": r["face_idx"],
                       "bbox": json.loads(r["bbox"]),
                       "det_score": round(float(r["det_score"]), 4),
                       "person_id": r["person_id"],
                       "person_name": r["name"]} for r in rows]}


# Shared person counts and cover subqueries used by both list_persons() and get_person()
# (differing only in ORDER BY / WHERE) so the two cannot drift apart.
_PERSON_SELECT = """
    SELECT p.id, p.name, p.cover_face_id,
           (SELECT COUNT(*) FROM faces f JOIN images i ON i.id=f.image_id
            WHERE f.person_id=p.id AND i.missing=0) +
           (SELECT COUNT(*) FROM video_faces vf JOIN videos v ON v.id=vf.video_id
            WHERE vf.person_id=p.id AND v.missing=0) AS face_count,
           (SELECT COUNT(DISTINCT f.image_id) FROM faces f
            JOIN images i ON i.id=f.image_id
            WHERE f.person_id=p.id AND i.missing=0) AS image_count,
           (SELECT COUNT(DISTINCT vf.video_id) FROM video_faces vf
            JOIN videos v ON v.id=vf.video_id
            WHERE vf.person_id=p.id AND v.missing=0) AS video_count,
           (SELECT COUNT(DISTINCT f.image_id) FROM faces f
            JOIN images i ON i.id=f.image_id
            WHERE f.person_id=p.id AND i.missing=0) +
           (SELECT COUNT(DISTINCT vf.video_id) FROM video_faces vf
            JOIN videos v ON v.id=vf.video_id
            WHERE vf.person_id=p.id AND v.missing=0) AS source_count,
           (SELECT MIN(f.image_id) FROM faces f JOIN images i ON i.id=f.image_id
            WHERE f.person_id=p.id AND i.missing=0) AS cover_image_id,
           (SELECT vf.video_id FROM video_faces vf JOIN videos v ON v.id=vf.video_id
            WHERE vf.person_id=p.id AND v.missing=0
            ORDER BY vf.id LIMIT 1) AS cover_video_id,
           (SELECT vf.ts FROM video_faces vf JOIN videos v ON v.id=vf.video_id
            WHERE vf.person_id=p.id AND v.missing=0
            ORDER BY vf.id LIMIT 1) AS cover_ts
    FROM persons p
"""


def list_persons() -> list[dict]:
    return [dict(r) for r in db.query(
        _PERSON_SELECT + " ORDER BY COALESCE(p.name, ''), p.id")
            if r["source_count"] > 0]


def count_persons() -> int:
    """Count the visible people without computing card covers and source counts."""
    return int(db.query("""
        SELECT COUNT(*) n FROM persons p
        JOIN (
            SELECT f.person_id FROM faces f JOIN images i ON i.id=f.image_id
            WHERE i.missing=0
            UNION
            SELECT vf.person_id FROM video_faces vf JOIN videos v ON v.id=vf.video_id
            WHERE v.missing=0
        ) live ON live.person_id=p.id
    """)[0]["n"])


def get_person(person_id: int) -> dict | None:
    """One person's card/album-header metadata, or None if the id is unknown.
    Unlike list_persons() this does not hide a person with zero live sources —
    a caller that already has the id wants the row, not a filtered list."""
    rows = db.query(_PERSON_SELECT + " WHERE p.id=?", (person_id,))
    return dict(rows[0]) if rows else None


def person_faces(person_id: int) -> list[dict]:
    out = [{"id": r["id"], "type": "image", "image_id": r["image_id"],
            "face_key": face_key(image_id=r["image_id"], face_idx=r["face_idx"]),
            "thumb_url": f"/api/thumb/{r['image_id']}",
            "bbox": json.loads(r["bbox"]), "det_score": round(r["det_score"], 4)}
           for r in db.query(
               "SELECT id, image_id, face_idx, bbox, det_score FROM faces "
               "WHERE person_id=? ORDER BY id", (person_id,))]
    out += [{"id": -r["id"], "type": "video_frame", "video_id": r["video_id"],
             "ts": r["ts"],
             "face_key": face_key(video_id=r["video_id"], ts=r["ts"],
                                  face_idx=r["face_idx"]),
             "thumb_url": f"/api/video-thumb/{r['video_id']}/{_ts_ms(r['ts'])}",
             "bbox": json.loads(r["bbox"]), "det_score": round(r["det_score"], 4)}
            for r in db.query(
                "SELECT id, video_id, ts, face_idx, bbox, det_score FROM video_faces "
                "WHERE person_id=? ORDER BY id", (person_id,))]
    return out


def rename_person(person_id: int, name: str | None) -> None:
    if not db.query("SELECT 1 FROM persons WHERE id=?", (person_id,)):
        raise KeyError(person_id)
    clean = (name or "").strip() or None
    with db.transaction():
        # Naming confirms this cluster is one person; clearing the name is not a clustering judgment.
        if clean:
            members = person_face_keys(person_id)
            if members:
                record_decision("confirm", {"name": clean, "members": members})
        db.execute("UPDATE persons SET name=?, user_named=1 WHERE id=?",
                   (clean, person_id))


def merge_persons(target_id: int, source_ids: list[int]) -> int:
    sources = sorted({int(i) for i in source_ids if int(i) != target_id})
    if not db.query("SELECT 1 FROM persons WHERE id=?", (target_id,)):
        raise KeyError(target_id)
    if not sources:
        return 0
    placeholders = ",".join("?" * len(sources))
    count = (db.query(f"SELECT COUNT(*) n FROM faces WHERE person_id IN ({placeholders})",
                      tuple(sources))[0]["n"]
             + db.query(f"SELECT COUNT(*) n FROM video_faces "
                        f"WHERE person_id IN ({placeholders})", tuple(sources))[0]["n"])
    with db.transaction():
        # Snapshot before UPDATE: original group membership is lost after merging.
        # Only two or more non-empty groups form a meaningful merge decision.
        groups = [g for g in ([person_face_keys(target_id)]
                              + [person_face_keys(s) for s in sources]) if g]
        if len(groups) >= 2:
            record_decision("merge", {"groups": groups})
        db.execute(f"UPDATE faces SET person_id=? WHERE person_id IN ({placeholders})",
                   (target_id, *sources))
        db.execute(f"UPDATE video_faces SET person_id=? "
                   f"WHERE person_id IN ({placeholders})", (target_id, *sources))
        db.execute(f"DELETE FROM persons WHERE id IN ({placeholders})", tuple(sources))
        _repair_people()
    return count


def split_faces(person_id: int, face_ids: list[int], name: str | None = None) -> int:
    ids = sorted({int(i) for i in face_ids})
    if not ids:
        raise ValueError("face_ids cannot be empty")
    image_ids = [i for i in ids if i > 0]
    video_ids = [-i for i in ids if i < 0]
    image_rows = []
    video_rows = []
    if image_ids:
        placeholders = ",".join("?" * len(image_ids))
        image_rows = db.query(
            f"SELECT id, image_id, face_idx FROM faces "
            f"WHERE person_id=? AND id IN ({placeholders})",
            (person_id, *image_ids))
    if video_ids:
        placeholders = ",".join("?" * len(video_ids))
        video_rows = db.query(
            f"SELECT id, video_id, ts, face_idx FROM video_faces "
            f"WHERE person_id=? AND id IN ({placeholders})",
            (person_id, *video_ids))
    if len(image_rows) + len(video_rows) != len(ids):
        raise ValueError("every face must belong to the source person")
    out_keys = [face_key(image_id=r["image_id"], face_idx=r["face_idx"])
                for r in image_rows]
    out_keys += [face_key(video_id=r["video_id"], ts=r["ts"], face_idx=r["face_idx"])
                 for r in video_rows]
    with db.transaction():
        # Snapshot both sides before moving; both must be non-empty for a valid cannot-link split.
        out_set = set(out_keys)
        stay_keys = [k for k in person_face_keys(person_id) if k not in out_set]
        if out_keys and stay_keys:
            record_decision("split", {"out": out_keys, "stay": stay_keys})
        new_id = db.execute(
            "INSERT INTO persons(name, created_at, user_named) VALUES (?,?,?)",
            ((name or "").strip() or None, db.now(), 1 if name else 0))
        if image_ids:
            placeholders = ",".join("?" * len(image_ids))
            db.execute(f"UPDATE faces SET person_id=? WHERE id IN ({placeholders})",
                       (new_id, *image_ids))
        if video_ids:
            placeholders = ",".join("?" * len(video_ids))
            db.execute(f"UPDATE video_faces SET person_id=? WHERE id IN ({placeholders})",
                       (new_id, *video_ids))
        _repair_people()
    return new_id


def person_image_ids(person_ids: list[int]) -> set[int]:
    if not person_ids:
        return set()
    placeholders = ",".join("?" * len(person_ids))
    return {r["image_id"] for r in db.query(
        f"SELECT DISTINCT f.image_id FROM faces f JOIN images i ON i.id=f.image_id "
        f"WHERE i.missing=0 AND f.person_id IN ({placeholders})",
        tuple(person_ids))}


def person_video_ids(person_ids: list[int]) -> set[int]:
    if not person_ids:
        return set()
    placeholders = ",".join("?" * len(person_ids))
    return {r["video_id"] for r in db.query(
        f"SELECT DISTINCT vf.video_id FROM video_faces vf "
        f"JOIN videos v ON v.id=vf.video_id WHERE v.missing=0 "
        f"AND vf.person_id IN ({placeholders})",
        tuple(person_ids))}


def similarity_scores(image_id: int) -> dict[int, float]:
    """Image-level face similarity for every other photo, keyed by image id.

    Same shape and conventions as pose.similarity_scores so the neighborhood
    fusion can treat "person" as one more axis: an image with no indexed face
    is simply absent from the dict, and a photo with several faces takes the
    best match against any face in the query image (a group photo should
    surface for each person in it).
    """
    return _image_face_scores(_image_query_faces(image_id), exclude=image_id)


def frame_similarity_scores(image_id: int) -> dict[tuple[int, float], float]:
    """The same thing for sampled video frames, keyed by (video_id, ts).

    Photo faces and frame faces live in one ArcFace space and share the persons
    table (see the video_faces comment in db.py), so a frame score means exactly
    what an image score means and the two can be ranked together without any
    calibration. Kept as its own function rather than a flag on
    similarity_scores because the key type differs — a frame is identified by a
    moment, not by a row id.
    """
    return _frame_face_scores(_image_query_faces(image_id))


# ---- Query can be either a photo or a video frame ----
#
# Both share the same ArcFace space (see db.py video_faces comment), so only
# loading the query embeddings differs. Keeping loading and matching separate
# avoids duplicating the max(cosine) logic.

def _image_query_faces(image_id: int) -> list[np.ndarray]:
    return [_unit(r["embedding"]) for r in db.query(
        "SELECT embedding FROM faces WHERE image_id=?", (image_id,))]


def _frame_query_faces(video_id: int, ts: float) -> list[np.ndarray]:
    return [_unit(r["embedding"]) for r in db.query(
        "SELECT embedding FROM video_faces WHERE video_id=? AND ts=?",
        (int(video_id), float(ts)))]


def _image_face_scores(query: list[np.ndarray],
                       exclude: int | None = None) -> dict[int, float]:
    return {key[0]: score for key, score in _matrix_scores(query, "image", exclude).items()}


def _frame_face_scores(query: list[np.ndarray], exclude: tuple | None = None
                       ) -> dict[tuple[int, float], float]:
    return _matrix_scores(query, "frame", exclude)


def similarity_scores_from_frame(video_id: int, ts: float) -> dict[int, float]:
    """Face similarity scores from a video frame against all **photos**.

    Photo and frame faces share one ArcFace space and persons table, so frame
    queries require no calibration relative to photo queries.
    """
    return _image_face_scores(_frame_query_faces(video_id, ts))


def frame_similarity_scores_from_frame(video_id: int, ts: float
                                       ) -> dict[tuple[int, float], float]:
    """Same as above, against sampled video frames (excluding the query frame itself)."""
    return _frame_face_scores(_frame_query_faces(video_id, ts),
                              exclude=(int(video_id), float(ts)))


def similar_by_face(image_id: int, limit: int = 60) -> dict:
    query = [_unit(r["embedding"]) for r in db.query(
        "SELECT embedding FROM faces WHERE image_id=?", (image_id,))]
    if not query:
        return {"total": 0, "items": [],
                "message": "This image has no indexed face."}
    best = _image_face_scores(query, exclude=image_id)
    video_best: dict[int, tuple[float, float]] = {}
    for (video_id, ts), score in _frame_face_scores(query).items():
        current = video_best.get(video_id)
        if current is None or score > current[0]:
            video_best[video_id] = (score, ts)
    ranked = sorted(
        ([('image', candidate, score, None) for candidate, score in best.items()]
         + [('video', candidate, score_ts[0], score_ts[1])
            for candidate, score_ts in video_best.items()]),
        key=lambda item: item[2], reverse=True)[:limit]
    if not ranked:
        return {"total": 0, "items": []}
    ids = [entity_id for kind, entity_id, _, _ in ranked if kind == "image"]
    meta = {}
    if ids:
        placeholders = ",".join("?" * len(ids))
        meta = {r["id"]: r for r in db.query(
            f"SELECT id, path, width, height, taken_at, rating FROM images "
            f"WHERE missing=0 AND id IN ({placeholders})", tuple(ids))}
    video_ids = [entity_id for kind, entity_id, _, _ in ranked if kind == "video"]
    video_meta = {}
    if video_ids:
        placeholders = ",".join("?" * len(video_ids))
        video_meta = {r["id"]: r for r in db.query(
            f"SELECT id, path, duration, play_status, vcodec, acodec, width, height "
            f"FROM videos WHERE missing=0 AND id IN ({placeholders})", tuple(video_ids))}
    items = []
    for kind, candidate, score, ts in ranked:
        if kind == "video":
            row = video_meta.get(candidate)
            if row:
                items.append({"type": "video", "video_id": candidate,
                              "name": Path(row["path"]).name,
                              "duration": row["duration"],
                              "play_status": row["play_status"],
                              "vcodec": row["vcodec"], "acodec": row["acodec"],
                              "width": row["width"], "height": row["height"],
                              "rep_ts": ts, "segments": [],
                              "score": round(score, 4),
                              "explain": {"face_similarity": round(score, 4)}})
            continue
        row = meta.get(candidate)
        if not row:
            continue
        items.append({"type": "image", "id": candidate, "path": row["path"],
                      "name": Path(row["path"]).name, "width": row["width"],
                      "height": row["height"], "taken_at": row["taken_at"],
                      "rating": row["rating"], "score": round(score, 4),
                      "explain": {"face_similarity": round(score, 4)}})
    return {"total": len(best) + len(video_best), "items": items,
            "score_kind": "face_cosine"}
