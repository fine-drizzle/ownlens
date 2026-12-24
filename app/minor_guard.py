"""兒童照片不進圖庫(legacy/docs/WORK-2026-10-MINOR-GUARD.md)。強制啟用,沒有開關。

兩關都過才擋:

1. 主 CLIP 模型對「十歲以下兒童 / 成人(含看起來年輕的成人)/ 沒有人」三組句子
   做 zero-shot,兒童那組機率 ≥ ``CLIP_CANDIDATE`` 才算候選 —— 候選很少,第二關
   的成本只落在它們身上;
2. 在候選圖裡找臉(OpenCV YuNet),每張臉裁切後交給臉部年齡分類器,任一張臉
   「Child 0-12」機率 ≥ ``FACE_CHILD`` 才擋。

**找不到臉的圖不擋**:正式庫試算(全是成人)裡,沒有臉的誤判連整張圖的年齡
判斷也救不回來,只有「要看到兒童的臉」能做到零誤判。門檻刻意寫死、不放進設定:
調到極端值就等於把功能關掉。

擋下的圖:

- 不建縮圖(掃描管線把縮圖延到這一關之後才寫)、不存任何向量;
- ``images`` 那一列標 ``missing=1``,所以每個「讀取端一律過濾 missing=0」的查詢
  自動看不到它;``minor_blocks`` 記下當時的 size/mtime,檔案沒變就不再處理;
- 已經在庫裡的圖由 :func:`sweep` 用存好的主模型向量補判一次(每次掃描尾端跑,
  只處理還沒判過的圖 —— 換主模型或換判斷版本會重判)。

**影片**擋整支:同樣兩關判一幀,過了之後再從原影片抽那一幀前後 ±2 秒共 7 幀
(``VIDEO_NEIGHBOR_OFFSETS``),臉部兒童機率的**中位數** ≥ ``VIDEO_MEDIAN`` 才擋 ——
影片幀是照片的四倍多,只看一幀的話,成人演員某個角度的一瞬間就會被抓到(正式庫
試算 3 支誤判,7 幀中位數之後 0 支)。擋下時清掉幀、縮圖、轉檔產物,``videos``
標 ``missing=1``;時刻收藏的原尺寸副本(``data/moments``)是使用者資料,留著但
所有讀它的 API 都回 404。

**從不刪除使用者的檔案**:誤判只是這張圖不出現在 app 裡,原檔原封不動。
手動標記(labels)也保留,跟 ``artifacts.invalidate_image`` 同一個取捨。誤判可以
用 :func:`allow` 放行:那一列留著 ``allowed=1``,之後不再判它(檔案換了才重判)。
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from . import artifacts, db, downloads, licenses
from .i18n import N_

ARTIFACT = "minor_guard"
# 判斷邏輯的版本;改了句子、門檻或模型就加一,讓 sweep 重判整個圖庫。
GUARD_VERSION = 2
# CLIP 的 logit scale(OpenCLIP ViT 系列訓練後約 100);只用來把餘弦相似度
# 換成 softmax 機率,三組句子之間的相對大小才是判斷依據。
LOGIT_SCALE = 100.0
CLIP_CANDIDATE = 0.3
FACE_CHILD = 0.7
FACE_MIN_SIDE = 24          # 像素;更小的臉年齡模型看不出東西
FACE_MARGIN = 0.3           # 裁切時臉框四周各多留 30%
FACE_DETECTION_THRESHOLD = 0.6
DETECT_MAX_SIDE = 960       # 偵測時先縮到這個長邊;裁切仍從原圖取
VIDEO_NEIGHBOR_OFFSETS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)   # 秒
VIDEO_MEDIAN = 0.7
VIDEO_FRAME_MAX_SIDE = 1280

CHILD_PROMPTS = (
    "a photo of a baby",
    "a photo of a toddler",
    "a photo of a young child under ten years old",
    "a photo of a little kid in kindergarten",
)
# 後半是「看起來年輕的成人」反例:沒有它們,娃娃臉、嬌小的成人會被判成兒童
# (正式庫試算 15 → 2 張)。
ADULT_PROMPTS = (
    "a photo of an adult woman",
    "a photo of an adult man",
    "a photo of a young adult woman",
    "a photo of a young adult man",
    "a photo of a middle-aged person",
    "a photo of an elderly person",
    "a photo of a group of adults",
    "a photo of a petite young woman",
    "a photo of a cute young woman in cosplay",
    "a photo of an adult woman in a school uniform costume",
    "a photo of a young woman with a baby face",
    "a photo of a slim adult model",
    "a photo of an adult woman in lingerie",
    "a selfie of a young adult woman",
    "a photo of an asian young woman",
)
NEUTRAL_PROMPTS = (
    "a photo with no people in it",
    "a landscape photo",
    "a photo of an object",
    "a photo of food",
    "a photo of an animal",
    "a screenshot",
)

# 臉部年齡分類器(SigLIP2 微調,五個年齡段,第 0 類是 Child 0-12)。
_HF_REPO = "prithivMLmods/Age-Classification-SigLIP2"
_HF_REVISION = "b41e62c0f7b338910c3139c76c183f8dba8a8aca"
AGE_MODEL = {
    "key": "age-siglip2",
    "hf_id": _HF_REPO,
    "revision": _HF_REVISION,
    "files": {
        "config.json": ("043cfa3d3ee98b2fe26db507503376dc4b336845ab2431d2712ec6360915f6e3", 1281),
        "preprocessor_config.json":
            ("9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc", 394),
        "model.safetensors":
            ("7e0205ae229b38817996d56b5106c6843cfa6c93eb460b43e85f8a8d2fabf90a", 371_577_220),
    },
    "approx_download_mb": 355,
    "note": N_("臉部年齡分類(兒童照片不進圖庫)"),
    "license": licenses.APACHE_2_DATA_SOURCE_UNSTATED,
}
CHILD_CLASS = 0

# 臉偵測器:OpenCV Model Zoo 的 YuNet(MIT,約 230 KB;cv2.FaceDetectorYN 內建推論)。
# 刻意不用人物辨識的 SCRFD(InsightFace buffalo_l 只授權非商業研究):這一關是
# 強制的,每個使用者都會下載它,不能是一份需要注意授權的權重。
_YUNET_COMMIT = "f12e12798e8314f7c074a6656816c048dcc95b7a"
FACE_DETECTOR = {
    "key": "yunet",
    "filename": "face_detection_yunet_2023mar.onnx",
    "url": ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
            f"{_YUNET_COMMIT}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "size_bytes": 232_589,
    "license": licenses.MIT,
}

_prompt_cache: dict[str, np.ndarray] = {}
_state: dict = {}
_lock = threading.Lock()
_in_flight = 0
_release_pending = False


def model_dir() -> Path:
    return db.MODELS_DIR / AGE_MODEL["key"]


def detector_path() -> Path:
    return db.MODELS_DIR / FACE_DETECTOR["key"] / FACE_DETECTOR["filename"]


def artifact_model(primary: str) -> str:
    """artifact_status 的 model 欄:主模型 + 判斷版本,任一個變了就重判。"""
    return f"{primary}+guard{GUARD_VERSION}"


# ---------- 第一關:CLIP 候選 ----------

def _prompt_matrix(model_key: str) -> np.ndarray:
    matrix = _prompt_cache.get(model_key)
    if matrix is None:
        from . import models
        prompts = CHILD_PROMPTS + ADULT_PROMPTS + NEUTRAL_PROMPTS
        matrix = np.stack([models.embed_text(model_key, p) for p in prompts]).astype(np.float32)
        _prompt_cache[model_key] = matrix
    return matrix


def child_scores(model_key: str, vectors: np.ndarray) -> np.ndarray:
    """每列(L2 正規化的圖片向量)屬於「兒童」那組句子的機率,0..1。"""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    if not len(vectors):
        return np.zeros(0, dtype=np.float64)
    logits = (vectors @ _prompt_matrix(model_key).T).astype(np.float64) * LOGIT_SCALE
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs[:, :len(CHILD_PROMPTS)].sum(axis=1)


# ---------- 第二關:臉部年齡 ----------

def is_downloaded() -> bool:
    return detector_path().is_file() and all(
        (model_dir() / name).is_file() for name in AGE_MODEL["files"])


def download(progress_cb=None) -> None:
    """抓固定版本的臉偵測器與年齡模型並驗 sha256;已經在的檔案也驗
    (離線模型包是手動複製的)。"""
    path = detector_path()
    if path.is_file():
        downloads.verify_installed(path, FACE_DETECTOR["sha256"], FACE_DETECTOR["filename"])
    else:
        downloads.fetch(FACE_DETECTOR["url"], path, expected_bytes=FACE_DETECTOR["size_bytes"],
                        sha256=FACE_DETECTOR["sha256"])
    base = downloads.endpoint().rstrip("/")
    for name, (digest, size) in AGE_MODEL["files"].items():
        path = model_dir() / name
        if path.is_file():
            downloads.verify_installed(path, digest, name)
            continue

        def relay(p: dict, total=size) -> None:
            if progress_cb and p.get("phase") == "downloading_model":
                got = p.get("downloaded", 0)
                progress_cb({"model": AGE_MODEL["key"], "pct": int(got / total * 100),
                             "mb_done": got // (1 << 20), "mb_total": total // (1 << 20)})

        downloads.fetch(f"{base}/{_HF_REPO}/resolve/{_HF_REVISION}/{name}", path,
                        expected_bytes=size, sha256=digest, progress_cb=relay)


def prepare(progress_cb=None) -> None:
    """掃描開始前載入(第一次會下載)。失敗就讓掃描失敗 —— 判斷不了就不建索引。"""
    _load(progress_cb)


def _load(progress_cb=None) -> dict:
    with _lock:
        if _state:
            return dict(_state)
        download(progress_cb)
        from . import models
        import cv2
        import torch
        from transformers import AutoImageProcessor, SiglipForImageClassification
        detector = cv2.FaceDetectorYN.create(str(detector_path()), "", (320, 320),
                                             FACE_DETECTION_THRESHOLD, 0.3, 50)
        device = models.get_device()
        processor = AutoImageProcessor.from_pretrained(str(model_dir()))
        model = SiglipForImageClassification.from_pretrained(str(model_dir())).eval().to(device)
        _state.update(detector=detector, processor=processor, model=model,
                      device=device, torch=torch)
        return dict(_state)


def _acquire_state(progress_cb=None) -> dict:
    global _in_flight, _release_pending
    state = _load(progress_cb)
    with _lock:
        if not _state and state:
            _state.update(state)
        _release_pending = False
        _in_flight += 1
        return dict(_state) if _state else state


def _finish_use() -> None:
    global _in_flight, _release_pending
    torch_mod = None
    with _lock:
        if _in_flight > 0:
            _in_flight -= 1
        if _in_flight == 0 and _release_pending:
            _release_pending = False
            torch_mod = _state.get("torch")
            _state.clear()
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def release() -> None:
    """掃描結束就放掉(年齡模型約 370MB;下次掃描再載)。"""
    global _release_pending
    with _lock:
        if _in_flight > 0:
            _release_pending = True
            return
        torch_mod = _state.get("torch")
        _state.clear()
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _face_crops(rgb: np.ndarray, boxes) -> list[Image.Image]:
    h, w = rgb.shape[:2]
    crops = []
    for x1, y1, x2, y2 in boxes:
        if min(x2 - x1, y2 - y1) < FACE_MIN_SIDE:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(x2 - x1, y2 - y1) * (1 + 2 * FACE_MARGIN) / 2
        a, b = int(max(0, cx - half)), int(max(0, cy - half))
        c, d = int(min(w, cx + half)), int(min(h, cy + half))
        if c - a >= FACE_MIN_SIDE and d - b >= FACE_MIN_SIDE:
            crops.append(Image.fromarray(np.ascontiguousarray(rgb[b:d, a:c])))
    return crops


def detect_faces(rgb: np.ndarray, detector) -> list[tuple[float, float, float, float]]:
    """YuNet 找臉;回傳原圖座標的 (x1, y1, x2, y2)。"""
    import cv2
    h, w = rgb.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = rgb if scale == 1.0 else cv2.resize(
        rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    bgr = np.ascontiguousarray(small[:, :, ::-1])
    detector.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, faces = detector.detect(bgr)
    if faces is None:
        return []
    return [(x / scale, y / scale, (x + fw) / scale, (y + fh) / scale)
            for x, y, fw, fh in faces[:, :4]]


def face_child_probability(image: Image.Image) -> float:
    """圖中所有臉「Child 0-12」機率的最大值;找不到夠大的臉回 0。"""
    state = _acquire_state()
    try:
        rgb = np.asarray(image.convert("RGB"))
        with _lock:   # FaceDetectorYN 有內部狀態(input size),不能兩條執行緒共用
            boxes = detect_faces(rgb, state["detector"])
        crops = _face_crops(rgb, boxes)
        if not crops:
            return 0.0
        torch = state["torch"]
        with torch.no_grad():
            inputs = state["processor"](images=crops, return_tensors="pt").to(state["device"])
            probs = torch.softmax(state["model"](**inputs).logits, dim=-1)
        return float(probs[:, CHILD_CLASS].max().item())
    finally:
        _finish_use()


# ---------- 判斷與擋下 ----------

def screen(model_key: str, image_ids: list[int], vectors: np.ndarray,
           pixels) -> dict[int, float]:
    """判斷一批圖;回傳要擋的 ``{image_id: 臉部兒童機率}``(還沒擋,由呼叫端決定時機)。

    ``pixels(image_id)`` 回傳那張圖的 PIL 影像,只有 CLIP 候選才會被呼叫。
    單張圖在第二關出錯時當成要擋(fail-closed,分數記 -1);誤判可以放行,漏網不行。
    """
    if not image_ids:
        return {}
    scores = child_scores(model_key, vectors)
    candidates = [int(i) for i, s in zip(image_ids, scores) if s >= CLIP_CANDIDATE]
    allowed = _allowed_ids(candidates)
    candidates = [i for i in candidates if i not in allowed]
    if candidates:
        _load()   # 模型載不起來就整批失敗(不標記為判過),不是把候選全擋掉
    hits = {}
    for image_id in candidates:
        try:
            prob = face_child_probability(pixels(image_id))
        except Exception:
            prob = -1.0
        if prob >= FACE_CHILD or prob < 0:
            hits[image_id] = prob
    return hits


def is_blocked(image_id: int) -> bool:
    return bool(db.query("SELECT 1 FROM minor_blocks WHERE image_id=? AND allowed=0",
                         (image_id,)))


def _allowed_ids(image_ids) -> set[int]:
    ids = [int(i) for i in image_ids]
    if not ids:
        return set()
    marks = ",".join("?" * len(ids))
    return {r["image_id"] for r in db.query(
        f"SELECT image_id FROM minor_blocks WHERE allowed=1 AND image_id IN ({marks})", ids)}


def block(image_id: int, score: float, model_key: str) -> None:
    """擋下一張圖:清掉所有衍生資料與縮圖、標 missing,記下當時的檔案指紋。"""
    row = db.query("SELECT size, mtime FROM images WHERE id=?", (image_id,))
    if not row:
        return
    size, mtime = row[0]["size"], row[0]["mtime"]
    fingerprint = artifacts.source_fingerprint(size, mtime)
    artifacts.invalidate_image(image_id, fingerprint)
    with db.transaction():
        db.execute("DELETE FROM ocr_texts WHERE image_id=?", (image_id,))
        db.execute("DELETE FROM tag_suggestions WHERE image_id=?", (image_id,))
        db.execute("UPDATE images SET missing=1 WHERE id=?", (image_id,))
        db.execute(
            "INSERT OR REPLACE INTO minor_blocks(image_id, size, mtime, score, model, "
            "blocked_at, allowed) VALUES (?,?,?,?,?,?,0)",
            (image_id, size, mtime, float(score), artifact_model(model_key), db.now()))
        artifacts.set_status("image", image_id, ARTIFACT, "ready",
                             model=artifact_model(model_key), fingerprint=fingerprint,
                             detail={"blocked": True, "score": round(float(score), 4)})


def mark_passed(image_ids, model_key: str, fingerprints: dict[int, str] | None = None) -> None:
    fingerprints = fingerprints or {}
    with db.transaction():
        for image_id in image_ids:
            artifacts.ready("image", image_id, ARTIFACT, model=artifact_model(model_key),
                            fingerprint=fingerprints.get(image_id))


def release_if_changed(image_id: int, size, mtime) -> bool:
    """被擋/放行過的檔案內容換了(size/mtime 不同):解除記錄,讓掃描重新判斷。

    回傳 True 表示這一列仍然被擋、掃描應該跳過它。
    """
    rows = db.query("SELECT size, mtime, allowed FROM minor_blocks WHERE image_id=?",
                    (image_id,))
    if not rows:
        return False
    if rows[0]["size"] == size and rows[0]["mtime"] == mtime:
        return not rows[0]["allowed"]
    db.execute("DELETE FROM minor_blocks WHERE image_id=?", (image_id,))
    return False


def allow(image_id: int) -> bool:
    """放行一張誤判的圖:下次掃描照常建索引,之後不再判它。"""
    if not is_blocked(image_id):
        return False
    with db.transaction():
        db.execute("UPDATE minor_blocks SET allowed=1 WHERE image_id=?", (image_id,))
        db.execute("UPDATE images SET missing=0 WHERE id=?", (image_id,))
    return True


def blocked_items() -> list[dict]:
    """被擋的檔案清單(只有路徑與分數,刻意不給縮圖)。"""
    return [dict(r) for r in db.query(
        """SELECT b.image_id, i.path, b.score, b.model, b.blocked_at
           FROM minor_blocks b JOIN images i ON i.id=b.image_id
           WHERE b.allowed=0 ORDER BY b.score DESC""")]


def _open_oriented(path: str) -> Image.Image:
    from .image_io import oriented_rgb
    with Image.open(path) as original:
        return oriented_rgb(original)


def sweep(context=None, *, batch: int = 2048) -> dict:
    """用存好的主模型向量補判還沒判過的圖(既有圖庫、換主模型、換判斷版本)。"""
    from . import models
    model_key = models.primary_model()
    rows = db.query(
        """SELECT i.id, i.path, e.vector FROM images i
           JOIN embeddings e ON e.image_id=i.id AND e.model=?
           WHERE i.missing=0 AND NOT EXISTS (
               SELECT 1 FROM artifact_status a
               WHERE a.entity_type='image' AND a.entity_id=i.id
                 AND a.artifact=? AND a.model=? AND a.state='ready')
           ORDER BY i.id""", (model_key, ARTIFACT, artifact_model(model_key)))
    checked = blocked = 0
    for start in range(0, len(rows), batch):
        if context is not None:
            context.checkpoint()
        chunk = rows[start:start + batch]
        ids = [r["id"] for r in chunk]
        paths = {r["id"]: r["path"] for r in chunk}
        vectors = np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in chunk])
        hits = screen(model_key, ids, vectors, lambda i: _open_oriented(paths[i]))
        for image_id, score in hits.items():
            block(image_id, score, model_key)
        mark_passed([i for i in ids if i not in hits], model_key)
        checked += len(ids)
        blocked += len(hits)
    return {"checked": checked, "blocked": blocked}


# ---------- 影片 ----------

def video_neighbor_median(path: str, ts: float, center: Image.Image | None = None) -> float:
    """候選幀前後 7 幀的臉部兒童機率中位數(抽不到的幀不算;一幀都沒有回 0)。"""
    from . import video
    values = []
    for offset in VIDEO_NEIGHBOR_OFFSETS:
        t = max(0.0, ts + offset)
        if offset == 0 and center is not None:
            image = center
        else:
            try:
                image = video.extract_frame_at(path, t, VIDEO_FRAME_MAX_SIDE)
            except Exception:
                continue
        values.append(face_child_probability(image))
    return float(np.median(values)) if values else 0.0


def screen_video(model_key: str, video_id: int, path: str, timestamps, vectors,
                 frames: dict | None = None) -> tuple[float, float] | None:
    """一支影片的一批幀;判為兒童回 ``(ts, 中位數)``,否則 None。

    ``frames`` 是手上已解碼的 ``{ts: 影像}``(索引時);沒有的就從原檔抽。
    單幀出錯時當成要擋(fail-closed,分數 -1),同照片。
    """
    if not len(timestamps) or is_video_allowed(video_id):
        return None
    scores = child_scores(model_key, vectors)
    candidates = [float(t) for t, sc in zip(timestamps, scores) if sc >= CLIP_CANDIDATE]
    if not candidates:
        return None
    _load()
    from . import video
    frames = frames or {}
    for ts in candidates:
        try:
            center = frames.get(ts)
            if center is None:
                center = video.extract_frame_at(path, ts, VIDEO_FRAME_MAX_SIDE)
            if face_child_probability(center) < FACE_CHILD:
                continue
            median = video_neighbor_median(path, ts, center)
        except Exception:
            return ts, -1.0
        if median >= VIDEO_MEDIAN:
            return ts, median
    return None


def is_video_blocked(video_id: int) -> bool:
    return bool(db.query("SELECT 1 FROM minor_video_blocks WHERE video_id=? AND allowed=0",
                         (video_id,)))


def is_video_allowed(video_id: int) -> bool:
    return bool(db.query("SELECT 1 FROM minor_video_blocks WHERE video_id=? AND allowed=1",
                         (video_id,)))


def block_video(video_id: int, ts: float, score: float, model_key: str,
                *, lease_owner=None) -> None:
    """擋下整支影片:清掉所有衍生資料(幀、縮圖、轉檔)、標 missing。"""
    from . import video
    row = db.query("SELECT size, mtime FROM videos WHERE id=?", (video_id,))
    if not row:
        return
    video.purge_video_derived(video_id, lease_owner=lease_owner)
    with db.transaction():
        db.execute("DELETE FROM reference_frames WHERE video_id=?", (video_id,))
        db.execute("DELETE FROM moment_frames WHERE video_id=?", (video_id,))
        db.execute("DELETE FROM minor_video_checks WHERE video_id=?", (video_id,))
        db.execute("UPDATE videos SET missing=1 WHERE id=?", (video_id,))
        db.execute(
            "INSERT OR REPLACE INTO minor_video_blocks(video_id, size, mtime, score, ts, model, "
            "blocked_at, allowed) VALUES (?,?,?,?,?,?,?,0)",
            (video_id, row[0]["size"], row[0]["mtime"], float(score), float(ts),
             artifact_model(model_key), db.now()))


def mark_video_checked(video_id: int, model_key: str, max_rowid: int) -> None:
    db.execute(
        "INSERT OR REPLACE INTO minor_video_checks(video_id, model, max_rowid) VALUES (?,?,?)",
        (video_id, artifact_model(model_key), int(max_rowid)))


def release_video_if_changed(video_id: int, size, mtime) -> bool:
    """同 :func:`release_if_changed`,影片版。回傳 True = 仍然被擋。"""
    rows = db.query("SELECT size, mtime, allowed FROM minor_video_blocks WHERE video_id=?",
                    (video_id,))
    if not rows:
        return False
    if rows[0]["size"] == size and rows[0]["mtime"] == mtime:
        return not rows[0]["allowed"]
    db.execute("DELETE FROM minor_video_blocks WHERE video_id=?", (video_id,))
    return False


def allow_video(video_id: int) -> bool:
    """放行一支誤判的影片:下次掃描重新出現,之後不再判它(要重新建索引)。"""
    if not is_video_blocked(video_id):
        return False
    with db.transaction():
        db.execute("UPDATE minor_video_blocks SET allowed=1 WHERE video_id=?", (video_id,))
        db.execute("UPDATE videos SET missing=0 WHERE id=?", (video_id,))
    return True


def sweep_videos(context=None) -> dict:
    """補判影片裡還沒判過的幀(功能上線前就索引好的、之後新增或重寫的幀)。"""
    from . import models
    model_key = models.primary_model()
    tag = artifact_model(model_key)
    rows = db.query(
        """SELECT v.id, v.path, MAX(f.rowid) AS top, COALESCE(c.max_rowid, 0) AS seen
           FROM videos v JOIN video_frames f ON f.video_id=v.id AND f.model=?
           LEFT JOIN minor_video_checks c ON c.video_id=v.id AND c.model=?
           WHERE v.missing=0
           GROUP BY v.id HAVING MAX(f.rowid) > COALESCE(c.max_rowid, 0)
           ORDER BY v.id""", (model_key, tag))
    checked = blocked = 0
    for row in rows:
        if context is not None:
            context.checkpoint()
        frames = db.query(
            "SELECT ts, vector FROM video_frames WHERE video_id=? AND model=? AND rowid>? "
            "ORDER BY ts", (row["id"], model_key, row["seen"]))
        vectors = np.stack([np.frombuffer(f["vector"], dtype=np.float32) for f in frames])
        hit = screen_video(model_key, row["id"], row["path"], [f["ts"] for f in frames], vectors)
        checked += 1
        if hit is None:
            mark_video_checked(row["id"], model_key, row["top"])
        else:
            block_video(row["id"], hit[0], hit[1], model_key)
            blocked += 1
    return {"checked": checked, "blocked": blocked}


def blocked_video_items() -> list[dict]:
    return [dict(r) for r in db.query(
        """SELECT b.video_id, v.path, b.score, b.ts, b.model, b.blocked_at
           FROM minor_video_blocks b JOIN videos v ON v.id=b.video_id
           WHERE b.allowed=0 ORDER BY b.score DESC""")]


def summary() -> dict:
    images = db.query("SELECT COUNT(*) AS n FROM minor_blocks WHERE allowed=0")[0]["n"]
    videos = db.query("SELECT COUNT(*) AS n FROM minor_video_blocks WHERE allowed=0")[0]["n"]
    return {"blocked": int(images), "blocked_videos": int(videos)}
