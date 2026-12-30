"""Shared pytest fixtures. Every test runs against an isolated SQLite DB
under pytest's tmp_path — the real data/ directory is never touched.

app/db.py resolves DATA_DIR (and everything derived from it) once at
import time, but every other app module does `from . import db` and reads
`db.XXX` at call time, not at import time — so monkeypatching the path
constants directly on the already-imported `app.db` module, plus resetting
its thread-local connection, is enough to redirect every module for the
duration of one test without needing importlib.reload anywhere (which
would risk re-running @jobs.register decorators and duplicating handlers).
"""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.db as db  # noqa: E402
import app.search as search  # noqa: E402


@pytest.fixture(autouse=True)
def no_background_worker(monkeypatch):
    """Unit tests inspect queued jobs but never run real model/FFmpeg workers."""
    import app.jobs as jobs
    monkeypatch.setattr(jobs, "ensure_worker_started", lambda: None)


@pytest.fixture
def app_db(tmp_path, monkeypatch):
    """Isolated db module state for one test. Yields the db module itself
    (tests call db.query/db.execute/db.now directly, same as app code)."""
    data_dir = tmp_path / "data"
    monkeypatch.setattr(db, "DATA_DIR", data_dir)
    monkeypatch.setattr(db, "DB_PATH", data_dir / "library.sqlite3")
    monkeypatch.setattr(db, "THUMB_DIR", data_dir / "thumbs")
    monkeypatch.setattr(db, "MODELS_DIR", data_dir / "models")
    monkeypatch.setattr(db, "VIDEO_THUMB_DIR", data_dir / "thumbs" / "video")
    monkeypatch.setattr(db, "TRANSCODE_DIR", data_dir / "transcodes")
    monkeypatch.setattr(db, "BACKUP_DIR", data_dir / "backups")
    monkeypatch.setattr(db, "TRASH_DIR", data_dir / "trash")
    monkeypatch.setattr(db, "MOMENT_DIR", data_dir / "moments")
    monkeypatch.setattr(db, "UPLOAD_DIR", data_dir / "uploads")
    monkeypatch.setattr(db, "_local", threading.local())
    db.init_db()
    # search.py caches embedding/video matrices in module-level globals keyed
    # only by model name (not by which DB they came from) — clear them so a
    # previous test's synthetic vectors can never leak into this one.
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    from app import face, uploads
    face.invalidate_similarity_cache()
    uploads.clear_recent_cache()
    yield db
    conn = getattr(db._local, "conn", None)
    if conn is not None:
        conn.close()
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    face.invalidate_similarity_cache()
    uploads.clear_recent_cache()


@pytest.fixture
def api_client(app_db):
    """A FastAPI TestClient against the isolated app_db, already past the
    auth gate (auth.install() 401s every /api/* route except
    /api/auth/setup|login|status — see app/auth.py). httpx.Client persists
    the Set-Cookie from /api/auth/setup across subsequent requests on the
    same client instance."""
    from fastapi.testclient import TestClient

    import app.main as main

    client = TestClient(main.app)
    r = client.post("/api/auth/setup", json={"password": "test-pass-only"})
    assert r.status_code == 200, r.text
    return client


@pytest.fixture(autouse=True)
def no_network_model(monkeypatch):
    """classifiers.rescore() always attempts a zero-shot text embedding for
    semantic tags (prompt falls back to the tag name, which is never empty).
    Without this, tests would try to load/download the real CLIP model.
    rescore()'s own try/except already treats a failure as "no zero-shot
    signal available" (zs=None) — this just makes that failure immediate
    and deterministic instead of a slow/network-dependent real load.

    DINOv2 is disabled the same way and for the same reason: the video sampler
    now loads it for the scene/overall axes, so an unpatched test would download
    90MB. Tests that want the visual model patch these three back — which is
    also the honest shape, since a test that stubs the embeddings is saying the
    vectors are fake, not that the download succeeded."""
    import app.models as models
    import app.visual_model as visual_model

    def _boom(*a, **k):
        raise RuntimeError("model loading disabled in tests")

    # Second-stage minor check (face detection + age model): skip downloads in tests; no face = allow.
    # tests/test_minor_guard.py swaps in its own fake verdicts.
    import app.minor_guard as minor_guard
    monkeypatch.setattr(minor_guard, "prepare", lambda progress_cb=None: None)
    monkeypatch.setattr(minor_guard, "face_child_probability", lambda image: 0.0)
    monkeypatch.setattr(minor_guard, "_load", lambda progress_cb=None: {})
    # The video stage uses ffmpeg to extract start/end frames; ordinary video tests should not depend on it.
    monkeypatch.setattr(minor_guard, "screen_video", lambda *a, **k: None)

    monkeypatch.setattr(models, "embed_text", _boom)
    monkeypatch.setattr(models, "embed_images", _boom)
    monkeypatch.setattr(visual_model, "load_with_progress", _boom)
    monkeypatch.setattr(visual_model, "embed_images", _boom)
    monkeypatch.setattr(visual_model, "embed_images_with_patches", _boom)
    # Existing clothing tests replace embed_images with a deterministic fake.
    # Route the new masked entry point through that same seam.
    monkeypatch.setattr(
        visual_model, "embed_masked_images",
        lambda images, masks, key=None: list(visual_model.embed_images(images, key=key)))


PRIMARY_MODEL = "SigLIP2-B16"   # matches models.DEFAULT_PRIMARY; tests don't load real models


def unit_vec(dim: int, axis: int) -> np.ndarray:
    """Deterministic orthogonal unit vector (standard basis) — avoids any
    RNG-seed flakiness in similarity/clustering-sensitive tests (dedup and
    diversify compare raw dot products, which only equal cosine similarity
    for unit vectors, matching the real embedding pipeline's invariant)."""
    v = np.zeros(dim, dtype=np.float32)
    v[axis] = 1.0
    return v


def make_tag(db_mod, name: str, feature_space: str = "semantic",
             kind: str = "binary", prompt: str | None = None) -> int:
    return db_mod.execute(
        "INSERT INTO tags(name, group_name, parent_id, feature_space, kind, prompt, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (name, None, None, feature_space, kind, prompt, db_mod.now()))


def make_image(db_mod, path: str, vector: np.ndarray, mtime: float = 0.0,
                indexed: bool = True, model: str = PRIMARY_MODEL) -> int:
    image_id = db_mod.execute(
        "INSERT INTO images(path, directory_id, size, mtime, width, height, indexed_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (path, None, 100, mtime, 10, 10, db_mod.now() if indexed else None))
    db_mod.execute(
        "INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
        (image_id, model, np.asarray(vector, dtype=np.float32).tobytes()))
    return image_id


def make_video(db_mod, path: str) -> int:
    return db_mod.execute("INSERT INTO videos(path, missing) VALUES (?,0)", (path,))


def make_video_frame(db_mod, video_id: int, ts: float, vector: np.ndarray,
                      model: str = PRIMARY_MODEL) -> None:
    db_mod.execute(
        "INSERT INTO video_frames(video_id, ts, model, vector, thumb) VALUES (?,?,?,?,1)",
        (video_id, ts, model, np.asarray(vector, dtype=np.float32).tobytes()))


# ---- synthetic Halpe-26 poses (RTMPose topology) ----

def synth_kp2d(facing: str = "toward"):
    """A bilaterally-symmetric standing pose in normalized image coordinates
    (x, y each in [0,1]; y increases downward), in RTMPose's Halpe-26 layout.

    `facing` controls the left/right x-ordering, which is what
    pose.classify_orientation reads as facing direction: a person facing the
    camera has their LEFT side on the viewer's RIGHT.

    Returns (kp (26,2), score (26,)). Non-core joints are left at 0.5/0.0 so
    tests exercising occlusion can raise exactly the ones they care about.
    """
    import app.pose as pose

    kp = np.full((pose.N_KEYPOINTS, 2), 0.5, dtype=np.float64)
    # (x offset from the midline, y). Positive x = viewer's right.
    body = {
        pose.NOSE: (0.00, 0.30),
        pose.L_EYE: (0.02, 0.29), pose.R_EYE: (-0.02, 0.29),
        pose.L_EAR: (0.04, 0.30), pose.R_EAR: (-0.04, 0.30),
        pose.HEAD: (0.00, 0.25), pose.NECK: (0.00, 0.40),
        pose.HIP_C: (0.00, 0.60),
        pose.L_SH: (0.05, 0.40), pose.R_SH: (-0.05, 0.40),
        pose.L_EL: (0.10, 0.50), pose.R_EL: (-0.10, 0.50),
        pose.L_WR: (0.15, 0.60), pose.R_WR: (-0.15, 0.60),
        pose.L_HIP: (0.03, 0.60), pose.R_HIP: (-0.03, 0.60),
        pose.L_KN: (0.03, 0.75), pose.R_KN: (-0.03, 0.75),
        pose.L_AN: (0.03, 0.90), pose.R_AN: (-0.03, 0.90),
        pose.L_TOE: (0.03, 0.95), pose.R_TOE: (-0.03, 0.95),
        pose.L_HEEL: (0.03, 0.92), pose.R_HEEL: (-0.03, 0.92),
    }
    sign = 1.0 if facing == "toward" else -1.0
    for joint, (dx, y) in body.items():
        kp[joint] = [0.5 + sign * dx, y]
    score = np.zeros(pose.N_KEYPOINTS, dtype=np.float64)
    for joint in list(body) + [pose.L_STOE, pose.R_STOE]:
        score[joint] = 0.9
    return kp, score


def insert_pose_instance(db_mod, image_id, *, desc=None, quality=0.8,
                         person_idx=0, orientation=None, confidence=0.0,
                         head_facing=None, head_confidence=0.0):
    """Insert one pose_instances row with every NOT NULL column filled.

    `desc` is a (N_BONES, 2) float32 bone-direction array; it is stored as
    both the normal and the mirrored descriptor, which is correct for the
    direction-tiled arrays these tests build.
    """
    import app.pose as pose

    if desc is None:
        desc = np.tile(np.array([1.0, 0.0], dtype=np.float32), (pose.N_BONES, 1))
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    return db_mod.execute(
        "INSERT INTO pose_instances(image_id, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (image_id, person_idx, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), quality, orientation or pose.ORIENTATION_UNKNOWN,
         confidence, head_facing or pose.FACING_UNKNOWN, head_confidence))


def bone_directions(direction):
    """A (N_BONES, 2) descriptor with every bone pointing the same way."""
    import app.pose as pose

    v = np.array(direction, dtype=np.float64)
    v = v / np.linalg.norm(v)
    return np.tile(v.astype(np.float32), (pose.N_BONES, 1))


def write_image_file(path, size: tuple[int, int] = (80, 48), *,
                     exif_orientation: int | None = None,
                     fill: tuple[int, int, int] = (230, 190, 150)) -> Path:
    from PIL import Image

    p = Path(path)
    image = Image.new("RGB", size, fill)
    if exif_orientation is None:
        image.save(p, format="PNG")
    else:
        exif = Image.Exif()
        exif[274] = exif_orientation
        image.save(p, format="JPEG", quality=95, exif=exif)
    return p


def add_image_row(db_mod, path, *, missing: int = 0,
                  width: int = 80, height: int = 48) -> int:
    p = Path(path)
    stat = p.stat() if p.is_file() else None
    return db_mod.execute(
        "INSERT INTO images(path,directory_id,size,mtime,width,height,indexed_at,missing) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (str(p), None, stat.st_size if stat else 0, stat.st_mtime if stat else 0,
         width, height, db_mod.now(), missing))


def add_pose_row(db_mod, image_id: int, *, person_idx: int = 0,
                 facing: str = "toward",
                 bbox: tuple[float, float, float, float] = (0.25, 0.2, 0.75, 0.98)) -> int:
    import json

    kp2d, score = synth_kp2d(facing)
    kp = np.column_stack((kp2d, score)).astype(np.float32)
    desc = np.zeros((14, 2), dtype=np.float32)
    desc[:, 0] = 1.0
    confidence = np.ones(14, dtype=np.float32)
    return db_mod.execute(
        "INSERT INTO pose_instances(image_id,person_idx,bbox,kp2d,desc2d,desc2d_mirror,"
        "conf2d,quality2d,orientation,orientation_confidence,head_facing,"
        "head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (image_id, person_idx, json.dumps(list(bbox)), kp.tobytes(),
         desc.tobytes(), desc.tobytes(), confidence.tobytes(), 0.9, "front", 0.9,
         "front", 0.9))


def patch_sam2_segmenter(monkeypatch, result):
    import app.person_masks as person_masks

    calls: list = []

    def fake(image, people, **kw):
        calls.append((image, people))
        return result

    monkeypatch.setattr(person_masks, "segment_people", fake)
    return calls


def make_person_mask(instance_id: int = 1, owned=None, status=None,
                     reason=None, mask=None, box_px=(0, 0, 10, 10),
                     index: int = 0):
    import app.person_masks as person_masks

    if status is None:
        status = person_masks.STATUS_READY
    return person_masks.PersonMask(
        index=index, instance_id=instance_id, box_px=box_px, status=status,
        mask=owned if mask is None else mask, owned=owned, reason=reason,
        scores={"sam_score": 0.9, "kp_coverage": 0.8})


def make_segmentation(size=(64, 48), *, status=None, union=None,
                      sources=("mask",), people=None, contested=None,
                      reason=None) -> dict:
    import app.person_masks as person_masks
    import app.sam2_seg as sam2_seg

    if status is None:
        status = person_masks.STATUS_READY
    width, height = size
    blank = np.zeros((height, width), dtype=bool)
    return {
        "people": list(people) if people is not None else [],
        "union": blank if union is None else union,
        "union_sources": list(sources),
        "contested": blank if contested is None else contested,
        "status": status,
        "reason": reason,
        "version": sam2_seg.MODEL_VERSION,
        "device": "cpu",
        "seconds": 0.01,
    }


def add_face_row(db_mod, image_id: int, vector, person_id=None, idx: int = 0,
                 bbox=(0.1, 0.1, 0.5, 0.5), landmarks=None,
                 det_score: float = 0.99) -> int:
    import json

    return db_mod.execute(
        """INSERT INTO faces
           (image_id, face_idx, bbox, landmarks, embedding, det_score, person_id)
           VALUES (?,?,?,?,?,?,?)""",
        (image_id, idx, json.dumps(list(bbox)), landmarks,
         np.asarray(vector, dtype=np.float32).tobytes(), det_score, person_id))


def add_video_face_row(db_mod, video_id: int, ts: float, vector, person_id=None,
                       idx: int = 0, bbox=(0.1, 0.1, 0.5, 0.5), landmarks=None,
                       det_score: float = 0.99) -> int:
    import json

    return db_mod.execute(
        """INSERT INTO video_faces
           (video_id, ts, face_idx, bbox, landmarks, embedding, det_score, person_id)
           VALUES (?,?,?,?,?,?,?,?)""",
        (video_id, ts, idx, json.dumps(list(bbox)), landmarks,
         np.asarray(vector, dtype=np.float32).tobytes(), det_score, person_id))


def seed_composition_person(db_mod, image_id: int, *, kp=None, desc=None,
                            conf=None, bbox=None, person_idx: int = 0,
                            quality: float = 0.8) -> int:
    import json

    instance_id = insert_pose_instance(
        db_mod, image_id, desc=desc, quality=quality, person_idx=person_idx)
    updates = []
    params = []
    if kp is not None:
        updates.append("kp2d=?")
        params.append(np.asarray(kp, dtype=np.float32).tobytes())
    if conf is not None:
        updates.append("conf2d=?")
        params.append(np.asarray(conf, dtype=np.float32).tobytes())
    if bbox is not None:
        updates.append("bbox=?")
        params.append(json.dumps(list(bbox)))
    if updates:
        params.append(instance_id)
        db_mod.execute(
            f"UPDATE pose_instances SET {', '.join(updates)} WHERE id=?",
            tuple(params))
    return instance_id
