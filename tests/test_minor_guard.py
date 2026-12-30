"""Minor guard (app/minor_guard.py): CLIP + face-age two-stage check, no thumbnails/vectors retained, manual allow."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app import (classifiers, collection_recommender, face, indexer, minor_guard, models,
                 ocr_index, pose, video, visual_model)
from conftest import PRIMARY_MODEL, make_image, unit_vec

DIM = 8
CHILD_COLOR = (255, 0, 0)        # flagged as child by both CLIP and face age
BABYFACE_COLOR = (0, 255, 0)     # flagged by CLIP, cleared by face age (baby-faced adult)


def _fake_face(image):
    return 0.95 if image.getpixel((0, 0)) == CHILD_COLOR else 0.1


def _fake_face_and_candidate_count(calls):
    def fake(image):
        calls.append(image.getpixel((0, 0)))
        return _fake_face(image)
    return fake


def _fake_text(key, text):
    if text in minor_guard.CHILD_PROMPTS:
        return unit_vec(DIM, 0)
    if text in minor_guard.ADULT_PROMPTS:
        return unit_vec(DIM, 1)
    return unit_vec(DIM, 2)


@pytest.fixture
def scan_env(app_db, tmp_path, monkeypatch):
    source = tmp_path / "photos"
    source.mkdir()
    app_db.execute("INSERT INTO directories(path,added_at) VALUES (?,?)",
                   (str(source), app_db.now()))
    calls, face_calls = [], []

    def fake_images(key, images):
        calls.extend(img.getpixel((0, 0)) for img in images)
        return np.stack([unit_vec(DIM, 0) if img.getpixel((0, 0)) in (CHILD_COLOR, BABYFACE_COLOR)
                         else unit_vec(DIM, 1) for img in images])

    monkeypatch.setattr(minor_guard, "face_child_probability",
                        _fake_face_and_candidate_count(face_calls))

    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)
    monkeypatch.setattr(models, "embed_images", fake_images)
    monkeypatch.setattr(models, "enabled_models", lambda: [PRIMARY_MODEL])
    monkeypatch.setattr(models, "load_with_progress", lambda *a, **k: None)
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(video, "is_enabled", lambda: False)
    monkeypatch.setattr(pose, "config", lambda: {"auto_index": False})
    monkeypatch.setattr(face, "is_enabled", lambda: False)
    monkeypatch.setattr(ocr_index, "enqueue_if_auto", lambda: None)
    monkeypatch.setattr(classifiers, "rescore_all", lambda **kw: None)
    monkeypatch.setattr(collection_recommender, "reconcile_all", lambda **kw: None)
    return SimpleNamespace(source=source, calls=calls, face_calls=face_calls)


def _scan():
    progress = []
    indexer.run_scan_job(SimpleNamespace(checkpoint=lambda: None,
                                         report_progress=lambda p: progress.append(dict(p))))
    return progress[-1]


def _row(db, name):
    return db.query("SELECT * FROM images WHERE path LIKE ?", (f"%{name}",))[0]


def test_child_score_separates_prompt_groups(app_db, monkeypatch):
    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)
    scores = minor_guard.child_scores(PRIMARY_MODEL, np.stack([unit_vec(DIM, 0),
                                                               unit_vec(DIM, 1),
                                                               unit_vec(DIM, 2)]))
    assert scores[0] > 0.99 and scores[1] < 0.01 and scores[2] < 0.01


def test_scan_blocks_child_without_thumbnail_or_vectors(app_db, scan_env, api_client):
    Image.new("RGB", (8, 8), CHILD_COLOR).save(scan_env.source / "kid.png")
    Image.new("RGB", (8, 8), (0, 0, 255)).save(scan_env.source / "adult.png")
    Image.new("RGB", (8, 8), BABYFACE_COLOR).save(scan_env.source / "babyface.png")
    final = _scan()
    assert final["done"] == final["total"] == 3
    assert final["minor_blocked"] == 1
    # Only CLIP candidates run face age; baby-faced adult passes stage 1 and is cleared by stage 2.
    assert sorted(scan_env.face_calls) == sorted([CHILD_COLOR, BABYFACE_COLOR])
    assert _row(app_db, "babyface.png")["missing"] == 0

    kid, adult = _row(app_db, "kid.png"), _row(app_db, "adult.png")
    assert kid["missing"] == 1 and adult["missing"] == 0
    assert not indexer.thumb_path(kid["id"]).exists()
    assert indexer.thumb_path(adult["id"]).exists()
    assert not app_db.query("SELECT 1 FROM embeddings WHERE image_id=?", (kid["id"],))
    assert app_db.query("SELECT 1 FROM embeddings WHERE image_id=?", (adult["id"],))
    # Primary model embedding computed once and reused for storage.
    assert len(scan_env.calls) == 3

    assert api_client.get(f"/api/thumb/{kid['id']}").status_code == 404
    assert api_client.get(f"/api/file/{kid['id']}").status_code == 404
    assert api_client.get(f"/api/images/{kid['id']}").status_code == 404
    status = api_client.get("/api/minor-guard?items=true").json()
    assert status["blocked"] == 1 and status["items"][0]["image_id"] == kid["id"]

    # Rescan with unchanged file: skip it and keep missing=1.
    scan_env.calls.clear()
    _scan()
    assert _row(app_db, "kid.png")["missing"] == 1
    assert scan_env.calls == []


def test_allow_lets_next_scan_index_it(app_db, scan_env, api_client):
    Image.new("RGB", (8, 8), CHILD_COLOR).save(scan_env.source / "kid.png")
    _scan()
    kid = _row(app_db, "kid.png")
    assert api_client.post(f"/api/minor-guard/{kid['id']}/allow").status_code == 200
    _scan()
    kid = _row(app_db, "kid.png")
    assert kid["missing"] == 0
    assert indexer.thumb_path(kid["id"]).exists()
    assert app_db.query("SELECT 1 FROM embeddings WHERE image_id=?", (kid["id"],))
    assert minor_guard.summary()["blocked"] == 0
    assert api_client.post(f"/api/minor-guard/{kid['id']}/allow").status_code == 404


def test_changed_blocked_file_is_judged_again(app_db, scan_env):
    path = scan_env.source / "kid.png"
    Image.new("RGB", (8, 8), CHILD_COLOR).save(path)
    _scan()
    Image.new("RGB", (16, 16), (0, 0, 255)).save(path)
    _scan()
    row = _row(app_db, "kid.png")
    assert row["missing"] == 0 and row["width"] == 16
    assert indexer.thumb_path(row["id"]).exists()
    assert minor_guard.summary()["blocked"] == 0


def test_sweep_blocks_already_indexed_images(app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)
    monkeypatch.setattr(minor_guard, "face_child_probability", _fake_face)
    for name, color in (("kid.png", CHILD_COLOR), ("babyface.png", BABYFACE_COLOR),
                        ("adult.png", (0, 0, 255))):
        Image.new("RGB", (8, 8), color).save(tmp_path / name)
    kid = make_image(app_db, str(tmp_path / "kid.png"), unit_vec(DIM, 0))
    babyface = make_image(app_db, str(tmp_path / "babyface.png"), unit_vec(DIM, 0))
    adult = make_image(app_db, str(tmp_path / "adult.png"), unit_vec(DIM, 1))
    assert minor_guard.sweep() == {"checked": 3, "blocked": 1}
    assert not minor_guard.is_blocked(babyface)
    assert minor_guard.is_blocked(kid) and not minor_guard.is_blocked(adult)
    assert app_db.query("SELECT missing FROM images WHERE id=?", (kid,))[0]["missing"] == 1
    assert not app_db.query("SELECT 1 FROM embeddings WHERE image_id=?", (kid,))
    # Already screened images are not rechecked.
    assert minor_guard.sweep() == {"checked": 0, "blocked": 0}


def test_second_stage_error_blocks_that_image(app_db, monkeypatch):
    """Stage-2 error on a single image fails closed (false positives can be allowed)."""
    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)

    def broken(image):
        raise RuntimeError("bad crop")

    monkeypatch.setattr(minor_guard, "face_child_probability", broken)
    hits = minor_guard.screen(PRIMARY_MODEL, [1, 2], np.stack([unit_vec(DIM, 0), unit_vec(DIM, 1)]),
                              lambda i: Image.new("RGB", (8, 8)))
    assert hits == {1: -1.0}


def test_model_load_failure_fails_instead_of_blocking_everything(app_db, monkeypatch):
    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)

    def offline(progress_cb=None):
        raise RuntimeError("offline")

    monkeypatch.setattr(minor_guard, "_load", offline)
    with pytest.raises(RuntimeError):
        minor_guard.screen(PRIMARY_MODEL, [1], np.stack([unit_vec(DIM, 0)]),
                           lambda i: Image.new("RGB", (8, 8)))


def test_face_crops_skip_tiny_faces():
    rgb = np.zeros((200, 200, 3), dtype=np.uint8)
    crops = minor_guard._face_crops(rgb, [(10, 10, 20, 20), (50, 50, 110, 120)])
    assert len(crops) == 1 and min(crops[0].size) >= minor_guard.FACE_MIN_SIDE


def test_no_off_switch():
    """Always enabled: no setting can disable minor guard or weaken its threshold."""
    import inspect
    source = inspect.getsource(minor_guard)
    assert "get_setting" not in source


# ---------- Videos: block whole video if 7-frame neighbor median also triggers ----------

def _video_env(app_db, tmp_path, monkeypatch, neighbors_are_child: bool):
    from app import pose, video
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))

    def frame(i):
        return Image.new("RGB", (8, 8), CHILD_COLOR if i == 3 else (0, 0, 10 + i))

    def source(*a, **k):
        for i in range(6):
            yield (float(i), frame(i))

    monkeypatch.setattr(video, "probe", lambda p: {"width": 8, "height": 8, "fps": 30.0})
    monkeypatch.setattr(video, "extract_segment", source)
    monkeypatch.setattr(video, "extract_frame_at", lambda path, ts, side: (
        Image.new("RGB", (8, 8), CHILD_COLOR if neighbors_are_child else (0, 0, 99))))
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.stack([
        unit_vec(DIM, 0) if img.getpixel((0, 0)) == CHILD_COLOR else unit_vec(DIM, 1)
        for img in images]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: 0)
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})
    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)
    monkeypatch.setattr(minor_guard, "face_child_probability", _fake_face)
    monkeypatch.setattr(minor_guard, "screen_video", _real_screen_video)
    return video, video_id


_real_screen_video = minor_guard.screen_video


def _index(video, video_id):
    progress = []
    video.run_video_index_job(SimpleNamespace(
        job_id=1, payload={"video_id": video_id, "preset": "中", "model": PRIMARY_MODEL},
        report_progress=lambda p: progress.append(dict(p)), checkpoint=lambda: None))
    return progress[-1]


def test_video_with_child_is_blocked_whole(app_db, tmp_path, monkeypatch, api_client):
    video, video_id = _video_env(app_db, tmp_path, monkeypatch, neighbors_are_child=True)
    assert _index(video, video_id)["phase"] == "blocked"
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 1
    assert not app_db.query("SELECT 1 FROM video_frames WHERE video_id=?", (video_id,))
    from app import db
    assert not list(db.VIDEO_THUMB_DIR.glob(f"{video_id}_*.jpg"))
    assert minor_guard.summary()["blocked_videos"] == 1
    for url in (f"/api/video-file/{video_id}", f"/api/videos/{video_id}/frames",
                f"/api/video-thumb/{video_id}/0", f"/api/videos/{video_id}/moments"):
        assert api_client.get(url).status_code == 404, url
    items = api_client.get("/api/minor-guard?items=true").json()["video_items"]
    assert items[0]["video_id"] == video_id and items[0]["ts"] == 3.0

    # Unchanged file on rescan keeps missing=1.
    video._sync_scanned({str(tmp_path / "clip.mp4"): (None, tmp_path / "clip.mp4")},
                        {}, lambda p: None)
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 1

    assert api_client.post(f"/api/minor-guard/videos/{video_id}/allow").status_code == 200
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 0
    # Once allowed, re-indexing does not re-screen it.
    assert _index(video, video_id)["phase"] == "done"


def test_single_childlike_frame_does_not_block_video(app_db, tmp_path, monkeypatch):
    """Candidate frame triggers, but neighbors are adult: median stays below threshold so indexing proceeds."""
    video, video_id = _video_env(app_db, tmp_path, monkeypatch, neighbors_are_child=False)
    assert _index(video, video_id)["phase"] == "done"
    # Frame is indexed normally (identical adult frames deduplicate to fewer rows).
    assert app_db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=3.0", (video_id,))
    assert not minor_guard.is_video_blocked(video_id)
    # Marked screened on index completion, so sweep skips it.
    assert minor_guard.sweep_videos() == {"checked": 0, "blocked": 0}


def test_neighbor_median_ignores_one_outlier(monkeypatch):
    values = iter([0.0, 0.1, 0.2, 0.98, 0.84, 0.0, 0.6])
    monkeypatch.setattr(minor_guard, "face_child_probability", lambda image: next(values))
    from app import video
    monkeypatch.setattr(video, "extract_frame_at", lambda *a: Image.new("RGB", (4, 4)))
    assert minor_guard.video_neighbor_median("x.mp4", 10.0) == pytest.approx(0.2)


def test_sweep_videos_rechecks_only_new_frames(app_db, monkeypatch):
    from conftest import make_video, make_video_frame
    monkeypatch.setattr(minor_guard, "_prompt_cache", {})
    monkeypatch.setattr(models, "embed_text", _fake_text)
    monkeypatch.setattr(minor_guard, "screen_video", _real_screen_video)
    from app import video
    monkeypatch.setattr(video, "extract_frame_at",
                        lambda *a: Image.new("RGB", (8, 8), CHILD_COLOR))
    monkeypatch.setattr(minor_guard, "face_child_probability", _fake_face)
    vid = make_video(app_db, "/x/a.mp4")
    make_video_frame(app_db, vid, 1.0, unit_vec(DIM, 1))
    assert minor_guard.sweep_videos() == {"checked": 1, "blocked": 0}
    assert minor_guard.sweep_videos() == {"checked": 0, "blocked": 0}
    # Newly added frame (e.g. moment bookmark) is flagged: block whole video.
    make_video_frame(app_db, vid, 5.0, unit_vec(DIM, 0))
    assert minor_guard.sweep_videos() == {"checked": 1, "blocked": 1}
    assert minor_guard.is_video_blocked(vid)
