"""New in this round: overall axis (composition.py), library restriction
(`library_candidates` / POST /api/composition/search library=), and
any-ts frame capture (app/frame_capture.py, POST /api/composition/frame).

Synthetic vectors only — no real models, no ffmpeg. Mirrors the style of
tests/test_composition.py and tests/test_composition_api.py.
"""
import numpy as np
import pytest
from PIL import Image

from app import composition, frame_capture, models, pose, regions, search, visual_model
from app import video as video_mod
from app.composition import CompositionError
from tests.conftest import make_image, make_video, make_video_frame, unit_vec

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


def graded(dim: int, near: int, far: int, t: float) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[near] = 1.0 - t
    v[far] = t
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


@pytest.fixture
def dino_off(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)


@pytest.fixture
def videos_on(app_db):
    app_db.set_setting("videos_enabled", "1")


def _img(db, path, scene=None) -> int:
    image_id = make_image(db, path, unit_vec(DIM, 0))
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    if scene is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                      graded(VDIM, 0, 1, scene))
    return image_id


def _embed(db, image_id, vector, model) -> None:
    """Extra embeddings row for a non-primary model (e.g. DINO whole-image)."""
    db.execute("INSERT OR REPLACE INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
              (image_id, model, np.asarray(vector, dtype=np.float32).tobytes()))


def _finished(db):
    ids = [r["id"] for r in db.query("SELECT id FROM images")]
    regions.mark_indexed(regions.AXIS_SCENE, ids)
    search.invalidate_region_cache()
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    pose.invalidate_cache()


def _cond(axis, ref, priority="primary", **extra):
    return {"axis": axis, "reference": {**ref, **extra}, "priority": priority}


def _ids(result):
    return [it["id"] if it["type"] == "image" else ("video", it["video_id"])
            for it in result["items"]]


def _search(client, conditions, **kw):
    return client.post("/api/composition/search", json={"conditions": conditions, **kw})


# ---------- overall axis ----------

def test_overall_ranks_candidates_by_primary_clip_and_excludes_the_reference(
        app_db, dino_off):
    db = app_db
    ref = make_image(db, "ref.jpg", unit_vec(DIM, 0))
    cands = {}
    for name, t in (("C", 0.2), ("D", 0.6), ("E", 0.9)):
        cands[name] = make_image(db, f"{name}.jpg", graded(DIM, 0, 1, t))
    result = composition.search_composition(
        [_cond("overall", {"kind": "image", "image_id": ref})])
    assert result["status"] == "ok"
    assert _ids(result) == [cands["C"], cands["D"], cands["E"]]
    assert ref not in _ids(result)
    assert result["items"][0]["axes"]["overall"]["state"] == "ok"

    resolved = composition.resolve({"kind": "image", "image_id": ref})
    assert resolved["axes"]["overall"] == {"available": True, "reason": None}


def test_overall_unavailable_without_a_primary_embedding_row(app_db, dino_off):
    db = app_db
    no_embed = db.execute(
        "INSERT INTO images(path, directory_id, size, mtime, width, height, indexed_at) "
        "VALUES (?,?,?,?,?,?,?)", ("no_embed.jpg", None, 100, 0.0, 10, 10, db.now()))
    resolved = composition.resolve({"kind": "image", "image_id": no_embed})
    assert resolved["axes"]["overall"]["available"] is False
    assert resolved["axes"]["overall"]["reason"]

    with pytest.raises(CompositionError) as exc:
        composition.search_composition(
            [_cond("overall", {"kind": "image", "image_id": no_embed})])
    assert exc.value.code == "reference_unusable"
    assert exc.value.axis == "overall"


def test_overall_combines_with_scene_using_weakest_link_ordering(app_db, dino_on):
    """Same shape as test_composition.py's _two_axis_library, with "overall"
    (DINO whole-image space, since dino_on) standing in for "clothing"."""
    db = app_db
    a = _img(db, "A.jpg")
    _embed(db, a, unit_vec(6, 0), VKEY)
    b = _img(db, "B.jpg", scene=0.0)
    cands = {}
    for name, overall_t, scene_t in (("C", 0.1, 0.2), ("D", 0.9, 0.05),
                                     ("E", 0.3, 0.4), ("F", 0.5, 0.6)):
        image_id = _img(db, f"{name}.jpg", scene=scene_t)
        _embed(db, image_id, graded(6, 0, 1, overall_t), VKEY)
        cands[name] = image_id
    _finished(db)
    result = composition.search_composition([
        _cond("overall", {"kind": "image", "image_id": a}),
        _cond("scene", {"kind": "image", "image_id": b}),
    ])
    assert result["status"] == "ok"
    # Weakest-percentile order, mirroring test_all_round_c_beats_one_sided_d...:
    # overall names C(1) E(2) F(3) D(4); scene names D(1) C(2) E(3) F(4).
    assert _ids(result) == [cands["C"], cands["E"], cands["D"], cands["F"]]
    top = result["items"][0]
    assert top["axes"]["overall"]["percentile"] == 1.0
    assert top["axes"]["scene"]["percentile"] == 0.75
    assert a not in _ids(result) and b not in _ids(result)


# ---------- library restriction ----------

def test_library_restricts_candidates_to_the_name_filter(api_client, app_db, dino_on):
    db = app_db
    a = _img(db, "A.jpg", scene=0.0)
    keep = _img(db, "keep_1.jpg", scene=0.1)
    drop = _img(db, "drop_1.jpg", scene=0.15)
    _finished(db)

    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": a}}],
                library={"queries": ["name=keep"]})
    assert r.status_code == 200, r.text
    assert _ids(r.json()) == [keep]

    r2 = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": a}}])
    assert r2.status_code == 200
    assert set(_ids(r2.json())) == {keep, drop}


def test_library_invalid_shape_is_a_structured_400(api_client, app_db, dino_on):
    db = app_db
    a = _img(db, "A.jpg", scene=0.0)
    _finished(db)
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": a}}],
                library={"queries": "not-a-list"})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "library_invalid"
    assert r.json()["detail"]["axis"] is None


def test_library_candidates_unit_hard_only_union_and_text_bands(app_db, monkeypatch):
    calls = []

    def fake_search(entries_only=False, **kw):
        calls.append((kw, entries_only))
        if kw.get("q"):
            # 9 hard image entries; the q-lane is cut by text_bands, not by count.
            return {"entries": [("image", i, True, 1.0) for i in range(1, 10)]}
        if kw.get("name_like") == "a":
            return {"entries": [("image", 1, True, 1.0),
                                ("image", 2, False, 0.5),      # soft: dropped
                                ("video", 5, True, 1.0)]}
        return {"entries": [("image", 3, True, 1.0), ("image", 100, True, 1.0)]}

    monkeypatch.setattr(search, "search", fake_search)
    # 1 and 2 clearly match, 4 may be relevant, others are flat (floor disabled).
    monkeypatch.setattr(search, "text_match_z",
                        lambda model, q: ({1: 5.0, 2: 5.0, 4: 2.5}, {}))
    monkeypatch.setattr(search, "TEXT_MIN_POOL", 0)

    scope = composition.library_candidates(
        [{"q": "cat"}, {"name_like": "a"}, {"name_like": "b"}])

    assert scope.videos == {5}
    assert scope.images == {1, 2, 3, 100}
    assert scope.soft_images == {4} and scope.soft_videos == set()
    assert len(calls) == 3
    assert all(entries_only is True for _kw, entries_only in calls)


# ---------- frame_capture.capture ----------

def test_capture_rejects_an_unindexed_video(app_db, videos_on):
    db = app_db
    v = make_video(db, "v.mp4")
    with pytest.raises(frame_capture.FrameCaptureError) as exc:
        frame_capture.capture(v, 5.0)
    assert exc.value.code == "video_unindexed"


def test_capture_snaps_to_a_nearby_existing_frame_without_creating_one(app_db, videos_on):
    db = app_db
    v = make_video(db, "v.mp4")
    db.execute("UPDATE videos SET indexed_at=?, duration=? WHERE id=?", (db.now(), 100.0, v))
    make_video_frame(db, v, 10.0, unit_vec(DIM, 0))

    result = frame_capture.capture(v, 10.05)
    assert result == {"ts": 10.0, "created": False, "reference": False, "errors": []}
    rows = db.query("SELECT ts FROM video_frames WHERE video_id=?", (v,))
    assert [r["ts"] for r in rows] == [10.0]


def test_capture_creates_a_new_frame_and_drives_the_pipeline(app_db, videos_on, monkeypatch):
    db = app_db
    v = make_video(db, "v.mp4")
    db.execute("UPDATE videos SET indexed_at=?, duration=? WHERE id=?", (db.now(), 100.0, v))

    calls = []
    fake_img = Image.new("RGB", (16, 16), color=(120, 130, 140))
    monkeypatch.setattr(video_mod, "extract_frame_at",
                        lambda path, ts, max_side: fake_img)
    monkeypatch.setattr(models, "embed_images",
                        lambda key, imgs: [unit_vec(512, 3)])
    monkeypatch.setattr(pose, "index_video_frame",
                        lambda vid, ts, img, progress_cb=None: calls.append(("pose", vid, ts)))
    monkeypatch.setattr(regions, "index_video_frame_axes",
                        lambda vid, ts, img, dino_model, axes=None:
                            calls.append(("axes", vid, ts)) or {})

    result = frame_capture.capture(v, 12.3456)
    assert result["created"] is True
    assert result["errors"] == []
    ts = result["ts"]
    assert ts == round(12.3456, 3)

    row = db.query("SELECT model FROM video_frames WHERE video_id=? AND ts=?", (v, ts))
    assert row and row[0]["model"] == models.primary_model()
    thumb_path = db.VIDEO_THUMB_DIR / f"{v}_{round(ts * 1000)}.jpg"
    assert thumb_path.exists()
    assert ("pose", v, ts) in calls
    assert any(c[0] == "axes" and c[1] == v and c[2] == ts for c in calls)


def test_capture_clamps_ts_to_before_the_end_of_the_video(app_db, videos_on, monkeypatch):
    db = app_db
    v = make_video(db, "v.mp4")
    db.execute("UPDATE videos SET indexed_at=?, duration=? WHERE id=?", (db.now(), 100.0, v))
    fake_img = Image.new("RGB", (16, 16))
    monkeypatch.setattr(video_mod, "extract_frame_at",
                        lambda path, ts, max_side: fake_img)
    monkeypatch.setattr(models, "embed_images", lambda key, imgs: [unit_vec(512, 3)])
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: None)
    monkeypatch.setattr(regions, "index_video_frame_axes", lambda *a, **k: {})

    result = frame_capture.capture(v, 250.0)
    assert result["ts"] == pytest.approx(99.95)
    assert result["created"] is True


def test_video_config_has_frame_and_thumb_max_side_keys():
    cfg = video_mod.config()
    assert "frame_max_side" in cfg
    assert "thumb_max_side" in cfg


# ---------- POST /api/composition/frame ----------

def test_composition_frame_endpoint_happy_path(api_client, app_db, videos_on, monkeypatch):
    db = app_db
    v = make_video(db, "v.mp4")
    db.execute("UPDATE videos SET indexed_at=?, duration=? WHERE id=?", (db.now(), 100.0, v))
    fake_img = Image.new("RGB", (16, 16))
    monkeypatch.setattr(video_mod, "extract_frame_at",
                        lambda path, ts, max_side: fake_img)
    monkeypatch.setattr(models, "embed_images", lambda key, imgs: [unit_vec(512, 3)])
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: None)
    monkeypatch.setattr(regions, "index_video_frame_axes", lambda *a, **k: {})

    r = api_client.post("/api/composition/frame", json={"video_id": v, "ts": 12.5})
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["kind"] == "frame"
    assert payload["capture"]["created"] is True
    assert payload["capture"]["errors"] == []
    assert payload["axes"]["overall"]["available"] is True


# ---------- reference frames are query-only (not returned as search candidates) ----------

def _stub_pipeline(monkeypatch, vector):
    fake_img = Image.new("RGB", (16, 16))
    monkeypatch.setattr(video_mod, "extract_frame_at", lambda path, ts, max_side: fake_img)
    monkeypatch.setattr(models, "embed_images", lambda key, imgs: [vector])
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: 0)
    monkeypatch.setattr(regions, "index_video_frame_axes", lambda *a, **k: {})


def _indexed_video(db, path="v.mp4"):
    v = make_video(db, path)
    db.execute("UPDATE videos SET indexed_at=?, duration=? WHERE id=?", (db.now(), 100.0, v))
    return v


def test_captured_frame_is_a_query_but_never_a_candidate(app_db, videos_on, dino_off,
                                                         monkeypatch):
    db = app_db
    photo = make_image(db, "photo.jpg", graded(DIM, 0, 1, 0.1))
    other = make_image(db, "other.jpg", graded(DIM, 0, 1, 0.5))
    v = _indexed_video(db)
    make_video_frame(db, v, 10.0, graded(DIM, 0, 1, 0.3))     # sampled frame: stays a candidate
    _stub_pipeline(monkeypatch, graded(DIM, 0, 1, 0.0))        # closest to photo
    captured = frame_capture.capture(v, 42.0)
    assert captured["created"] and captured["reference"]
    _finished(db)

    # From a photo: the reference frame (42s) is excluded; the sampled frame (10s) stays.
    result = composition.search_composition([_cond("overall", {"kind": "image", "image_id": other})])
    videos = [it for it in result["items"] if it["type"] == "video"]
    assert [it["rep_ts"] for it in videos] == [10.0]
    assert result["evaluated"]["frames"] == 1

    # From the reference frame: fully usable as a query.
    as_query = composition.search_composition(
        [_cond("overall", {"kind": "frame", "video_id": v, "ts": captured["ts"]})])
    assert _ids(as_query)[0] == photo

    # Also invisible to the player's sampled-frame list and text search's video frame matrix.
    vids, ts, _ = search.video_frame_matrix()
    assert list(ts) == [10.0]


def test_release_deletes_the_reference_frame_and_leaves_sampled_frames_alone(
        app_db, videos_on, monkeypatch):
    db = app_db
    v = _indexed_video(db)
    make_video_frame(db, v, 10.0, unit_vec(DIM, 0))
    _stub_pipeline(monkeypatch, unit_vec(DIM, 3))
    ts = frame_capture.capture(v, 42.0)["ts"]
    thumb = db.VIDEO_THUMB_DIR / f"{v}_{round(ts * 1000)}.jpg"
    assert thumb.exists()

    assert frame_capture.release(v, 10.0) is False              # sampled frame: untouched
    assert frame_capture.release(v, ts) is True
    assert not db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=?", (v, ts))
    assert not db.query("SELECT 1 FROM reference_frames")
    assert not thumb.exists()
    assert db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=10.0", (v,))


def test_sweep_removes_only_stale_reference_frames(app_db, videos_on, monkeypatch):
    db = app_db
    v = _indexed_video(db)
    _stub_pipeline(monkeypatch, unit_vec(DIM, 3))
    old = frame_capture.capture(v, 20.0)["ts"]
    fresh = frame_capture.capture(v, 30.0)["ts"]
    db.execute("UPDATE reference_frames SET created_at=? WHERE ts=?",
               ("2020-01-01T00:00:00+00:00", old))
    assert frame_capture.sweep() == 1
    left = [r["ts"] for r in db.query("SELECT ts FROM reference_frames")]
    assert left == [fresh]


def test_release_endpoint(api_client, app_db, videos_on, monkeypatch):
    db = app_db
    v = _indexed_video(db)
    _stub_pipeline(monkeypatch, unit_vec(DIM, 3))
    r = api_client.post("/api/composition/frame", json={"video_id": v, "ts": 5.0})
    assert r.json()["capture"]["reference"] is True
    ts = r.json()["ts"]
    assert api_client.post("/api/composition/frame/release",
                           json={"video_id": v, "ts": ts}).json() == {"released": True}
    assert api_client.post("/api/composition/frame/release",
                           json={"video_id": v, "ts": ts}).json() == {"released": False}


def test_composition_frame_endpoint_unindexed_video_is_400(api_client, app_db, videos_on):
    db = app_db
    v = make_video(db, "v.mp4")
    r = api_client.post("/api/composition/frame", json={"video_id": v, "ts": 1.0})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "video_unindexed"
