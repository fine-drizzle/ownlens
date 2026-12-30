"""Running DINO on sampled video frames: how scene, exposure, and overall axes
are computed during sampling and forgotten when frames disappear.

No model is loaded here. Three invariants are easy to break silently:

1. A frame's identity is `(video_id, ts)`. The same instant produces two rows
   under CLIP and DINO, so any naive `COUNT(*)` on `video_frames` doubles and
   one status message falsely claims existing frames belong to another model.
2. `region_embeddings.ref_id` has no foreign key. Re-scanning
   `video_pose_instances` deletes and reassigns IDs; failing to purge leaves
   unreachable orphan vectors on every rescan.
3. Producing no vector is a valid outcome (e.g. people filling the frame leaves
   no scene). Using vector existence as progress causes backfill to recompute
   those frames on every run.
"""
import json
import pathlib

import numpy as np
import pytest
from PIL import Image

from app import db as db_mod
from app import models as app_models
from app import pose, regions, video, visual_model
from tests.conftest import unit_vec
from tests.test_clothing_axis import _kp
from tests.test_exposure_axis import FIGURE, _figure_image
from tests.test_scene_axis import GEOM

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL
BBOX = [0.30, 0.10, 0.70, 0.98]      # approximate box of the drawn figure


def _dino(monkeypatch, patches=None):
    """A DINOv2 that answers without existing. `patches` all-ones means every
    surviving cell pools to the same direction, so the scene vector's *content*
    is not what these tests are about — its presence and its space are."""
    grid = GEOM["grid"]
    if patches is None:
        patches = np.ones((1, grid[0], grid[1], DIM), dtype=np.float32)
    monkeypatch.setattr(visual_model, "load_with_progress", lambda *a, **k: None)
    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (
            np.tile(unit_vec(DIM, 3), (len(images), 1)), patches, GEOM))
    # Clothing uses two encoders. If both fail, the axis must NOT mark the scan
    # complete (technical failure is not "no clothing to compare"), so without
    # stubs every frame would stay pending forever.
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda images, key=None: np.tile(unit_vec(DIM, 1),
                                                         (len(images), 1)))
    monkeypatch.setattr(app_models, "embed_images",
                        lambda model, images: np.tile(unit_vec(DIM, 2),
                                                      (len(images), 1)))


def _fake_pose_pass(monkeypatch, bbox=BBOX, kp=None):
    """Stand in for the pose detector: one person, at a known box, with the
    painted figure's joints — so exposure has something real to measure."""
    keypoints = _kp(**FIGURE) if kp is None else kp

    def index_video_frame(video_id, ts, rgb, progress_cb=None):
        _insert_instance(video_id, ts, keypoints, bbox)
        return 1
    monkeypatch.setattr(pose, "index_video_frame", index_video_frame)


def _insert_instance(video_id, ts, kp, bbox, person_idx=0) -> int:
    empty = np.zeros(pose.N_BONES * 2, dtype=np.float32).tobytes()
    return db_mod.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, bbox, kp2d, "
        "desc2d, desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, json.dumps(list(bbox)),
         np.asarray(kp, dtype=np.float32).tobytes(), empty, empty,
         np.zeros(pose.N_BONES, dtype=np.float32).tobytes(), 0.9))


def _make_video(app_db, tmp_path, name="clip.mp4") -> int:
    media = tmp_path / name
    media.write_bytes(b"placeholder")
    return app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))


def _run_job(app_db, monkeypatch, video_id, frames, preset="中"):
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: frames)
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack(
        [unit_vec(4, i % 4) for i, _ in enumerate(images)]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})
    progress: list[dict] = []
    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": preset, "model": "SigLIP2-B16"}, lambda p: progress.append(dict(p))))
    return progress[-1] if progress else {}


# ---------- the sampler's own pass ----------

def test_the_axes_run_on_the_frame_the_sampler_just_decoded(app_db, tmp_path,
                                                            monkeypatch):
    """One decode, every cheap axis. The frame is in memory anyway; the
    alternative is re-reading a thumbnail later at a different resolution."""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)

    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE,
                                    VKEY) is not None
    instance = app_db.query(
        "SELECT id FROM video_pose_instances WHERE video_id=?", (video_id,))[0]["id"]
    assert regions.get_vector(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                              regions.COVER_SPACE, regions.COVER_MODEL) is not None
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=? AND ts=1.0", (video_id,))}
    assert scanned == {regions.AXIS_SCENE, regions.AXIS_EXPOSURE,
                       regions.AXIS_CLOTHING}
    assert regions.get_vector(
        regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
        regions.cloth_space("upper", "color"), regions.COLOR_MODEL) is not None


def test_the_overall_axis_gets_the_same_instant_as_a_second_row(app_db, tmp_path,
                                                                monkeypatch):
    """The overall axis needs no new pipeline: `video_frame_matrix` is already keyed
    by model, so DINO's CLS embedding is a second row for the same instant.
    `thumb` and `sharpness` describe the instant rather than the model and must
    be copied over, or ranking treats the frame as missing both."""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)

    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    rows = {r["model"]: r for r in app_db.query(
        "SELECT model, thumb, sharpness, vector FROM video_frames "
        "WHERE video_id=? AND ts=1.0", (video_id,))}
    assert set(rows) == {"SigLIP2-B16", VKEY}
    assert rows[VKEY]["thumb"] == 1
    assert rows[VKEY]["sharpness"] == pytest.approx(rows["SigLIP2-B16"]["sharpness"])
    assert len(np.frombuffer(rows[VKEY]["vector"], dtype=np.float32)) == DIM


def test_the_second_row_is_not_mistaken_for_another_search_model(app_db, tmp_path,
                                                                 monkeypatch):
    """The video page message saying "N frames belong to another model" is for
    search-model switches. DINO rows are derived data; counting them would emit
    a false warning for every video."""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    listed = [v for v in video.list_videos() if v["id"] == video_id][0]

    assert listed["search_issue"] is None
    assert listed["frame_count"] == 1 and listed["all_frame_count"] == 1


def test_a_visual_model_that_will_not_load_does_not_fail_the_video(app_db, tmp_path,
                                                                   monkeypatch):
    """Without DINO the user only loses extra axes; without the primary model the
    video cannot be searched. Those frames must not be marked scanned so backfill
    can pick them up later."""
    def boom(*a, **k):
        raise RuntimeError("no weights, no network")
    monkeypatch.setattr(visual_model, "load_with_progress", boom)
    monkeypatch.setattr(visual_model, "embed_images_with_patches", boom)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)

    last = _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    assert app_db.query("SELECT COUNT(*) c FROM video_frames WHERE video_id=?",
                        (video_id,))[0]["c"] == 1
    assert any("DINOv2" in e for e in last["errors"])
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=?", (video_id,))}
    assert regions.AXIS_SCENE not in scanned
    # Exposure needs no model load and must not wait on DINO
    assert regions.AXIS_EXPOSURE in scanned


# ---------- one frame, directly ----------

def test_exposure_is_measured_with_the_visual_model_off(app_db, tmp_path):
    """Exposure is pure arithmetic and must not wait on a model download."""
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 2.0, _kp(**FIGURE), BBOX)

    stored = regions.index_video_frame_axes(video_id, 2.0, _figure_image(), None)

    assert stored[regions.AXIS_EXPOSURE] == 1
    assert regions.get_vector(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                              regions.COVER_SPACE, regions.COVER_MODEL) is not None
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=?", (video_id,))}
    assert scanned == {regions.AXIS_EXPOSURE}


def test_a_frame_whose_people_fill_it_is_still_marked_as_looked_at(app_db, tmp_path,
                                                                   monkeypatch):
    """People filling the frame means no scene -- a valid answer, not a failure.
    Leaving it unmarked would make every backfill recompute it forever and keep
    coverage below 100%."""
    _dino(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _insert_instance(video_id, 2.0, _kp(**FIGURE), [0.0, 0.0, 1.0, 1.0])

    stored = regions.index_video_frame_axes(video_id, 2.0, _figure_image(), VKEY)

    assert stored[regions.AXIS_SCENE] == 0
    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=? AND axis=?",
        (video_id, regions.AXIS_SCENE))[0]["c"] == 1


def test_a_frame_is_addressed_by_its_time_not_by_a_row_id(app_db, tmp_path,
                                                          monkeypatch):
    """`video_frames` uses INSERT OR REPLACE, which deletes and re-inserts rows
    in SQLite and changes rowid -- frame-level vectors must not key on rowid."""
    _dino(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    db_mod.execute(
        "INSERT INTO video_frames(video_id, ts, model, vector, thumb) VALUES (?,?,?,?,1)",
        (video_id, 2.0, "SigLIP2-B16", unit_vec(4, 0).tobytes()))
    before = app_db.query("SELECT id FROM video_frames WHERE video_id=?",
                          (video_id,))[0]["id"]
    regions.index_video_frame_axes(video_id, 2.0, _figure_image(), VKEY)

    db_mod.execute(
        "INSERT OR REPLACE INTO video_frames(video_id, ts, model, vector, thumb) "
        "VALUES (?,?,?,?,1)", (video_id, 2.0, "SigLIP2-B16", unit_vec(4, 1).tobytes()))
    after = app_db.query(
        "SELECT id FROM video_frames WHERE video_id=? AND model='SigLIP2-B16'",
        (video_id,))[0]["id"]

    assert after != before                      # the premise of the whole design
    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE,
                                    VKEY) is not None


# ---------- forgetting ----------

def test_re_detecting_the_poses_of_a_frame_forgets_their_vectors(app_db, tmp_path,
                                                                 monkeypatch):
    """Re-scanning a frame does DELETE + INSERT and reassigns IDs. Forgetting to
    clear old exposure vectors leaks unreachable rows on every rescan."""
    video_id = _make_video(app_db, tmp_path)
    old = _insert_instance(video_id, 2.0, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, old, regions.COVER_SPACE,
                  regions.COVER_MODEL, np.ones(regions.COVER_DIM, dtype=np.float32))
    regions.mark_video_frame(video_id, 2.0, regions.AXIS_EXPOSURE)
    monkeypatch.setattr(pose, "detect_image", lambda rgb, progress_cb=None: [])

    pose.index_video_frame(video_id, 2.0, _figure_image())

    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 0
    # People changed, so exposure must be recomputed and its scan marker cleared too
    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=?",
        (video_id,))[0]["c"] == 0


def test_purging_a_video_forgets_the_axes_derived_from_it(app_db, tmp_path):
    """`video_frame_regions` cascades from videos, but person vectors live in
    `region_embeddings` without a foreign key -- and purge keeps the videos row."""
    video_id = _make_video(app_db, tmp_path)
    other = _make_video(app_db, tmp_path, "other.mp4")
    for vid in (video_id, other):
        instance = _insert_instance(vid, 2.0, _kp(**FIGURE), BBOX)
        regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                      regions.COVER_SPACE, regions.COVER_MODEL,
                      np.ones(regions.COVER_DIM, dtype=np.float32))
        regions.store_frame(vid, 2.0, regions.SCENE_SPACE, VKEY,
                            unit_vec(DIM, 0))
        regions.mark_video_frame(vid, 2.0, regions.AXIS_SCENE)

    video.purge_video_derived(video_id)

    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 1      # other video is untouched
    assert regions.get_frame_vector(other, 2.0, regions.SCENE_SPACE, VKEY) is not None

    video.purge_video_derived(None)

    assert regions.get_frame_vector(other, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query("SELECT COUNT(*) c FROM video_axis_scans")[0]["c"] == 0


def test_changing_the_preset_forgets_the_old_frames_axes(app_db, tmp_path,
                                                         monkeypatch):
    """Replacing the sample timestamps invalidates all previous frame vectors."""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())], preset="低")

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE,
                                    VKEY) is not None

    _run_job(app_db, monkeypatch, video_id, [(3.0, _figure_image())], preset="高")

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE, VKEY) is None
    assert regions.get_frame_vector(video_id, 3.0, regions.SCENE_SPACE,
                                    VKEY) is not None
    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=? AND ts=1.0",
        (video_id,))[0]["c"] == 0


def test_a_file_whose_bytes_changed_forgets_the_axes_of_its_old_frames(
        app_db, tmp_path, monkeypatch):
    """Same path, different bytes -- the videos row survives while all frames are invalidated."""
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 2.0, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance, regions.COVER_SPACE,
                  regions.COVER_MODEL, np.ones(regions.COVER_DIM, dtype=np.float32))
    regions.store_frame(video_id, 2.0, regions.SCENE_SPACE, VKEY, unit_vec(DIM, 0))
    path = app_db.query("SELECT path FROM videos WHERE id=?", (video_id,))[0]["path"]
    with open(path, "wb") as fh:
        fh.write(b"different bytes entirely")

    video.sync_scanned({path: (None, pathlib.Path(path))},
                       {"videos_seen": 0, "videos_new": 0, "videos_changed": 0,
                        "errors": []}, lambda p: None)

    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 0


# ---------- Read path: these vectors actually participate in ranking ----------
#
# Storing vectors without reading them is the same as not storing them. These
# tests ensure photos and frames share one ranking per space, and that which
# axes see frames is derived from the data rather than hardcoded.

from app import search                                          # noqa: E402
from tests.conftest import make_image, make_video_frame         # noqa: E402
from tests.test_exposure_axis import _cover, _finished, _stored_person  # noqa: E402
from tests.test_scene_axis import DIM as SCENE_DIM              # noqa: E402


def _scene_photo(app_db, path, vector):
    image_id = make_image(app_db, path, unit_vec(512, 0))
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   (db_mod.now(), image_id))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY, vector)
    regions.mark_indexed(regions.AXIS_SCENE, [image_id])
    return image_id


def _scene_frame(app_db, video_id, ts, vector):
    make_video_frame(app_db, video_id, ts, unit_vec(4, 0))
    regions.store_frame(video_id, ts, regions.SCENE_SPACE, VKEY, vector)


def test_the_scene_axis_ranks_a_frame_beside_the_photos(app_db, tmp_path,
                                                        monkeypatch):
    """Photo and frame scene vectors share one space: one query vector, one ranking."""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    query = _scene_photo(app_db, "q.jpg", unit_vec(SCENE_DIM, 0))
    _scene_photo(app_db, "elsewhere.jpg", unit_vec(SCENE_DIM, 1))
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 4.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_region(
        query, regions.SCENE_SPACE, include_images=True, include_frames=True)

    assert warning is None
    assert scores[("video", video_id, 4.0)] == pytest.approx(1.0)
    assert meta["frame_candidates"] == 1
    # Coverage counts library photos only; frames are excluded (the build button is photo-only).
    assert meta["vectors"] == 2


def test_without_video_in_the_query_the_frames_stay_out(app_db, tmp_path,
                                                        monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    query = _scene_photo(app_db, "q.jpg", unit_vec(SCENE_DIM, 0))
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 4.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()

    scores, _, meta = search._axis_region(query, regions.SCENE_SPACE,
                                          include_images=True, include_frames=False)

    assert scores == {} and "frame_candidates" not in meta


def test_asking_only_for_video_no_longer_silences_the_scene_axis(app_db, tmp_path,
                                                                 monkeypatch):
    """When media is restricted to video only, the scene axis previously went silent."""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    query = _scene_photo(app_db, "q.jpg", unit_vec(SCENE_DIM, 0))
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 4.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()

    scores, warning, _ = search._axis_region(query, regions.SCENE_SPACE,
                                             include_images=False, include_frames=True)

    assert list(scores) == [("video", video_id, 4.0)] and warning is None


def test_the_exposure_axis_answers_with_a_frame(app_db, tmp_path):
    """Exposure matches sampled frames, not whole videos -- otherwise one second speaks for another."""
    query = _stored_person(app_db, "q.png", (0.9, 0.9, 0.9, 0.9))
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 7.5, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover((0.9, 0.9, 0.9, 0.9)))
    _finished(app_db)

    scores, warning, meta = search.exposure_scores(query, include_frames=True)

    assert scores[("video", video_id, 7.5)] == pytest.approx(1.0, abs=1e-6)
    assert meta["frame_candidates"] == 1
    assert warning is None


def test_two_people_in_one_frame_collapse_onto_that_frame(app_db, tmp_path):
    """With multiple people in a frame, keep the best match -- same rule as photos."""
    query = _stored_person(app_db, "q.png", (0.9, 0.9, 0.9, 0.9))
    video_id = _make_video(app_db, tmp_path)
    for idx, ratios in enumerate([(0.1, 0.1, 0.1, 0.1), (0.9, 0.9, 0.9, 0.9)]):
        instance = _insert_instance(video_id, 7.5, _kp(**FIGURE), BBOX, person_idx=idx)
        regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                      regions.COVER_SPACE, regions.COVER_MODEL, _cover(ratios))
    _finished(app_db)

    scores, _, _ = search.exposure_scores(query, include_frames=True)

    frames = [cand for cand in scores if cand[0] == "video"]
    assert frames == [("video", video_id, 7.5)]
    assert scores[frames[0]] == pytest.approx(1.0, abs=1e-6)


# ---------- Whether an axis sees video is data-driven ----------

def test_an_axis_with_no_frame_vectors_yet_is_not_claimed_to_see_video(app_db,
                                                                       monkeypatch):
    """Before backfill runs, scene is still a photo-only axis. Claiming video
    support would leave every video absent and penalized during fusion."""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    search.invalidate_embedding_cache()

    assert search.frame_capable_axes() == search.FRAME_CAPABLE_ALWAYS


def test_an_axis_starts_seeing_video_the_moment_its_vectors_exist(app_db, tmp_path,
                                                                  monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 1.0, unit_vec(SCENE_DIM, 0))
    instance = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover((0.5, 0.5, 0.5, 0.5)))
    search.invalidate_embedding_cache()

    assert set(search.frame_capable_axes()) == set(
        search.FRAME_CAPABLE_ALWAYS) | {"scene", "exposure"}


def test_with_dinov2_off_the_scene_axis_stops_seeing_video_too(app_db, tmp_path,
                                                               monkeypatch):
    """Scene vectors come from DINO: disabling it turns off the axis for both photos and frames."""
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 1.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()
    monkeypatch.setattr(visual_model, "active_key", lambda: None)

    assert "scene" not in search.frame_capable_axes()


# ---------- Overall axis: one ranking must use one ruler ----------

def _overall_frames(app_db, video_id, times, dino_for=()):
    for ts in times:
        make_video_frame(app_db, video_id, ts, unit_vec(512, 0))
        if ts in dino_for:
            db_mod.execute(
                "INSERT INTO video_frames(video_id, ts, model, vector, thumb) "
                "VALUES (?,?,?,?,1)",
                (video_id, ts, VKEY, unit_vec(SCENE_DIM, 0).tobytes()))
    search.invalidate_video_cache()


def test_the_overall_axis_uses_dino_once_every_frame_has_one(app_db, tmp_path,
                                                             monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    image_id = make_image(app_db, "q.jpg", unit_vec(512, 0))
    db_mod.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, unit_vec(SCENE_DIM, 0).tobytes()))
    video_id = _make_video(app_db, tmp_path)
    _overall_frames(app_db, video_id, [1.0, 2.0], dino_for=(1.0, 2.0))
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_overall(image_id, include_frames=True)

    assert meta["space"] == "visual" and meta["model"] == VKEY
    assert "notes" not in meta
    assert scores[("video", video_id, 1.0)] == pytest.approx(1.0)


def test_a_half_backfilled_library_falls_back_to_one_shared_space(app_db, tmp_path,
                                                                  monkeypatch):
    """A frame missing a DINO vector drops out of the axis entirely, which reads
    as "not similar". Fall back to CLIP shared by both sides and record a note."""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    image_id = make_image(app_db, "q.jpg", unit_vec(512, 0))
    video_id = _make_video(app_db, tmp_path)
    _overall_frames(app_db, video_id, [1.0, 2.0], dino_for=(1.0,))
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_overall(image_id, include_frames=True)

    assert meta["space"] == "semantic"
    assert any("還有 1 張" in note for note in meta["notes"])
    assert set(scores) == {("video", video_id, 1.0), ("video", video_id, 2.0)}


# ---------- Clothing axis (indexing path) ----------
#
# This is the one axis that truly cares about resolution: upper-body crops can
# be a small region of the frame, so downscaling to 512 before cropping compares
# blurry upscaled fabric against sharp photo crops. Sampling now decodes native
# frames, so these tests pin that crops come from the native frame itself.

def _clothing_crops(monkeypatch):
    """Record the actual crops handed to the encoders."""
    seen = []

    def embed(images, key=None):
        seen.extend(images)
        return np.tile(unit_vec(DIM, 1), (len(images), 1))
    monkeypatch.setattr(visual_model, "embed_images", embed)
    monkeypatch.setattr(app_models, "embed_images",
                        lambda model, images: np.tile(unit_vec(DIM, 2),
                                                      (len(images), 1)))
    return seen


def test_the_garment_crops_come_from_the_native_frame(app_db, tmp_path, monkeypatch):
    """Same person and framing at different frame sizes: the crop must scale proportionally.

    Downscaling before cropping would produce identical crop sizes.
    """
    crops = _clothing_crops(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    sizes = []
    for i, side in enumerate((400, 1600)):
        _insert_instance(video_id, float(i), _kp(**FIGURE), BBOX)
        crops.clear()
        regions.index_video_frame_axes(
            video_id, float(i), _figure_image().resize((side, side)), VKEY,
            axes=(regions.AXIS_CLOTHING,))
        sizes.append(max(c.width for c in crops))

    assert sizes[1] > sizes[0] * 3      # 4x frame size yields ~4x crop size


def test_each_person_gets_six_vectors(app_db, tmp_path, monkeypatch):
    """Upper/lower x dino/clip/color, sharing the same space set as photos."""
    _clothing_crops(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)

    regions.index_video_frame_axes(video_id, 1.0, _figure_image(), VKEY,
                                   axes=(regions.AXIS_CLOTHING,))

    spaces = {r["space"] for r in app_db.query(
        "SELECT space FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, instance))}
    assert spaces == {regions.cloth_space(p, f)
                      for p in regions.CLOTH_PARTS for f in regions.CLOTH_FAMILIES}


def test_both_encoders_failing_is_not_an_answer(app_db, tmp_path, monkeypatch):
    """Mark "no garments to compare", never "encoders failed to load" -- the latter
    must be retried. Do not store color-only vectors either, or ranking degrades
    to hue matching alone."""
    def boom(*a, **k):
        raise RuntimeError("no model")
    monkeypatch.setattr(visual_model, "embed_images", boom)
    monkeypatch.setattr(app_models, "embed_images", boom)
    video_id = _make_video(app_db, tmp_path)
    _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)

    regions.index_video_frame_axes(video_id, 1.0, _figure_image(), VKEY,
                                   axes=(regions.AXIS_CLOTHING,))

    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE axis=?",
        (regions.AXIS_CLOTHING,))[0]["c"] == 0
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 0


def _video_context(job_id, payload, progress_cb):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, payload=payload,
                           report_progress=progress_cb, checkpoint=lambda: None)
