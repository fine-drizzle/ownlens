"""Video frames participating in the visual neighborhood, plus the photo/video/all media filter.

Pins three invariants:

1. **The candidate unit is the frame, not the video.** Collapsing to one card per video happens last; collapsing before fusion would let a video pair frame 10's pose with frame 900's scene, a moment that never existed.
2. **Axes blind to videos must not penalize videos.** Interaction currently covers photos only; clothing phase B is done, and scene and exposure have also covered sampled frames since 2026-09-09, but a backfill can be halfway through, so capability is queried from data (`search.frame_capable_axes()`). Blind means "not indexed yet", not "dissimilar": it must neither sink videos below photos nor lock videos out for lack of evidence.
3. **The three `media` values match regular browsing** — same vocabulary, same `videos_enabled` switch.
"""
import json

import numpy as np
import pytest

from app import pose, regions, search, visual_model
from tests.conftest import (bone_directions, insert_pose_instance, make_image,
                            make_video, make_video_frame, unit_vec)

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


@pytest.fixture
def videos_on(app_db):
    """Videos enabled — reads the same setting as search() and search_by_image()."""
    app_db.set_setting("videos_enabled", "1")
    return app_db


@pytest.fixture
def dino_off(monkeypatch):
    """DINOv2 disabled: overall axis uses primary CLIP, which both photos and video frames already have."""
    monkeypatch.setattr(visual_model, "active_key", lambda: None)


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def _photo(db, path, clip_axis, scene_axis=None):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    if scene_axis is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                      unit_vec(VDIM, scene_axis))
    return image_id


def _video_pose(db, video_id, ts, desc, quality=0.8, person_idx=0):
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    return db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), quality, pose.ORIENTATION_UNKNOWN, 0.0,
         pose.FACING_UNKNOWN, 0.0))


def _face(db, image_id, vector, idx=0):
    return db.execute(
        """INSERT INTO faces
           (image_id, face_idx, bbox, landmarks, embedding, det_score, person_id)
           VALUES (?,?,?,?,?,?,NULL)""",
        (image_id, idx, json.dumps([0.1, 0.1, 0.5, 0.5]), None,
         np.asarray(vector, dtype=np.float32).tobytes(), 0.99))


def _video_face(db, video_id, ts, vector, idx=0):
    return db.execute(
        """INSERT INTO video_faces
           (video_id, ts, face_idx, bbox, landmarks, embedding, det_score, person_id)
           VALUES (?,?,?,?,?,?,?,NULL)""",
        (video_id, ts, idx, json.dumps([0.1, 0.1, 0.5, 0.5]), None,
         np.asarray(vector, dtype=np.float32).tobytes(), 0.99))


def _fresh():
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()


def test_a_video_frame_can_win_the_overall_axis(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    _photo(db, "far.jpg", 7)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 12.0, unit_vec(DIM, 0))     # same direction as query
    _fresh()

    out = search.neighborhood(q, {"overall": 1.0})

    top = out["items"][0]
    assert top["type"] == "video" and top["video_id"] == video_id
    assert top["rep_ts"] == 12.0
    assert top["explain"]["frame_ts"] == 12.0
    assert top["explain"]["overall_rank"] == 1


def test_one_card_per_video_and_the_best_frame_represents_it(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 5.0, unit_vec(DIM, 3))
    make_video_frame(db, video_id, 41.0, unit_vec(DIM, 0))     # closer matching frame
    _fresh()

    out = search.neighborhood(q, {"overall": 1.0})

    videos = [it for it in out["items"] if it["type"] == "video"]
    assert len(videos) == 1                       # two frames, but only one card
    assert videos[0]["rep_ts"] == 41.0
    assert videos[0]["explain"]["frames"] == 2
    assert videos[0]["segments"]                  # matched segments reuse text search logic


def test_media_picks_which_kinds_can_appear(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    _photo(db, "other.jpg", 1)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 3.0, unit_vec(DIM, 2))
    _fresh()

    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0}, media="photo")["items"]} == {"image"}
    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0}, media="video")["items"]} == {"video"}
    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0}, media="all")["items"]} == {"image", "video"}
    # Omitting media defaults to "all", matching regular browsing.
    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0})["items"]} == {"image", "video"}


def test_an_unknown_media_value_is_refused(videos_on, dino_off):
    q = _photo(videos_on, "q.jpg", 0)
    _fresh()
    with pytest.raises(ValueError):
        search.neighborhood(q, {"overall": 1.0}, media="gif")


def test_videos_stay_out_while_the_video_feature_is_off(app_db, dino_off):
    """When videos_enabled is off, `media=all` must not sneak videos in — matching
    search() so the same switch does not mean different things on two screens."""
    db = app_db
    q = _photo(db, "q.jpg", 0)
    other = _photo(db, "other.jpg", 1)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 1.0, unit_vec(DIM, 0))   # more similar than other
    _fresh()

    out = search.neighborhood(q, {"overall": 1.0}, media="all")

    assert [(it["type"], it["id"]) for it in out["items"]] == [("image", other)]


def test_including_videos_falls_back_to_the_shared_clip_space(videos_on, dino_on):
    """Video frames only have CLIP vectors. Rather than mixing DINO and CLIP cosines
    into one ranking, the whole axis falls back to the shared space — and says so."""
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
               (q, VKEY, unit_vec(VDIM, 0).tobytes()))
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 4.0, unit_vec(DIM, 0))
    _fresh()

    photo_only = search.neighborhood(q, {"overall": 1.0}, media="photo")
    with_videos = search.neighborhood(q, {"overall": 1.0}, media="all")

    assert photo_only["axes"]["overall"]["space"] == "visual"
    assert with_videos["axes"]["overall"]["space"] == "semantic"
    assert any("CLIP" in note for note in with_videos["notes"])


def test_an_axis_that_cannot_see_frames_does_not_push_videos_down(videos_on, dino_on):
    """The decisive case. rival ranks on both axes (scene #1, overall #2), while the
    video only ranks on overall — because scene has not seen video frames yet. Applying
    the photo denominator to the video would keep videos from ever winning."""
    db = videos_on
    q = _photo(db, "q.jpg", 0, scene_axis=0)
    rival = _photo(db, "rival.jpg", 1, scene_axis=0)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 9.0, unit_vec(DIM, 0))       # overall #1
    _fresh()
    search.invalidate_region_cache()

    out = search.neighborhood(q, {"overall": 0.5, "scene": 0.5})

    top = out["items"][0]
    assert top["type"] == "video" and top["video_id"] == video_id
    assert [it["id"] for it in out["items"] if it["type"] == "image"] == [rival]
    # And accurately report which axes were used to rank videos.
    assert any("場景" in note for note in out["notes"])
    assert top["explain"]["axes_without_frames"] == ["scene"]


def test_the_scene_axis_ranks_a_video_once_its_frames_have_vectors(videos_on,
                                                                   dino_on):
    """Once backfilled, scene is no longer blind to videos.

    Converse of the previous test, and both must hold: whether an axis sees videos is
    a property of the data, not a hardcoded list. Hardcoding it would keep videos out
    of scene rankings after backfill while still reporting that scene has no video data.
    """
    db = videos_on
    q = _photo(db, "q.jpg", 0, scene_axis=0)
    _photo(db, "elsewhere.jpg", 1, scene_axis=5)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 9.0, unit_vec(DIM, 3))       # dissimilar overall
    regions.store_frame(video_id, 9.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    _fresh()
    search.invalidate_region_cache()

    out = search.neighborhood(q, {"scene": 1.0}, media="all")

    top = out["items"][0]
    assert top["type"] == "video" and top["video_id"] == video_id
    assert top["explain"]["axes_without_frames"] == []


def test_a_lock_on_a_photo_only_axis_only_applies_to_photos(videos_on, dino_on):
    """Locking something unseen would eliminate videos for lack of evidence. This is
    the same rule as skipping constraints on axes with no data, just missing the video half."""
    db = videos_on
    q = _photo(db, "q.jpg", 0, scene_axis=0)
    _photo(db, "elsewhere.jpg", 1, scene_axis=5)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 6.0, unit_vec(DIM, 0))
    _fresh()
    search.invalidate_region_cache()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "lock"})

    assert any(it["type"] == "video" and it["video_id"] == video_id
               for it in out["items"])
    assert any("只套用在照片上" in warning for warning in out["warnings"])


def test_the_pose_axis_ranks_video_frames(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    insert_pose_instance(db, q, desc=bone_directions([1, 0]))
    video_id = make_video(db, "movie.mp4")
    _video_pose(db, video_id, 8.0, bone_directions([1, 0]))     # same pose
    _video_pose(db, video_id, 30.0, bone_directions([0, 1]))    # orthogonal
    pose.invalidate_cache()
    _fresh()

    out = search.neighborhood(q, {"pose": 1.0})

    assert [(it["type"], it["video_id"]) for it in out["items"]] == [("video", video_id)]
    assert out["items"][0]["rep_ts"] == 8.0          # matching frame as representative


def test_the_person_axis_ranks_video_faces(videos_on):
    db = videos_on
    db.set_setting("face_enabled", "true")
    q = _photo(db, "q.jpg", 0)
    _face(db, q, [1.0, 0.0, 0.0, 0.0])
    video_id = make_video(db, "movie.mp4")
    _video_face(db, video_id, 3.0, [0.99, 0.01, 0.0, 0.0])
    _fresh()

    out = search.neighborhood(q, {"person": 1.0})

    assert [(it["type"], it["video_id"]) for it in out["items"]] == [("video", video_id)]
    assert out["items"][0]["rep_ts"] == 3.0


def test_the_endpoint_takes_media(api_client, app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    app_db.set_setting("videos_enabled", "1")
    q = _photo(app_db, "q.jpg", 0)
    _photo(app_db, "other.jpg", 1)
    video_id = make_video(app_db, "movie.mp4")
    make_video_frame(app_db, video_id, 2.0, unit_vec(DIM, 2))
    _fresh()

    body = api_client.get(f"/api/neighborhood/{q}?w_overall=1&media=video").json()
    assert [it["video_id"] for it in body["items"]] == [video_id]
    assert body["source"]["media"] == "video"

    assert api_client.get(f"/api/neighborhood/{q}?w_overall=1&media=gif").status_code == 400
