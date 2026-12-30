"""When a sampled frame is the centre, both scene and exposure must actually answer.

Frame vectors for these two axes exist in the index, but the query path once
routed them to `_axis_frame_unindexed` — producing two contradictory statements
in the same response: `frame_capable_axes()` claimed the axis supports video,
while the axis itself claimed video frames had no scene vectors. From the user's
perspective, Settings showed scene at 100%, yet clicking a frame as the centre
reported it as unindexed.

This file pins three invariants:

1. If vectors exist, rank them (and exclude the centre frame itself).
2. If no vector exists, distinguish "not yet backfilled" from "backfilled but
   unmeasurable for this frame" — only the former points to the backfill button.
3. No axis may be both frame-capable and reported as unindexed.
"""
import json

import numpy as np
import pytest

from app import pose, regions, search, visual_model
from tests.conftest import PRIMARY_MODEL, make_image, make_video, make_video_frame, unit_vec

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


@pytest.fixture
def videos_on(app_db):
    app_db.set_setting("videos_enabled", "1")
    return app_db


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def _frame(db, video_id, ts, axis=0):
    make_video_frame(db, video_id, ts, unit_vec(DIM, axis))


def _photo_scene(db, path, clip_axis, scene_axis):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                  unit_vec(VDIM, scene_axis))
    return image_id


def _video_instance(db, video_id, ts, person_idx=0):
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32).tobytes()
    desc = np.zeros(pose.N_BONES * 2, dtype=np.float32).tobytes()
    return db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, bbox, kp2d, "
        "desc2d, desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, json.dumps([0.1, 0.1, 0.9, 0.9]), kp, desc, desc,
         np.ones(pose.N_BONES, dtype=np.float32).tobytes(), 0.9))


def _cover(ratios):
    """Covered-fraction + present flags, matching the regions.coverage_vector layout."""
    return np.array([*ratios, *([1.0] * len(ratios))], dtype=np.float32)


def _keys(out):
    """Result card identity: id for photos, video_id for videos (one card per video)."""
    return [(it["type"], it.get("id", it.get("video_id"))) for it in out["items"]]


def _said(out, axis):
    return [w for w in out["warnings"] if w.startswith(f"{axis}:")]


# ---------- scene ----------

def test_scene_ranks_from_a_frame_centre(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _frame(videos_on, vid, 9.0)
    regions.store_frame(vid, 1.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    regions.store_frame(vid, 9.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    near = _photo_scene(videos_on, "C:/p/near.jpg", 1, 0)
    far = _photo_scene(videos_on, "C:/p/far.jpg", 2, 5)

    out = search.neighborhood_from_frame(vid, 1.0, {"scene": 1.0})

    assert out["axes"]["scene"]["available"] is True
    # Small-library coverage warnings are allowed; "not indexed yet" warnings are not.
    assert not [w for w in _said(out, "scene") if "還沒" in w or "補跑" in w]
    kinds = _keys(out)
    assert ("image", near) in kinds and ("image", far) in kinds
    # Another frame of the same video is a candidate (collapsed to one card); the centre is excluded.
    assert ("video", vid) in kinds
    assert out["axes"]["scene"]["frame_candidates"] == 2


def test_a_frame_the_backfill_has_not_reached_offers_the_button(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _photo_scene(videos_on, "C:/p/a.jpg", 1, 0)

    out = search.neighborhood_from_frame(vid, 1.0, {"scene": 1.0, "overall": 1.0})

    warning = _said(out, "scene")
    assert warning and "補跑" in warning[0]


def test_a_frame_the_backfill_looked_at_says_the_other_thing(videos_on, dino_on):
    """A frame filled by a person has no scene. That is a final answer, not
    'unbuilt' — phrasing it as unbuilt sends the user clicking a no-op button."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    regions.mark_video_frame(vid, 1.0, regions.AXIS_SCENE)
    _photo_scene(videos_on, "C:/p/a.jpg", 1, 0)

    out = search.neighborhood_from_frame(vid, 1.0, {"scene": 1.0, "overall": 1.0})

    warning = _said(out, "scene")[0]
    assert "補跑" not in warning
    assert "量不出來" in warning


# ---------- exposure ----------

def test_exposure_ranks_from_a_frame_centre(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (vid, 9.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)
    centre = _video_instance(videos_on, vid, 1.0)
    same = _video_instance(videos_on, other, 2.0)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, centre, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover([0.9, 0.9, 0.9, 0.9]))
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, same, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover([0.9, 0.9, 0.9, 0.9]))

    out = search.neighborhood_from_frame(vid, 1.0, {"exposure": 1.0})

    assert out["axes"]["exposure"]["available"] is True
    ids = _keys(out)
    assert ("video", other) in ids
    # The centre frame is excluded — it was the only vectored frame of vid, so vid drops out.
    assert ("video", vid) not in ids


def test_exposure_without_vectors_still_distinguishes_the_two_reasons(videos_on,
                                                                     dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _video_instance(videos_on, vid, 1.0)

    before = search.neighborhood_from_frame(vid, 1.0,
                                            {"exposure": 1.0, "overall": 1.0})
    regions.mark_video_frame(vid, 1.0, regions.AXIS_EXPOSURE)
    after = search.neighborhood_from_frame(vid, 1.0,
                                           {"exposure": 1.0, "overall": 1.0})

    said_before = _said(before, "exposure")[0]
    said_after = _said(after, "exposure")[0]
    assert "補跑" in said_before
    assert "補跑" not in said_after and "身體區域" in said_after


# ---------- no contradictory messages ----------

def test_no_axis_is_both_frame_capable_and_answered_as_unindexed(videos_on, dino_on):
    """Pins the exact bug shape: claiming frame support while answering unindexed."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    regions.store_frame(vid, 1.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    inst = _video_instance(videos_on, vid, 1.0)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, inst, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover([0.5, 0.5, 0.5, 0.5]))
    search.invalidate_region_cache()

    capable = search.frame_capable_axes()
    assert "scene" in capable and "exposure" in capable

    for axis in capable:
        _, _, meta = search._frame_center_axis(vid, 1.0, axis, None, True, True)
        assert meta.get("reason") != search.REASON_FRAMES, axis


def test_the_axis_that_really_has_no_frame_vectors_still_says_so(videos_on, dino_on):
    """The interaction axis needs the union box of two close people, which frames
    do not have yet. It must say so honestly and stay out of frame_capable_axes().

    Clothing is no longer here because its frame vectors are now indexed, so
    availability is a per-frame question answered by `clothing_scores`."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)

    capable = search.frame_capable_axes()
    assert "interaction" not in capable
    _, warning, meta = search._frame_center_axis(vid, 1.0, "interaction", None,
                                                 True, True)
    assert meta.get("reason") == search.REASON_FRAMES
    assert "還沒" in warning


def test_clothing_from_a_frame_centre_answers_per_frame(videos_on, dino_on):
    """A frame with no people reports 'no person detected', not 'this axis cannot
    see videos' — the latter is false once clothing frame indexing exists."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)

    _, warning, meta = search._frame_center_axis(vid, 1.0, "clothing", None,
                                                 True, True)

    assert meta.get("reason") != search.REASON_FRAMES
    assert "沒有偵測到人" in warning


# ---------- overall axis: both centre types must use the same ruler ----------
#
# The all-or-nothing rule does not distinguish photo vs frame centres: use visual
# (DINO) only if every frame participating in the query has DINO, otherwise fall
# the entire axis (including photo candidates) back to CLIP. Frame centres once
# forced CLIP with a note claiming frames had no DINO vectors, which is false
# after backfill.
#
# On the map, clicking a neighbour turns it into the new centre; switching rulers
# between a photo and an adjacent frame would reshuffle the whole result set.

def _dino_frame(db, video_id, ts, axis=0):
    """Second row for the same timestamp. Overall DINO vectors live in
    video_frames (keyed by model), not in the region tables."""
    make_video_frame(db, video_id, ts, unit_vec(VDIM, axis), model=VKEY)


def test_the_overall_axis_uses_dino_from_a_frame_centre_when_every_frame_has_it(
        videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)
        _dino_frame(videos_on, video_id, ts)
    make_image(videos_on, "C:/p/a.jpg", unit_vec(VDIM, 1), model=VKEY)

    out = search.neighborhood_from_frame(vid, 1.0, {"overall": 1.0})
    axis = out["axes"]["overall"]

    assert (axis["space"], axis["model"]) == ("visual", VKEY)
    assert not any("DINO" in n for n in axis.get("notes", []))
    assert ("video", other) in _keys(out)


def test_one_frame_without_dino_sends_the_whole_overall_axis_back_to_clip(
        videos_on, dino_on):
    """All-or-nothing: without fallback, unindexed frames would silently vanish
    from the axis instead of reflecting indexing progress."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)
    _dino_frame(videos_on, vid, 1.0)        # centre indexed; the other video is not yet backfilled

    axis = search.neighborhood_from_frame(
        vid, 1.0, {"overall": 1.0})["axes"]["overall"]

    assert (axis["space"], axis["model"]) == ("semantic", PRIMARY_MODEL)
    assert any("還有 1 張抽樣幀" in n for n in axis["notes"])


def test_a_centre_frame_without_dino_says_which_button_to_press(videos_on, dino_on):
    """If the centre frame lacks a DINO vector, falling back to CLIP is right —
    but the note should point to the backfill action rather than claiming video
    frames cannot have DINO vectors."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    make_image(videos_on, "C:/p/a.jpg", unit_vec(DIM, 0))

    axis = search.neighborhood_from_frame(
        vid, 1.0, {"overall": 1.0}, media="photo")["axes"]["overall"]

    assert (axis["space"], axis["model"]) == ("semantic", PRIMARY_MODEL)
    assert any("這一幀還沒有 DINO 向量" in n for n in axis["notes"])


def test_both_centres_pick_the_same_ruler(videos_on, dino_on):
    """Given the same library state, photo and frame centres must select the
    same embedding space."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _dino_frame(videos_on, vid, 1.0)
    image_id = make_image(videos_on, "C:/p/a.jpg", unit_vec(VDIM, 1), model=VKEY)

    photo = search.neighborhood(image_id, {"overall": 1.0})["axes"]["overall"]
    frame = search.neighborhood_from_frame(vid, 1.0,
                                           {"overall": 1.0})["axes"]["overall"]

    assert (photo["space"], photo["model"]) == (frame["space"], frame["model"])


# ---------- HTTP endpoint ----------

def test_the_route_puts_a_frame_at_the_centre(api_client, videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)

    r = api_client.get(f"/api/neighborhood/video/{vid}",
                       params={"ts": 1.0, "w_overall": 1.0})

    assert r.status_code == 200
    body = r.json()
    assert (body["source"]["kind"], body["source"]["video_id"],
            body["source"]["ts"]) == ("video", vid, 1.0)
    assert ("video", other) in _keys(body)


def test_a_second_with_no_sampled_frame_is_a_404_not_an_empty_result(
        api_client, videos_on, dino_on):
    """'No sampled frame at this timestamp' (stale rep_ts or resampled video) is
    distinct from 'no neighbours', so it must return 404 rather than 200."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)

    missing_ts = api_client.get(f"/api/neighborhood/video/{vid}",
                                params={"ts": 7.5, "w_overall": 1.0})
    missing_video = api_client.get("/api/neighborhood/video/9999",
                                   params={"ts": 1.0, "w_overall": 1.0})

    assert missing_ts.status_code == 404 and missing_video.status_code == 404
    assert "取樣幀" in missing_ts.json()["detail"]


def test_the_route_takes_the_same_weights_and_modes_as_the_photo_one(
        api_client, videos_on, dino_on):
    """Same query parameters, same contract across photo and frame centres. For
    constraints with no direction axis, both routes must return the same status
    code and message rather than 200 vs 400."""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    image_id = make_image(videos_on, "C:/p/a.jpg", unit_vec(DIM, 0))
    params = {"w_pose": 1.0, "mode_pose": "lock"}

    photo = api_client.get(f"/api/neighborhood/{image_id}", params=params)
    frame = api_client.get(f"/api/neighborhood/video/{vid}",
                           params={**params, "ts": 1.0})

    assert photo.status_code == frame.status_code == 200
    assert photo.json()["message"] == frame.json()["message"]
    # Neither empty response includes `source` (existing shared behaviour), so compare
    # that the same params yield the same message and axis keys.
    assert photo.json()["axes"].keys() == frame.json()["axes"].keys()
