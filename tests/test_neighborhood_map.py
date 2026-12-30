"""Single-request neighborhood map query (A-16): compute axes once, fuse each arm independently, keep frame-level candidates uncollapsed.

The phase-1 frontend fired five separate requests per center change, each running a full neighborhood lookup. This pins the invariants that must hold after folding them into one request:

1. The halo and four arms match the five phase-1 requests — same center, same axis, same ordering.
2. Each axis's scores are computed only once per request; all five slots observe the same index state (D-8).
3. With `frames=1`, video candidates appear as individual frames (`type: "frame"`), one per second; with `frames=0`, they collapse to one card per video as before so older frontends do not encounter a new card type.
4. `position` follows the r-table from A-14: other axes fade in the near band, are ignored in the middle band, and differ in the far band; overall is always similar; diagonals lock two axes together.
"""
import numpy as np
import pytest

from app import regions, search, visual_model
from tests.conftest import (PRIMARY_MODEL, make_image, make_video, make_video_frame,
                            unit_vec)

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


def _photo(db, path, clip_axis, scene_axis=None):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    if scene_axis is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                      unit_vec(VDIM, scene_axis))
    return image_id


def _keys(block):
    return [(it["type"], it.get("id", it.get("video_id")), it.get("ts"))
            for it in block["items"]]


# ---------- 1. Five slots = five phase-1 requests ----------

def test_the_previews_say_exactly_what_five_single_axis_requests_say(app_db, dino_on):
    centre = _photo(app_db, "C:/p/q.jpg", 0, scene_axis=0)
    _photo(app_db, "C:/p/a.jpg", 1, scene_axis=0)      # same scene, dissimilar overall
    _photo(app_db, "C:/p/b.jpg", 0, scene_axis=1)      # similar overall, different scene
    regions.mark_indexed(regions.AXIS_SCENE, [centre])
    search.invalidate_region_cache()

    out = search.neighborhood_map(centre)

    for block, weights in ((out["halo"], {"overall": 1.0}),
                           (out["arms"]["scene"], {"scene": 1.0})):
        single = search.neighborhood(centre, weights)
        assert _keys(block) == _keys(single)
        assert block["axes"].keys() == single["axes"].keys()
        assert block.get("message") == single.get("message")
    assert set(out["arms"]) == set(search.MAP_PLANE_AXES)
    assert out["center"] == {"image_id": centre}
    assert "position" not in out                        # omitted when theta is not given


# ---------- 2. Each axis computed once ----------

def test_each_axis_is_scored_once_however_many_blocks_read_it(app_db, dino_on,
                                                              monkeypatch):
    centre = _photo(app_db, "C:/p/q.jpg", 0, scene_axis=0)
    _photo(app_db, "C:/p/a.jpg", 1, scene_axis=0)
    calls = []
    real = search._score_one_axis

    def counted(center, axis, *a, **k):
        calls.append(axis)
        return real(center, axis, *a, **k)
    monkeypatch.setattr(search, "_score_one_axis", counted)

    search.neighborhood_map(centre, theta="scene", r=0.9, z=0.5)

    # Halo + four arms + interaction chip + position all read the same score batch:
    # each axis runs exactly once, including scene/pose/person/clothing needed by position.
    assert sorted(calls) == sorted(["overall", *search.MAP_PLANE_AXES, "interaction"])


# ---------- 3. Frame-level candidates ----------

def test_frames_stay_frames_when_asked_and_collapse_when_not(videos_on, dino_on):
    centre = _photo(videos_on, "C:/p/q.jpg", 0)
    vid = make_video(videos_on, "C:/v/a.mp4")
    for ts in (1.0, 9.0, 30.0):
        make_video_frame(videos_on, vid, ts, unit_vec(DIM, 0))

    collapsed = search.neighborhood_map(centre)["halo"]
    expanded = search.neighborhood_map(centre, frames=True)["halo"]

    assert [it["type"] for it in collapsed["items"]] == ["video"]
    assert "rep_ts" in collapsed["items"][0]
    assert [(it["type"], it["ts"]) for it in expanded["items"]] == [
        ("frame", 1.0), ("frame", 9.0), ("frame", 30.0)]
    assert all("rep_ts" not in it and "segments" not in it for it in expanded["items"])
    assert expanded["items"][0]["name"] == "a.mp4"


def test_a_frame_card_explains_itself_like_any_other_card(videos_on, dino_on):
    centre = _photo(videos_on, "C:/p/q.jpg", 0)
    vid = make_video(videos_on, "C:/v/a.mp4")
    make_video_frame(videos_on, vid, 4.0, unit_vec(DIM, 0))

    card = search.neighborhood_map(centre, frames=True)["halo"]["items"][0]

    assert card["explain"]["overall_rank"] == 1
    assert "overall_score" in card["explain"]
    assert card["explain"]["axes_without_frames"] == []


# ---------- 4. (θ, r, z) → weights and modes ----------

def test_r_zero_is_pure_overall():
    assert search.map_position_query("scene", 0.0, 0.5) == ({"overall": 1.0}, {})


def test_near_locks_the_direction_and_fades_the_others():
    weights, modes = search.map_position_query("scene", 0.1, 0.5)
    assert modes == {"scene": "lock"}
    assert weights["scene"] == 0.5 and weights["overall"] == 1.0
    fade = weights["pose"]
    assert 0 < fade < 1 and weights["clothing"] == weights["person"] == fade
    nearer, _ = search.map_position_query("scene", 0.05, 0.5)
    assert nearer["pose"] > fade                     # closer in retains more of the other axes


def test_mid_range_ignores_the_other_axes():
    weights, modes = search.map_position_query("scene", 0.5, 0.7)
    assert weights == {"overall": 1.0, "scene": 0.7}
    assert modes == {"scene": "lock"}


def test_far_asks_the_other_axes_to_differ_and_zoom_sets_the_width():
    weights, modes = search.map_position_query("scene", 1.0, 0.8)
    assert modes == {"scene": "lock", "clothing": "differ", "pose": "differ",
                     "person": "differ"}
    assert weights["pose"] == pytest.approx(0.8)     # r=1 → full width = z
    half, _ = search.map_position_query("scene", 5.0 / 6.0, 0.8)
    assert half["pose"] == pytest.approx(0.4)        # halfway through the far band → half of z
    assert weights["overall"] == 1.0 and "overall" not in modes


def test_a_diagonal_locks_two_axes_rather_than_splitting_a_weight():
    weights, modes = search.map_position_query("clothing+scene", 0.5, 0.6)
    assert modes == {"clothing": "lock", "scene": "lock"}
    assert weights == {"overall": 1.0, "clothing": 0.6, "scene": 0.6}


def test_only_the_compass_axes_can_be_a_direction():
    for theta in ("exposure", "overall", "interaction", "scene+nope"):
        with pytest.raises(ValueError):
            search.map_position_query(theta, 0.5, 0.5)


def test_the_position_is_the_same_query_the_photo_route_would_run(app_db, dino_on):
    """position is not a sixth ranking rule, just a set of weights and modes —
    passing the same set to `neighborhood()` must produce the exact same list."""
    centre = _photo(app_db, "C:/p/q.jpg", 0, scene_axis=0)
    for i in range(1, 6):
        _photo(app_db, f"C:/p/{i}.jpg", i % 3, scene_axis=i % 2)
    regions.mark_indexed(regions.AXIS_SCENE, [centre])
    search.invalidate_region_cache()

    out = search.neighborhood_map(centre, theta="scene", r=0.5, z=0.5)
    position = out["position"]
    same = search.neighborhood(centre, position["weights"], modes=position["modes"])

    assert _keys(position) == _keys(same)
    assert (position["theta"], position["r"], position["z"]) == ("scene", 0.5, 0.5)


# ---------- Frame center ----------

def test_a_frame_can_be_the_centre_of_the_map(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    make_video_frame(videos_on, vid, 1.0, unit_vec(DIM, 0))
    make_video_frame(videos_on, other, 2.0, unit_vec(DIM, 0))

    out = search.neighborhood_map_from_frame(vid, 1.0, frames=True)

    assert out["center"] == {"kind": "video", "video_id": vid, "ts": 1.0}
    assert _keys(out["halo"]) == [("frame", other, 2.0)]
    with pytest.raises(LookupError):
        search.neighborhood_map_from_frame(vid, 7.5)


# ---------- HTTP ----------

def test_the_routes_answer_and_refuse_the_right_things(api_client, videos_on, dino_on):
    centre = _photo(videos_on, "C:/p/q.jpg", 0)
    vid = make_video(videos_on, "C:/v/a.mp4")
    make_video_frame(videos_on, vid, 1.0, unit_vec(DIM, 0))

    photo = api_client.get(f"/api/neighborhood/map/{centre}", params={"frames": 1})
    frame = api_client.get(f"/api/neighborhood/map/video/{vid}", params={"ts": 1.0})
    missing = api_client.get(f"/api/neighborhood/map/video/{vid}", params={"ts": 7.5})
    bad = api_client.get(f"/api/neighborhood/map/{centre}",
                         params={"theta": "exposure", "r": 0.5})

    assert photo.status_code == 200
    body = photo.json()
    assert set(body) >= {"center", "halo", "arms", "interaction", "frames"}
    assert body["frames"] is True
    assert body["halo"]["items"][0]["type"] == "frame"
    assert frame.status_code == 200 and frame.json()["center"]["video_id"] == vid
    assert missing.status_code == 404
    assert bad.status_code == 400
