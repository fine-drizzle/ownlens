"""The NudeNet exposure filter on /api/search and the composition search.

Photos answer with their most exposed person, videos with any sampled frame;
media without pose instances never match; unknown values are a 400, not a
silent no-op.  The verdict rows are seeded directly (the detector is not
involved here — tests/test_nudenet_index.py covers boxes → verdict)."""

import pytest

from app import composition, nudenet_index as ni, search
from conftest import make_image, make_video, make_video_frame, unit_vec
from tests.test_search_person_count import _add_people, _add_video_people

CROP = {"bbox": [0.25, 0.2, 0.75, 0.98], "crop_box": [0.2, 0.12, 0.8, 1.0], "size": [800, 1200]}
NUDE = [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]},
        {"label": "FEMALE_GENITALIA_EXPOSED", "score": 0.8, "box": [0.45, 0.7, 0.55, 0.78]}]
BIKINI = [{"label": "FEMALE_BREAST_COVERED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]},
          {"label": "FEMALE_GENITALIA_COVERED", "score": 0.8, "box": [0.45, 0.7, 0.55, 0.78]}]
DRESSED = [{"label": "FACE_FEMALE", "score": 0.9, "box": [0.45, 0.05, 0.55, 0.15]}]


def _instances(db, scope, media_id, ts=None):
    if scope == ni.SCOPE_IMAGE:
        return [int(r["id"]) for r in db.query("SELECT id FROM pose_instances WHERE image_id=? ORDER BY person_idx", (media_id,))]
    return [int(r["id"]) for r in db.query("SELECT id FROM video_pose_instances WHERE video_id=? AND ts=? ORDER BY person_idx",
                                           (media_id, ts))]


def _verdict(db, scope, media_id, boxes, ts=None):
    for ref_id in _instances(db, scope, media_id, ts):
        ni.store_person(scope, ref_id, media_id, ts, CROP, boxes, None, ni.NudeNetSettings())


def _scene(media_id, boxes, ts=None):
    """The whole-picture sweep of one photo (ts None) or sampled frame."""
    ni.store_scene(ni.SCENE_IMAGE if ts is None else ni.SCENE_FRAME, media_id, ts, boxes, None, ni.NudeNetSettings())


@pytest.fixture
def library(app_db):
    nude = make_image(app_db, "nude.jpg", unit_vec(6, 0))
    bikini = make_image(app_db, "bikini.jpg", unit_vec(6, 1))
    dressed = make_image(app_db, "dressed.jpg", unit_vec(6, 2))
    pending = make_image(app_db, "pending.jpg", unit_vec(6, 3))
    nobody = make_image(app_db, "nobody.jpg", unit_vec(6, 4))
    for image_id in (nude, bikini, dressed, pending):
        _add_people(app_db, image_id, 1)
    _verdict(app_db, ni.SCOPE_IMAGE, nude, NUDE)
    _verdict(app_db, ni.SCOPE_IMAGE, bikini, BIKINI)
    _verdict(app_db, ni.SCOPE_IMAGE, dressed, DRESSED)

    app_db.set_setting("videos_enabled", "1")
    video = make_video(app_db, "beach.mp4")
    make_video_frame(app_db, video, 1.0, unit_vec(6, 5))
    make_video_frame(app_db, video, 2.0, unit_vec(6, 5))
    _add_video_people(app_db, video, 1.0, 1)
    _add_video_people(app_db, video, 2.0, 1)
    _verdict(app_db, ni.SCOPE_FRAME, video, DRESSED, ts=1.0)
    _verdict(app_db, ni.SCOPE_FRAME, video, BIKINI, ts=2.0)
    tame = make_video(app_db, "tame.mp4")
    make_video_frame(app_db, tame, 1.0, unit_vec(6, 5))
    _add_video_people(app_db, tame, 1.0, 1)
    _verdict(app_db, ni.SCOPE_FRAME, tame, DRESSED, ts=1.0)
    search.invalidate_video_cache()
    return {"nude": nude, "bikini": bikini, "dressed": dressed, "pending": pending, "nobody": nobody,
            "video": video, "tame": tame}


def _photo_ids(**kwargs):
    return {item["id"] for item in search.search(media="photo", **kwargs)["items"]}


def test_search_filters_photos_by_level_and_by_part(app_db, library):
    L = library
    assert _photo_ids(exposure=ni.parse_filter("high")) == {L["nude"]}
    assert _photo_ids(exposure=ni.parse_filter("medium,high")) == {L["nude"], L["bikini"]}
    assert _photo_ids(exposure=ni.parse_filter("none")) == {L["dressed"]}
    assert _photo_ids(exposure=ni.parse_filter("unknown")) == {L["pending"]}
    # The dict form works too (what a caller without the parser in hand would send).
    assert _photo_ids(exposure={"exposure": "high"}) == {L["nude"]}
    assert _photo_ids(exposure={"breast": ["covered"]}) == {L["bikini"]}
    assert _photo_ids(exposure=ni.parse_filter(genitalia="exposed")) == {L["nude"]}
    assert _photo_ids(exposure=ni.parse_filter("none,low,medium,high,unknown")) == {L["nude"], L["bikini"], L["dressed"], L["pending"]}
    # No filter: everybody, including the photo without people.
    assert L["nobody"] in _photo_ids()
    # It composes with the other filters, and the response is a ranked one (scores present).
    result = search.search(media="photo", exposure=ni.parse_filter("medium,high"), person_count="1")
    assert {item["id"] for item in result["items"]} == {L["nude"], L["bikini"]}
    assert all(item["score"] is not None for item in result["items"])


def test_search_filters_videos_through_any_sampled_frame(app_db, library):
    L = library
    videos = lambda flt: [item["video_id"] for item in search.search(media="video", exposure=flt)["items"]]
    assert videos(ni.parse_filter("medium")) == [L["video"]]          # frame 2.0 is the bikini frame
    assert videos(ni.parse_filter("high")) == []
    assert set(videos(ni.parse_filter("none"))) == {L["video"], L["tame"]}
    assert videos(ni.parse_filter(breast="covered")) == [L["video"]]


def test_api_search_parses_the_comma_lists_and_rejects_unknown_values(api_client, app_db, library):
    L = library
    r = api_client.get("/api/search", params={"media": "photo", "exposure": "medium,high"})
    assert r.status_code == 200 and {item["id"] for item in r.json()["items"]} == {L["nude"], L["bikini"]}
    r = api_client.get("/api/search", params={"media": "photo", "breast": "exposed", "genitalia": "exposed"})
    assert {item["id"] for item in r.json()["items"]} == {L["nude"]}
    r = api_client.get("/api/search", params={"media": "photo", "exposure": "naked"})
    assert r.status_code == 400 and "exposure must be one of" in r.json()["detail"]
    r = api_client.get("/api/search", params={"media": "photo", "buttocks": "bare"})
    assert r.status_code == 400 and "buttocks must be one of" in r.json()["detail"]


def test_composition_search_applies_the_same_filter_to_its_candidate_pool(app_db, library, monkeypatch):
    L = library
    calls = {}

    def fake_search(conditions, person_binding="same", media="all", limit=60, filters=None,
                    library=None, exclude_reference_videos=False):
        calls["filters"] = filters
        return {"status": "ok"}
    # The route hands the block through untouched; the module validates it.
    monkeypatch.setattr(composition, "search_composition", fake_search)
    from fastapi.testclient import TestClient
    import app.main as main
    client = TestClient(main.app)
    client.post("/api/auth/setup", json={"password": "test-pass-only"})
    body = {"conditions": [{"axis": "scene", "reference": {"kind": "image", "image_id": L["nude"]}}],
            "filters": {"exposure": ["medium", "high"], "breast": ["exposed"]}}
    assert client.post("/api/composition/search", json=body).status_code == 200
    assert calls["filters"] == {"exposure": ["medium", "high"], "breast": ["exposed"]}

    # Module level: the pool is cut after scoring, so the filter never changes percentiles.
    flt = composition._exposure_filter({"exposure": ["medium", "high"]})
    assert flt.levels == ["medium", "high"] and composition._exposure_filter(None) is None
    with pytest.raises(composition.CompositionError) as err:
        composition._exposure_filter({"exposure": ["naked"]})
    assert err.value.code == "filters_invalid"
    with pytest.raises(composition.CompositionError):
        composition._exposure_filter({"person_count": "1"})
    allowed_images = ni.image_ids(flt)
    allowed_frames = ni.frame_keys(flt)
    pool = {(search.CAND_IMAGE, L["nude"]), (search.CAND_IMAGE, L["dressed"]),
            (search.CAND_VIDEO, L["video"], 1.0), (search.CAND_VIDEO, L["video"], 2.0)}
    kept = {m for m in pool if (m[0] == search.CAND_IMAGE and m[1] in allowed_images)
            or (m[0] == search.CAND_VIDEO and (m[1], m[2]) in allowed_frames)}
    assert kept == {(search.CAND_IMAGE, L["nude"]), (search.CAND_VIDEO, L["video"], 2.0)}


# ---------- the V2 three-state filter: none / exposed / full (UI-V2 D-13) ----------

TOPLESS = [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]}]
TOPLESS_BIKINI_BOTTOM = TOPLESS + [
    {"label": "FEMALE_GENITALIA_COVERED", "score": 0.8, "box": [0.45, 0.7, 0.55, 0.78]}]
MALE_CHEST = [{"label": "MALE_BREAST_EXPOSED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]}]
BARE_BOTTOM = [{"label": "BUTTOCKS_EXPOSED", "score": 0.9, "box": [0.4, 0.6, 0.6, 0.75]}]
GENITALS_ONLY = [{"label": "FEMALE_GENITALIA_EXPOSED", "score": 0.8, "box": [0.45, 0.7, 0.55, 0.78]}]


def test_nudity_class_is_decided_per_person():
    high = ni.GRADES.index("high")
    both = {"breast": 2, "genitalia": 2, "buttocks": 0, "anus": 0, "belly": 0}
    assert ni.nudity_class(None, both) is None                         # not judged yet
    assert ni.nudity_class(ni.GRADES.index("medium"), both) == 0       # below the top grade
    assert ni.nudity_class(high, both) == 2
    assert ni.nudity_class(high, {**both, "genitalia": 0}) == 1        # upper half only: cropped
    assert ni.nudity_class(high, {**both, "breast": 0}) == 1           # lower half only
    assert ni.nudity_class(high, {**both, "buttocks": 1}) == 1         # anything covered
    # The belly is not consulted: it neither stands in for the chest nor blocks.
    assert ni.nudity_class(high, {**both, "breast": 0, "belly": 2}) == 1
    assert ni.nudity_class(high, {**both, "belly": 1}) == 2


def test_search_nudity_filter_three_states(app_db, library):
    L = library
    topless = make_image(app_db, "topless.jpg", unit_vec(6, 0))
    bottom = make_image(app_db, "bikini-bottom.jpg", unit_vec(6, 1))
    male = make_image(app_db, "male.jpg", unit_vec(6, 2))
    rear = make_image(app_db, "rear.jpg", unit_vec(6, 3))
    split = make_image(app_db, "two-halves.jpg", unit_vec(6, 4))
    for image_id in (topless, bottom, male, rear):
        _add_people(app_db, image_id, 1)
    _verdict(app_db, ni.SCOPE_IMAGE, topless, TOPLESS)
    _verdict(app_db, ni.SCOPE_IMAGE, bottom, TOPLESS_BIKINI_BOTTOM)
    _verdict(app_db, ni.SCOPE_IMAGE, male, MALE_CHEST)
    _verdict(app_db, ni.SCOPE_IMAGE, rear, BARE_BOTTOM)
    # Two people, one topless and one showing only genitalia: exposed, never full.
    _add_people(app_db, split, 2)
    first, second = _instances(app_db, ni.SCOPE_IMAGE, split)
    ni.store_person(ni.SCOPE_IMAGE, first, split, None, CROP, TOPLESS, None, ni.NudeNetSettings())
    ni.store_person(ni.SCOPE_IMAGE, second, split, None, CROP, GENITALS_ONLY, None, ni.NudeNetSettings())

    assert _photo_ids(exposure=ni.parse_filter(nudity="full")) == {L["nude"]}
    assert _photo_ids(exposure=ni.parse_filter(nudity="exposed")) == {topless, bottom, split}
    # Nobody in it counts as none once the pose index has looked (Q-8) and the
    # whole-picture sweep saw nothing exposed; a photo the pose index has not
    # seen yet is still unknown.
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (app_db.now(), L["nobody"]))
    _scene(L["nobody"], DRESSED)
    unseen = make_image(app_db, "not-pose-indexed.jpg", unit_vec(6, 5))
    assert _photo_ids(exposure=ni.parse_filter(nudity="none")) == {
        L["bikini"], L["dressed"], male, rear, L["nobody"]}
    assert _photo_ids(exposure=ni.parse_filter(nudity="exposed,full")) == {L["nude"], topless, bottom, split}
    everything = _photo_ids(exposure=ni.parse_filter(nudity="none,exposed,full"))
    assert L["pending"] not in everything and unseen not in everything
    # The older level filter keeps NUDENET D-4: no people, no match.
    assert L["nobody"] not in _photo_ids(exposure=ni.parse_filter("none"))

    empty = make_video(app_db, "landscape.mp4")
    make_video_frame(app_db, empty, 1.0, unit_vec(6, 5))
    app_db.execute("INSERT INTO video_pose_scans(video_id, ts, scanned_at) VALUES (?,?,?)",
                   (empty, 1.0, app_db.now()))
    _scene(empty, DRESSED, ts=1.0)
    # A video is as exposed as its most exposed frame: one nude frame among
    # clothed ones makes the whole video full, never none.
    mixed = make_video(app_db, "mixed.mp4")
    for ts in (1.0, 2.0, 3.0):
        make_video_frame(app_db, mixed, ts, unit_vec(6, 5))
        _add_video_people(app_db, mixed, ts, 1)
    _verdict(app_db, ni.SCOPE_FRAME, mixed, DRESSED, ts=1.0)
    _verdict(app_db, ni.SCOPE_FRAME, mixed, NUDE, ts=2.0)
    _verdict(app_db, ni.SCOPE_FRAME, mixed, DRESSED, ts=3.0)
    search.invalidate_video_cache()
    videos = lambda flt: [item["video_id"] for item in search.search(media="video", exposure=flt)["items"]]
    assert set(videos(ni.parse_filter(nudity="none"))) == {L["video"], L["tame"], empty}
    assert videos(ni.parse_filter(nudity="full")) == [mixed]
    assert videos(ni.parse_filter(nudity="exposed")) == []
    assert ni.video_nudity()[mixed] == 2
    # Composition works on frames: every frame of the video follows the video's class.
    assert {k for k in ni.frame_keys(ni.parse_filter(nudity="full"))} == {(mixed, 1.0), (mixed, 2.0), (mixed, 3.0)}
    assert not any(k[0] == mixed for k in ni.frame_keys(ni.parse_filter(nudity="none")))
    # The level filter still judges frames one by one (NUDENET D-4 unchanged).
    assert (mixed, 1.0) in ni.frame_keys(ni.parse_filter("none"))


def test_api_and_composition_accept_the_nudity_key(api_client, app_db, library):
    L = library
    r = api_client.get("/api/search", params={"media": "photo", "nudity": "full"})
    assert r.status_code == 200 and {item["id"] for item in r.json()["items"]} == {L["nude"]}
    r = api_client.get("/api/search", params={"media": "photo", "nudity": "naked"})
    assert r.status_code == 400 and "nudity must be one of" in r.json()["detail"]
    flt = composition._exposure_filter({"nudity": ["exposed", "full"]})
    assert flt.nudity == ["exposed", "full"] and flt.public()["nudity"] == ["exposed", "full"]
    with pytest.raises(composition.CompositionError):
        composition._exposure_filter({"nudity": ["naked"]})


# ---------- the whole-picture sweep: people the pose pass missed ----------

MALE_GENITALS = [{"label": "MALE_GENITALIA_EXPOSED", "score": 0.7, "box": [0.45, 0.7, 0.55, 0.78]}]


def test_nobody_photo_is_judged_by_its_whole_picture_sweep(app_db):
    """The reported bug: "none" still showed exposed photos.  The pose detector found
    nobody in them, and "nobody" used to mean none without anyone looking."""
    clean = make_image(app_db, "landscape.jpg", unit_vec(6, 0))
    missed_breasts = make_image(app_db, "illustration.jpg", unit_vec(6, 1))
    missed_male = make_image(app_db, "cropped.jpg", unit_vec(6, 2))
    missed_full = make_image(app_db, "nude-not-posed.jpg", unit_vec(6, 3))
    not_swept = make_image(app_db, "not-swept.jpg", unit_vec(6, 4))
    for image_id in (clean, missed_breasts, missed_male, missed_full, not_swept):
        app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (app_db.now(), image_id))
    _scene(clean, DRESSED)
    _scene(missed_breasts, TOPLESS)
    _scene(missed_male, MALE_GENITALS)                 # bare male genitals are exposed; a bare male chest is not
    _scene(missed_full, NUDE)

    assert _photo_ids(exposure=ni.parse_filter(nudity="none")) == {clean}      # not-swept is unknown, not clean
    assert _photo_ids(exposure=ni.parse_filter(nudity="exposed")) == {missed_breasts, missed_male}
    assert _photo_ids(exposure=ni.parse_filter(nudity="full")) == {missed_full}
    # The older level filter is about people: nobody found, no match, sweep or not.
    assert _photo_ids(exposure=ni.parse_filter("high")) == set()
    # Sorting reads the same verdict; the unswept photo has no rank and goes last.
    images, _ = ni.exposure_ranks()
    assert images[clean] < images[missed_breasts] < images[missed_full] and not_swept not in images


def test_scene_lifts_a_photo_with_people_to_exposed_but_never_to_full(app_db):
    orphan = make_image(app_db, "orphan-box.jpg", unit_vec(6, 0))
    split = make_image(app_db, "two-people.jpg", unit_vec(6, 1))
    _add_people(app_db, orphan, 1)
    _add_people(app_db, split, 1)
    _verdict(app_db, ni.SCOPE_IMAGE, orphan, DRESSED)          # the one person found is dressed
    _verdict(app_db, ni.SCOPE_IMAGE, split, TOPLESS)
    _scene(orphan, MALE_GENITALS)                              # a box that belongs to nobody found
    _scene(split, NUDE)                                        # the scene alone cannot prove one person
    assert _photo_ids(exposure=ni.parse_filter(nudity="none")) == set()
    assert _photo_ids(exposure=ni.parse_filter(nudity="exposed")) == {orphan, split}
    assert _photo_ids(exposure=ni.parse_filter(nudity="full")) == set()


def test_video_frame_nobody_found_is_judged_by_its_sweep(app_db):
    app_db.set_setting("videos_enabled", "1")
    clean, slip = make_video(app_db, "clean.mp4"), make_video(app_db, "slip.mp4")
    for video in (clean, slip):
        for ts in (1.0, 2.0):
            make_video_frame(app_db, video, ts, unit_vec(6, 5))
            app_db.execute("INSERT INTO video_pose_scans(video_id, ts, scanned_at) VALUES (?,?,?)",
                           (video, ts, app_db.now()))
    for ts in (1.0, 2.0):
        _scene(clean, DRESSED, ts=ts)
    _scene(slip, DRESSED, ts=1.0)
    _scene(slip, MALE_GENITALS, ts=2.0)                        # one frame, nobody found, exposed
    unswept = make_video(app_db, "unswept.mp4")
    make_video_frame(app_db, unswept, 1.0, unit_vec(6, 5))
    app_db.execute("INSERT INTO video_pose_scans(video_id, ts, scanned_at) VALUES (?,?,?)",
                   (unswept, 1.0, app_db.now()))
    search.invalidate_video_cache()
    assert ni.video_nudity() == {clean: 0, slip: 1}
    videos = lambda flt: {item["video_id"] for item in search.search(media="video", exposure=flt)["items"]}
    assert videos(ni.parse_filter(nudity="none")) == {clean}
    assert videos(ni.parse_filter(nudity="exposed")) == {slip}
    assert {k for k in ni.frame_keys(ni.parse_filter(nudity="none"))} == {(clean, 1.0), (clean, 2.0)}
