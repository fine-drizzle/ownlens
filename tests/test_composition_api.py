"""HTTP contract for `POST /api/composition/resolve` and `POST /api/composition/search`.

Ranking logic is pinned in tests/test_composition.py; this file pins the routing
layer: resolve -> search version round-trip, all four photo/frame reference x
result combinations, structured 400 detail ({code, message, axis}), media
filtering, and limit clamping.
"""
import json

import numpy as np
import pytest

from app import face, pose, regions, search, visual_model
from tests.conftest import (
    bone_directions, make_image, make_video, make_video_frame,
    seed_composition_person, unit_vec,
)

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


def graded(dim, near, far, t):
    v = np.zeros(dim, dtype=np.float32)
    v[near], v[far] = 1.0 - t, t
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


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


def _dress(scope, instance_id, t):
    regions.store(scope, instance_id, regions.cloth_space("upper", "dino"), VKEY,
                  graded(VDIM, 2, 3, t))
    regions.store(scope, instance_id, regions.cloth_space("upper", "color"),
                  regions.COLOR_MODEL, graded(16, 2, 3, t))


def _person(db, image_id, cloth, person_idx=0) -> int:
    instance_id = seed_composition_person(
        db, image_id, person_idx=person_idx, desc=bone_directions([1, 0]))
    _dress(regions.SCOPE_POSE_INSTANCE, instance_id, cloth)
    return instance_id


def _frame(db, video_id, ts, *, scene=None, cloth=None) -> int | None:
    make_video_frame(db, video_id, ts, unit_vec(DIM, 1))
    if scene is not None:
        regions.store_frame(video_id, ts, regions.SCENE_SPACE, VKEY, graded(VDIM, 0, 1, scene))
    if cloth is None:
        return None
    desc = bone_directions([1, 0])
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    instance_id = db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, ts, 0, kp.tobytes(), desc.tobytes(), desc.tobytes(), conf.tobytes(),
         0.8, pose.ORIENTATION_UNKNOWN, 0.0, pose.FACING_UNKNOWN, 0.0))
    _dress(regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id, cloth)
    return instance_id


def _finished(db):
    ids = [r["id"] for r in db.query("SELECT id FROM images")]
    regions.mark_indexed(regions.AXIS_SCENE, ids)
    regions.mark_indexed(regions.AXIS_CLOTHING, ids)
    search.invalidate_region_cache()
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    pose.invalidate_cache()
    face.invalidate_similarity_cache()


@pytest.fixture
def library(app_db, dino_on, videos_on):
    """Photo refs A (scene) and B (clothing), frame ref V@1 (scene+clothing);
    candidates: photo P and two frames of video W. Covers all four reference x result pairs."""
    db = app_db
    a = _img(db, "A.jpg", scene=0.0)
    b = _img(db, "B.jpg"); b_inst = _person(db, b, 0.0)
    v = make_video(db, "v.mp4"); v_inst = _frame(db, v, 1.0, scene=0.0, cloth=0.0)
    p = _img(db, "P.jpg", scene=0.2); p_inst = _person(db, p, 0.2)
    w = make_video(db, "w.mp4")
    _frame(db, w, 3.0, scene=0.3, cloth=0.3)
    _frame(db, w, 30.0, scene=0.6, cloth=0.6)
    _finished(db)
    return {"a": a, "b": b, "b_inst": b_inst, "v": v, "v_inst": v_inst,
            "p": p, "p_inst": p_inst, "w": w}


def _search(client, conditions, **kw):
    return client.post("/api/composition/search",
                       json={"conditions": conditions, **kw})


def _ids(payload):
    return [it["id"] if it["type"] == "image" else ("video", it["video_id"])
            for it in payload["items"]]


def test_resolve_then_search_round_trips_the_version(api_client, library):
    lib = library
    r = api_client.post("/api/composition/resolve", json={"kind": "image", "image_id": lib["b"]})
    assert r.status_code == 200, r.text
    resolved = r.json()
    assert resolved["default_subject_id"] == lib["b_inst"]
    assert resolved["axes"]["clothing"]["available"] is True
    assert resolved["axes"]["scene"]["available"] is False       # B has no scene vector

    r = _search(api_client, [
        {"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}},
        {"axis": "clothing", "priority": "primary",
         "reference": {"kind": "image", "image_id": lib["b"],
                       "subject_id": resolved["default_subject_id"],
                       "version": resolved["version"]}},
    ], person_binding="same", media="all", limit=10)
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["status"] == "ok"
    # V@1 matches both references identically (scene 0.0, clothing 0.0) and is not a reference here -> 1st,
    # followed by P (0.2) and W (best frame 0.3).
    assert _ids(payload) == [("video", lib["v"]), lib["p"], ("video", lib["w"])]
    assert payload["items"][2]["rep_ts"] == 3.0 and payload["items"][2]["frames"] == 2
    assert payload["conditions"][1]["subject_id"] == lib["b_inst"]
    assert payload["conditions"][1]["reference"]["version"] == resolved["version"]
    assert payload["evaluated"] == {"images": 1, "frames": 3, "videos": 2}


def test_the_four_reference_result_combinations(api_client, library):
    lib = library
    # photo ref -> photos only
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}}],
                media="photo")
    assert r.status_code == 200 and _ids(r.json()) == [lib["p"]]
    # photo ref -> videos only
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}}],
                media="video")
    assert r.status_code == 200 and _ids(r.json()) == [("video", lib["v"]), ("video", lib["w"])]
    assert all(it["type"] == "video" for it in r.json()["items"])
    # frame ref -> photos only
    frame_ref = {"kind": "frame", "video_id": lib["v"], "ts": 1.0, "subject_id": lib["v_inst"]}
    r = _search(api_client, [{"axis": "clothing", "reference": frame_ref}], media="photo")
    assert r.status_code == 200, r.text
    assert _ids(r.json()) == [lib["b"], lib["p"]]
    # frame ref -> videos only: reference frame excluded, W's two frames collapse into one card
    r = _search(api_client, [{"axis": "clothing", "reference": frame_ref}], media="video")
    assert r.status_code == 200 and _ids(r.json()) == [("video", lib["w"])]
    assert r.json()["items"][0]["axes"]["clothing"]["subject_id"] is not None


def test_a_broken_slot_is_a_structured_400(api_client, library):
    lib = library
    r = _search(api_client, [
        {"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}},
        {"axis": "clothing", "reference": {"kind": "image", "image_id": lib["b"],
                                           "subject_id": lib["b_inst"], "version": "stale0000000"}},
    ])
    assert r.status_code == 400
    assert r.json()["detail"] == {
        "code": "reference_stale", "axis": "clothing",
        "message": "參考來源已變更(重新索引、人物重建或模型更換),請重新選取這一槽。"}

    r = _search(api_client, [{"axis": "clothing", "reference": {"kind": "image", "image_id": lib["a"]}}])
    assert r.status_code == 400 and r.json()["detail"]["code"] == "reference_unusable"
    assert r.json()["detail"]["axis"] == "clothing"

    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": 424242}}])
    assert r.status_code == 400 and r.json()["detail"]["code"] == "reference_missing"

    r = api_client.post("/api/composition/resolve", json={"kind": "gif", "image_id": lib["a"]})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "reference_invalid"

    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}}],
                person_binding="both")
    assert r.status_code == 400 and r.json()["detail"]["code"] == "binding_invalid"

    r = api_client.post("/api/composition/search", json={"conditions": "nope"})
    assert r.status_code == 422                                   # malformed payload is 422, not 400


def test_limit_is_clamped_and_total_is_the_whole_ranking(api_client, library):
    lib = library
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}}],
                limit=1)
    payload = r.json()
    assert len(payload["items"]) == 1 and payload["total"] == 3 and payload["limit"] == 1
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": lib["a"]}}],
                limit=5000)
    assert r.json()["limit"] == 200


def test_videos_off_means_media_video_is_refused_and_all_means_photos(api_client, app_db, dino_on):
    db = app_db
    a = _img(db, "A.jpg", scene=0.0)
    p = _img(db, "P.jpg", scene=0.2)
    _finished(db)
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": a}}],
                media="video")
    assert r.status_code == 400 and r.json()["detail"]["code"] == "media_invalid"
    r = _search(api_client, [{"axis": "scene", "reference": {"kind": "image", "image_id": a}}],
                media="all")
    assert r.status_code == 200 and _ids(r.json()) == [p]
    assert r.json()["evaluated"]["frames"] == 0
