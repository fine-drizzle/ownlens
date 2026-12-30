"""Per-image axis availability — whether this axis can answer for a given photo.

The direction panel disables what it cannot offer, and the whole point of this
probe is the distinction the library-wide coverage numbers cannot make: an axis
that is built, finished and working can still have nothing for *this* photo,
because a close-up whose subject fills the frame has no scene to compare. That
"no" has no button behind it, so `reason` must not say `index`.
"""
import json

import numpy as np
import pytest

from app import regions, search, visual_model
from tests.conftest import make_image, unit_vec

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


def _pose_indexed(db, image_id):
    db.execute("UPDATE images SET pose_indexed_at=?, scene_indexed_at=?, "
               "cloth_indexed_at=?, pair_indexed_at=?, cover_indexed_at=? WHERE id=?",
               (db.now(), db.now(), db.now(), db.now(), db.now(), image_id))


def _instance(db, image_id, quality=1.0):
    return db.execute(
        "INSERT INTO pose_instances(image_id, person_idx, bbox, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?)",
        (image_id, 0, json.dumps([0.1, 0.1, 0.5, 0.9]), b"", b"x", b"x", b"", quality))


@pytest.fixture
def library(app_db, monkeypatch):
    """Two pose-indexed photos with a scene vector each, DINOv2 on."""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    ids = []
    for i in range(2):
        image_id = make_image(app_db, f"C:/p/{i}.jpg", unit_vec(512, i))
        # When DINOv2 is enabled, the overall axis compares DINO vectors rather than CLIP vectors.
        app_db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                       (image_id, VKEY, unit_vec(DIM, i).tobytes()))
        _pose_indexed(app_db, image_id)
        _instance(app_db, image_id)
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                      unit_vec(DIM, i))
        ids.append(image_id)
    return ids


def test_a_photo_with_every_vector_can_use_overall_pose_and_scene(library, app_db):
    axes = search.axis_availability(library[0])
    assert axes["overall"]["available"] and axes["overall"]["reason"] == "ok"
    assert axes["pose"]["available"] and axes["pose"]["reason"] == "ok"
    assert axes["scene"]["available"] and axes["scene"]["reason"] == "ok"


def test_a_person_filling_the_frame_leaves_the_scene_axis_unavailable_without_a_button(
        library, app_db):
    """The axis is built and other photos have scene vectors — this one simply
    has none. Telling the user to go build an index would be a lie."""
    app_db.execute("DELETE FROM region_embeddings WHERE scope=? AND ref_id=? AND space=?",
                   (regions.SCOPE_IMAGE, library[0], regions.SCENE_SPACE))
    axes = search.axis_availability(library[0])
    assert axes["scene"]["available"] is False
    assert axes["scene"]["reason"] == "image"
    assert axes["scene"]["reason"] not in search.FIXABLE_REASONS
    assert "人物填滿" in axes["scene"]["note"]
    # the other photo still has one
    assert search.axis_availability(library[1])["scene"]["available"] is True


def test_an_unbuilt_scene_index_is_reported_as_fixable(library, app_db):
    app_db.execute("UPDATE images SET scene_indexed_at=NULL")
    axes = search.axis_availability(library[0])
    assert axes["scene"]["available"] is False
    assert axes["scene"]["reason"] == "index"
    assert axes["scene"]["reason"] in search.FIXABLE_REASONS


def test_another_photo_missing_from_the_index_does_not_make_this_one_fixable(
        library, app_db):
    """Coverage is a library-wide number, whereas per-photo availability is not.

    Photo B has never been scene-indexed, so coverage < 100% and the Settings
    bar rightly says there is work left. Photo A is already done and simply has
    no background — building the index would not give it one, so its "no" must
    stay unfixable."""
    app_db.execute("UPDATE images SET scene_indexed_at=NULL WHERE id=?", (library[1],))
    app_db.execute("DELETE FROM region_embeddings WHERE scope=? AND ref_id=? AND space=?",
                   (regions.SCOPE_IMAGE, library[0], regions.SCENE_SPACE))
    axes = search.axis_availability(library[0])
    assert axes["scene"]["reason"] == "image"
    assert axes["scene"]["reason"] not in search.FIXABLE_REASONS
    assert "還沒建索引" not in axes["scene"]["note"]
    # …and photo B, the one actually waiting on the indexer, does get the button.
    assert search.axis_availability(library[1])["scene"]["reason"] == "index"


def test_a_re_posed_photo_falls_back_to_pending_for_the_derived_axes(library, app_db):
    """Re-detecting poses invalidates everything derived from the boxes, and
    the same predicate the indexer queues on must drive the panel."""
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   ("2099-01-01T00:00:00", library[0]))
    axes = search.axis_availability(library[0])
    assert axes["scene"]["reason"] == "index"
    assert axes["scene"]["reason"] in search.FIXABLE_REASONS


def test_dinov2_off_turns_the_scene_and_clothing_axes_off_not_unbuilt(library, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    axes = search.axis_availability(library[0])
    assert axes["scene"]["reason"] == "off"
    assert axes["clothing"]["reason"] == "off"
    # The overall axis does not require DINO: when disabled, it falls back to CLIP and stays available.
    assert axes["overall"]["available"] is True


def test_no_detected_person_leaves_pose_unavailable_while_others_have_poses(library, app_db):
    app_db.execute("DELETE FROM pose_instances WHERE image_id=?", (library[0],))
    axes = search.axis_availability(library[0])
    assert axes["pose"]["available"] is False
    assert axes["pose"]["reason"] == "image"


def test_pose_quality_below_the_strictness_floor_is_not_a_missing_index(library, app_db):
    """A detection too poor to trust at strict mode is still a detection: the answer
    is "not at this strictness", not "go build the pose index"."""
    app_db.execute("UPDATE pose_instances SET quality2d=0.3 WHERE image_id=?", (library[0],))
    assert search.axis_availability(library[0], strictness="嚴")["pose"]["reason"] == "image"
    assert search.axis_availability(library[0], strictness="寬")["pose"]["available"] is True


def test_face_recognition_off_is_off_and_never_claims_the_photo_is_at_fault(library):
    axes = search.axis_availability(library[0])
    assert axes["person"]["available"] is False
    assert axes["person"]["reason"] == "off"


def test_the_endpoint_answers_per_image(api_client, app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    image_id = make_image(app_db, "C:/p/only.jpg", unit_vec(512, 0))
    _pose_indexed(app_db, image_id)
    r = api_client.get(f"/api/neighborhood/{image_id}/axes")
    assert r.status_code == 200, r.text
    axes = r.json()["axes"]
    assert set(axes) >= {"overall", "pose", "scene", "person", "clothing", "interaction"}
    assert axes["pose"]["available"] is False       # no pose instances at all
    assert api_client.get("/api/neighborhood/999999/axes").status_code == 404
