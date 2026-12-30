"""How far an axis reaches — unbuilt, finished with nothing to see, and
finished but covering only a few photos are three distinct states that must not
share the same message.

The coverage fix established that *not producing a vector is a legitimate
outcome*. This is the other half of that: once an axis is finished, a thin
result is a fact about the library, not a defect, and the UI must not offer a
button that would change nothing. Only `unbuilt` is a warning; `empty` and
`narrow` are notes.
"""
import numpy as np
import pytest

from app import regions, search, visual_model
from tests.conftest import make_image, unit_vec

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


def _image(db, path) -> int:
    image_id = make_image(db, path, unit_vec(512, 0))
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _library(db, n: int) -> list[int]:
    return [_image(db, f"p{i}.jpg") for i in range(n)]


def _pair(image_id: int, seed: int = 0) -> None:
    regions.store(regions.SCOPE_IMAGE, image_id, regions.PAIR_SPACE, VKEY,
                  unit_vec(DIM, seed))


# ---------- the four states ----------

def test_an_unfinished_axis_names_the_remaining_count(app_db):
    """A count, not a percentage: remaining image count is actionable,
    whereas a low percentage reads like a defect grade."""
    db = app_db
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids[:3])

    info = regions.reach(regions.AXIS_INTERACTION, 3)
    assert info["state"] == "unbuilt"
    assert "還差 7 張" in info["text"]


def test_a_finished_axis_with_nothing_to_see_does_not_ask_for_an_index(app_db):
    """Replaces the misleading prompt telling libraries with no two-person
    photos to build an unbuilt interaction index when running it changes nothing."""
    db = app_db
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)

    info = regions.reach(regions.AXIS_INTERACTION, 0)
    assert info["state"] == "empty"
    assert "尚未建立" not in info["text"] and "一鍵建立" not in info["text"]
    assert "沒有東西可比" in info["text"]


def test_a_finished_but_thin_axis_reports_both_counts(app_db):
    db = app_db
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)

    info = regions.reach(regions.AXIS_INTERACTION, 2)
    assert info["state"] == "narrow"
    assert "2 張" in info["text"] and "10 張" in info["text"]


def test_a_broad_finished_axis_says_nothing(app_db):
    db = app_db
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)

    info = regions.reach(regions.AXIS_INTERACTION, 9)
    assert info["state"] == "ready" and info["text"] is None


def test_the_narrow_threshold_is_a_share_of_the_library(app_db):
    db = app_db
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)
    cut = int(regions.NARROW_REACH * 10)

    assert regions.reach(regions.AXIS_INTERACTION, cut - 1)["state"] == "narrow"
    assert regions.reach(regions.AXIS_INTERACTION, cut)["state"] == "ready"


# ---------- how the axis reports it ----------

def test_an_empty_finished_axis_is_not_reported_as_missing(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    ids = _library(db, 4)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_region(ids[0], regions.PAIR_SPACE)
    assert scores == {} and meta["reach"] == "empty"
    assert "尚未建立" not in warning

    body = search.similar_region(ids[0], regions.PAIR_SPACE)
    assert body["total"] == 0 and body["reach"] == "empty"
    assert "一鍵建立" not in body["message"]


def test_a_narrow_axis_still_answers_and_warns_about_nothing(app_db, monkeypatch):
    """It works. It is finished. It just does not reach most photos."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)
    _pair(ids[0])
    _pair(ids[1])
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_region(ids[0], regions.PAIR_SPACE)
    assert scores == {("image", ids[1]): pytest.approx(1.0)}
    assert warning is None                     # not a warning…
    assert meta["reach"] == "narrow"
    assert "2 張" in meta["reach_note"]         # …but it is said


def test_neighborhood_keeps_notes_apart_from_warnings(app_db, monkeypatch):
    """Filing "this axis reaches 2 of 10 photos" as a warning would teach the
    user to ignore the warnings that do need action."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)
    _pair(ids[0])
    _pair(ids[1])
    search.invalidate_embedding_cache()

    body = search.neighborhood(ids[0], {"interaction": 1.0})
    assert body["warnings"] == []
    assert len(body["notes"]) == 1 and body["notes"][0].startswith("interaction:")
    assert body["axes"]["interaction"]["reach"] == "narrow"


def test_an_unfinished_axis_is_a_warning_not_a_note(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids[:5])
    _pair(ids[0])
    _pair(ids[1])
    search.invalidate_embedding_cache()

    body = search.neighborhood(ids[0], {"interaction": 1.0})
    assert body["notes"] == []
    assert len(body["warnings"]) == 1 and "還差 5 張" in body["warnings"][0]


def test_the_api_carries_reach_through_to_the_ui(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    ids = _library(db, 10)
    regions.mark_indexed(regions.AXIS_INTERACTION, ids)
    _pair(ids[0])
    _pair(ids[1])
    search.invalidate_embedding_cache()

    body = api_client.get(f"/api/neighborhood/{ids[0]}?w_interaction=1").json()
    assert body["axes"]["interaction"]["reach"] == "narrow"
    assert body["axes"]["interaction"]["vectors"] == 2
    assert body["axes"]["interaction"]["coverage"] == 1.0
    assert body["warnings"] == [] and len(body["notes"]) == 1
