"""探索路徑: where the user walked, not what they starred
(legacy/docs/WORK-2026-09-NEIGHBORHOOD-EXPLORATION.md C).

A judgement scores one result list. A trail records the move — from this photo,
along these directions, to that one — and A→B→C→D says more than any single
star because it carries the direction as well as the destination.

Recorded only. These tests pin that: the table fills up and *nothing* about the
ranking changes, which is the property that would quietly disappear the day
someone wires a preference vector in without saying so.
"""
import numpy as np
import pytest

from app import search, visual_model
from tests.conftest import make_image, unit_vec

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


@pytest.fixture
def library(app_db):
    db = app_db
    ids = {}
    for name, axis in (("a", 0), ("b", 1), ("c", 2)):
        image_id = make_image(db, f"{name}.jpg", unit_vec(DIM, axis))
        db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, unit_vec(VDIM, axis).tobytes()))
        ids[name] = image_id
    search.invalidate_embedding_cache()
    return ids


def _step(api_client, from_id, to_id, **body):
    r = api_client.post(f"/api/neighborhood/{from_id}/step",
                        json={"to_id": to_id, **body})
    assert r.status_code == 200, r.text
    return r.json()


def test_a_trail_starts_itself_and_numbers_its_own_steps(api_client, library):
    """The client does not have to keep a counter correct across re-centres,
    reloads and back-navigation; a wrong one would silently corrupt the only
    thing this table stores."""
    first = _step(api_client, library["a"], library["b"])
    assert first["step_index"] == 0 and first["trail_id"]

    second = _step(api_client, library["b"], library["c"],
                   trail_id=first["trail_id"])
    assert second["trail_id"] == first["trail_id"] and second["step_index"] == 1

    elsewhere = _step(api_client, library["a"], library["c"])
    assert elsewhere["trail_id"] != first["trail_id"]
    assert elsewhere["step_index"] == 0


def test_the_directions_in_effect_are_recorded_with_the_move(api_client, library):
    """Two photo ids can be recovered later; the weights and modes at the
    moment of the click cannot."""
    trail = _step(api_client, library["a"], library["b"],
                  weights={"pose": 0.8, "scene": 0.2},
                  modes={"scene": "differ"}, rank=3)["trail_id"]
    _step(api_client, library["b"], library["c"], trail_id=trail,
          weights={"pose": 0.8, "clothing": 0.5}, rank=1)

    body = api_client.get("/api/neighborhood/trails").json()
    assert [t["trail_id"] for t in body["items"]] == [trail]
    steps = body["items"][0]["steps"]
    assert [s["step"] for s in steps] == [0, 1]
    assert steps[0]["from"] == library["a"]
    assert steps[0]["to"] == {"type": "image", "id": library["b"]}
    assert steps[0]["weights"] == {"pose": 0.8, "scene": 0.2}
    assert steps[0]["modes"] == {"scene": "differ"}
    assert steps[0]["rank"] == 3
    assert body["items"][0]["length"] == 2


def test_the_trails_route_is_not_swallowed_by_the_image_id_route(api_client):
    """"trails" would otherwise be parsed as an image id and 422."""
    r = api_client.get("/api/neighborhood/trails")
    assert r.status_code == 200 and r.json() == {"items": []}


def test_newest_trail_first(api_client, library):
    old = _step(api_client, library["a"], library["b"])["trail_id"]
    new = _step(api_client, library["b"], library["c"])["trail_id"]
    body = api_client.get("/api/neighborhood/trails").json()
    assert [t["trail_id"] for t in body["items"]] == [new, old]


def test_an_unknown_photo_or_target_kind_is_refused(api_client, library):
    r = api_client.post("/api/neighborhood/9999/step", json={"to_id": library["a"]})
    assert r.status_code == 404
    r = api_client.post(f"/api/neighborhood/{library['a']}/step",
                        json={"to_id": 1, "to_type": "collection"})
    assert r.status_code == 400


def test_recording_a_trail_changes_no_ranking(api_client, app_db, library,
                                              monkeypatch):
    """The whole point of "record only", pinned.

    Deriving a preference vector from these trails is a change that would move
    every result in the app at once; it does not get to happen as a side effect
    of collecting the data for it.
    """
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    before = search.neighborhood(library["a"], {"overall": 1.0})

    for _ in range(5):
        _step(api_client, library["a"], library["b"], weights={"overall": 1.0})

    after = search.neighborhood(library["a"], {"overall": 1.0})
    assert [it["id"] for it in after["items"]] == [it["id"] for it in before["items"]]
    assert [it["score"] for it in after["items"]] == [it["score"] for it in before["items"]]
    assert app_db.query("SELECT COUNT(*) c FROM neighborhood_steps")[0]["c"] == 5


def test_deleting_the_photo_takes_its_steps_with_it(api_client, app_db, library):
    _step(api_client, library["a"], library["b"])
    app_db.execute("DELETE FROM images WHERE id=?", (library["a"],))
    assert app_db.query("SELECT COUNT(*) c FROM neighborhood_steps")[0]["c"] == 0
