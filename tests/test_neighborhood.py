"""The visual neighborhood: multi-axis similarity around one image
(legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md 階段 2).

What matters here is the fusion contract, not the encoders: weights combine at
the rank level, an axis that cannot answer degrades to a warning instead of an
error, and a missing axis is *not* rewarded — the case that decides whether an
image good on one sparse axis can outrank one good on every axis.
"""
import json

import numpy as np
import pytest

from app import face, pose, regions, search, visual_model
from tests.conftest import make_image, unit_vec

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


def _img(db, path, clip_axis, dino_axis=None, scene_axis=None, pose_indexed=True):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    if dino_axis is not None:
        db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, unit_vec(VDIM, dino_axis).tobytes()))
    if pose_indexed:
        db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    if scene_axis is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                      unit_vec(VDIM, scene_axis))
    return image_id


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def test_single_axis_matches_that_space(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0, scene_axis=0)
    same_scene = _img(db, "scene.jpg", 5, dino_axis=9, scene_axis=0)
    same_look = _img(db, "look.jpg", 6, dino_axis=0, scene_axis=9)
    search.invalidate_embedding_cache()

    by_scene = search.neighborhood(q, {"scene": 1.0})
    assert [it["id"] for it in by_scene["items"]][0] == same_scene
    by_overall = search.neighborhood(q, {"overall": 1.0})
    assert [it["id"] for it in by_overall["items"]][0] == same_look


def test_weights_change_the_order(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0, scene_axis=0)
    scene_match = _img(db, "scene.jpg", 5, dino_axis=9, scene_axis=0)
    look_match = _img(db, "look.jpg", 6, dino_axis=0, scene_axis=9)
    search.invalidate_embedding_cache()

    scene_heavy = search.neighborhood(q, {"scene": 0.9, "overall": 0.1})
    look_heavy = search.neighborhood(q, {"scene": 0.1, "overall": 0.9})
    assert scene_heavy["items"][0]["id"] == scene_match
    assert look_heavy["items"][0]["id"] == look_match


def test_a_missing_axis_is_not_rewarded(app_db, dino_on):
    """The decision that shapes the whole feature: an image that only exists on
    one axis must not beat an image that is good on both. Renormalizing the
    weights per candidate (which is right for screenshot → source, where a
    missing route is a technical gap) would invert this."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0, scene_axis=0)
    both = _img(db, "both.jpg", 1, dino_axis=1, scene_axis=1)     # 2nd on each axis
    scene_only = _img(db, "scene-only.jpg", 2, dino_axis=None, scene_axis=0)
    # scene_only is rank 1 on scene and absent from overall (no DINO vector).
    search.invalidate_embedding_cache()

    res = search.neighborhood(q, {"overall": 0.5, "scene": 0.5})
    order = [it["id"] for it in res["items"]]
    assert order.index(both) < order.index(scene_only)
    explain = res["items"][order.index(scene_only)]["explain"]
    assert "overall_rank" not in explain and explain["scene_rank"] == 1


def test_unavailable_axis_warns_instead_of_failing(app_db, dino_on, monkeypatch):
    db = app_db
    monkeypatch.setattr(face, "is_enabled", lambda: False)
    q = _img(db, "q.jpg", 0, dino_axis=0)
    other = _img(db, "other.jpg", 1, dino_axis=1)
    search.invalidate_embedding_cache()

    res = search.neighborhood(q, {"overall": 0.6, "person": 0.4, "scene": 0.2})
    assert [it["id"] for it in res["items"]] == [other]
    assert res["axes"]["person"]["available"] is False
    assert res["axes"]["scene"]["available"] is False
    assert any("person" in w for w in res["warnings"])
    assert any("場景索引" in w for w in res["warnings"])


def test_all_axes_unavailable_returns_a_message(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(face, "is_enabled", lambda: False)
    q = make_image(db, "q.jpg", unit_vec(DIM, 0))
    search.invalidate_embedding_cache()
    res = search.neighborhood(q, {"scene": 1.0, "person": 1.0})
    assert res["total"] == 0 and "沒有資料" in res["message"]


def test_pose_axis_joins_the_fusion(app_db, dino_on, monkeypatch):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0)
    posed = _img(db, "posed.jpg", 8, dino_axis=8)
    plain = _img(db, "plain.jpg", 1, dino_axis=1)
    search.invalidate_embedding_cache()
    monkeypatch.setattr(pose, "similarity_scores",
                        lambda image_id, space="pose2d", strictness=None: {posed: 0.9})

    res = search.neighborhood(q, {"pose": 0.9, "overall": 0.1})
    assert res["items"][0]["id"] == posed
    assert res["items"][0]["explain"]["pose_score"] == 0.9
    assert res["axes"]["pose"]["space"] == "pose2d"
    # …and the plain photo is still there through the overall axis
    assert plain in [it["id"] for it in res["items"]]


def test_person_axis_uses_face_scores(app_db, dino_on, monkeypatch):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0)
    same_person = _img(db, "same.jpg", 4, dino_axis=4)
    monkeypatch.setattr(face, "is_enabled", lambda: True)
    monkeypatch.setattr(face, "similarity_scores", lambda image_id: {same_person: 0.8})
    search.invalidate_embedding_cache()

    res = search.neighborhood(q, {"person": 1.0})
    assert [it["id"] for it in res["items"]] == [same_person]
    assert res["items"][0]["explain"]["person_score"] == 0.8


def test_zero_weights_are_rejected(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0)
    with pytest.raises(ValueError):
        search.neighborhood(q, {"overall": 0.0, "scene": 0.0})


def test_query_excludes_itself(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0, scene_axis=0)
    _img(db, "other.jpg", 1, dino_axis=1, scene_axis=1)
    search.invalidate_embedding_cache()
    res = search.neighborhood(q, {"overall": 1.0, "scene": 1.0})
    assert q not in [it["id"] for it in res["items"]]


# ---------- API ----------

def test_api_neighborhood_reads_weights(api_client, app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0, scene_axis=0)
    scene_match = _img(db, "scene.jpg", 5, dino_axis=9, scene_axis=0)
    _img(db, "look.jpg", 6, dino_axis=0, scene_axis=9)
    search.invalidate_embedding_cache()

    r = api_client.get(f"/api/neighborhood/{q}?w_scene=0.9&w_overall=0.1")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["items"][0]["id"] == scene_match
    assert body["axes"]["scene"]["weight"] == 0.9

    # no weights at all -> the documented default (overall only)
    r = api_client.get(f"/api/neighborhood/{q}")
    assert r.status_code == 200
    assert set(r.json()["axes"]) == {"overall"}


def test_api_judgements_round_trip(api_client, app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0)
    good = _img(db, "good.jpg", 1, dino_axis=1)
    bad = _img(db, "bad.jpg", 2, dino_axis=2)

    r = api_client.post(f"/api/neighborhood/{q}/judge", json={
        "weights": {"overall": 1.0},
        "results": [{"type": "image", "id": good, "verdict": 1, "rank": 1},
                    {"type": "image", "id": bad, "verdict": -1, "rank": 2}]})
    assert r.status_code == 200, r.text
    assert r.json()["saved"] == 2 and r.json()["total_for_query"] == 2

    r = api_client.get(f"/api/neighborhood/{q}/judgements")
    items = {it["id"]: it["verdict"] for it in r.json()["items"]}
    assert items == {good: 1, bad: -1}
    # the weights in effect are stored with the verdict: a judgement only means
    # something together with the question that produced it
    stored = db.query(
        "SELECT weights FROM neighborhood_judgements WHERE result_id=?", (good,))[0]
    assert json.loads(stored["weights"]) == {"overall": 1.0}

    # re-judging replaces, verdict 0 clears
    api_client.post(f"/api/neighborhood/{q}/judge", json={
        "results": [{"type": "image", "id": good, "verdict": -1}]})
    api_client.post(f"/api/neighborhood/{q}/judge", json={
        "results": [{"type": "image", "id": bad, "verdict": 0}]})
    r = api_client.get(f"/api/neighborhood/{q}/judgements")
    items = {it["id"]: it["verdict"] for it in r.json()["items"]}
    assert items == {good: -1}


def test_api_judge_validates(api_client, app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino_axis=0)
    r = api_client.post(f"/api/neighborhood/{q}/judge", json={
        "results": [{"type": "image", "id": 1, "verdict": 5}]})
    assert r.status_code == 400
    r = api_client.post("/api/neighborhood/999999/judge", json={"results": []})
    assert r.status_code == 404
