"""Axis modes: a direction can rank, or it can constrain (lock / differ).

A weight cannot say "hold the pose and the interaction, show me a different
scene" — weighting pose up just makes the results that are similar in *every*
respect win, which is the opposite of the request. So an axis also has a mode:
"similar" ranks (the original behaviour), "lock" keeps only what the axis
already agrees with, "differ" drops it.

What these tests pin is the contract, not the encoders: what each constraint
cuts, what it must never cut, that constraints do not touch the ordering, and
that a constraint on an axis with no data is refused out loud instead of
silently changing the query.
"""
import numpy as np
import pytest

from app import regions, search, visual_model
from tests.conftest import make_image, unit_vec

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


def graded(dim: int, near: int, far: int, t: float) -> np.ndarray:
    """A unit vector t of the way from basis "near" towards basis "far".

    Cosine against "near" falls monotonically as t grows, so a set of these
    gives the constraint axes a *strict* ranking. Orthogonal basis vectors
    (unit_vec) would tie every non-match at 0.0 and the rank order under test
    would really be dictionary order.
    """
    v = np.zeros(dim, dtype=np.float32)
    v[near] = 1.0 - t
    v[far] = t
    return (v / np.linalg.norm(v)).astype(np.float32)


def _img(db, path, clip_axis, dino=None, scene=None):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    if dino is not None:
        db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, np.asarray(dino, dtype=np.float32).tobytes()))
    if scene is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY, scene)
    return image_id


def _refresh():
    search.invalidate_embedding_cache()
    search.invalidate_region_cache()


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def test_lock_keeps_only_what_the_axis_agrees_with(app_db, dino_on):
    """The case weights cannot express: the best overall match is thrown away
    because it is in the wrong scene."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    same_scene = _img(db, "near.jpg", 1, dino=unit_vec(VDIM, 5),
                      scene=graded(VDIM, 0, 1, 0.1))
    same_look = _img(db, "far.jpg", 2, dino=unit_vec(VDIM, 0),
                     scene=graded(VDIM, 0, 1, 0.95))
    _refresh()

    plain = search.neighborhood(q, {"overall": 1.0})
    assert plain["items"][0]["id"] == same_look        # identical whole-frame look

    locked = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                                 modes={"scene": "lock"})
    assert [it["id"] for it in locked["items"]] == [same_scene]
    assert locked["axes"]["scene"]["mode"] == "lock"
    assert locked["axes"]["scene"]["removed"] == 1


def test_differ_drops_the_closest_and_keeps_what_the_axis_never_saw(app_db, dino_on):
    """"But not these clothes" excludes the matches; it does not exclude the
    photos the axis has nothing to say about. Those are precisely the ones that
    are certainly not the same."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    twin = _img(db, "twin.jpg", 1, dino=unit_vec(VDIM, 1),
                scene=graded(VDIM, 0, 1, 0.05))
    elsewhere = _img(db, "elsewhere.jpg", 2, dino=unit_vec(VDIM, 2),
                     scene=graded(VDIM, 0, 1, 0.9))
    no_scene = _img(db, "noscene.jpg", 3, dino=unit_vec(VDIM, 3))
    _refresh()

    # 0.3, not 1.0: full-strength differ now keeps only the least similar 10%,
    # and this axis only ranked two photos, which would drop `elsewhere` too.
    # Cut depth is the slider's job; this test checks what gets cut.
    out = search.neighborhood(q, {"overall": 1.0, "scene": 0.3},
                              modes={"scene": "differ"})
    ids = {it["id"] for it in out["items"]}
    assert twin not in ids
    assert ids == {elsewhere, no_scene}
    assert out["axes"]["scene"]["cut_rank"] == 1


def test_differ_at_full_strength_keeps_only_the_least_similar_tenth(app_db, dino_on):
    """`lock` and `differ` mirror the same constant: at full strength one keeps
    the most similar 10% and the other keeps the least similar 10%. If differ
    could only drop a quarter, the far end of the corridor ("same scene,
    completely different pose") would be unreachable."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    # Ten photos ordered from near to far scene. Full differ must keep only the farthest one.
    graded_ids = [_img(db, f"g{i}.jpg", i + 1, dino=unit_vec(VDIM, i + 1),
                       scene=graded(VDIM, 0, 1, 0.05 * (i + 1)))
                  for i in range(10)]
    _refresh()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "differ"})

    assert [it["id"] for it in out["items"]] == [graded_ids[-1]]
    assert out["axes"]["scene"]["cut_rank"] == 9      # drop the top 90%
    assert out["axes"]["scene"]["removed"] == 9


def test_lock_excludes_what_the_axis_never_saw(app_db, dino_on):
    """The mirror of the previous test: nothing says the un-indexed photo is in
    the same scene, so a lock cannot let it through."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    same_scene = _img(db, "near.jpg", 1, dino=unit_vec(VDIM, 1),
                      scene=graded(VDIM, 0, 1, 0.1))
    no_scene = _img(db, "noscene.jpg", 2, dino=unit_vec(VDIM, 2))
    _refresh()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "lock"})
    assert [it["id"] for it in out["items"]] == [same_scene]
    assert no_scene not in {it["id"] for it in out["items"]}


def test_a_constraint_does_not_rank(app_db, dino_on):
    """A locked axis decides who is allowed in, never who comes first — that is
    what separates it from a heavy weight."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    better_look = _img(db, "look.jpg", 1, dino=graded(VDIM, 0, 5, 0.1),
                       scene=graded(VDIM, 0, 1, 0.4))
    better_scene = _img(db, "scene.jpg", 2, dino=graded(VDIM, 0, 5, 0.4),
                        scene=graded(VDIM, 0, 1, 0.1))
    _refresh()

    ranked_by_scene = search.neighborhood(q, {"overall": 0.2, "scene": 0.8})
    assert ranked_by_scene["items"][0]["id"] == better_scene

    # Scene demoted to a constraint. On a constraint axis the weight is the
    # *strength* of the cut, not a share of the query, so 0.1 is a loose lock
    # that keeps both candidates — and the ordering then comes from the only
    # axis still ranking, however small its weight.
    locked = search.neighborhood(q, {"overall": 0.2, "scene": 0.1},
                                 modes={"scene": "lock"})
    assert [it["id"] for it in locked["items"]] == [better_look, better_scene]
    assert locked["axes"]["scene"]["removed"] == 0


def test_constraints_alone_have_nothing_to_rank(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    _img(db, "a.jpg", 1, dino=unit_vec(VDIM, 1), scene=graded(VDIM, 0, 1, 0.1))
    _refresh()

    out = search.neighborhood(q, {"scene": 1.0}, modes={"scene": "lock"})
    assert out["total"] == 0
    assert "只有限制" in out["message"]


def test_a_constraint_on_an_axis_with_no_data_is_not_applied(app_db, dino_on):
    """Silently dropping every result because the query photo has no scene
    vector would answer a question nobody asked."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0))          # no scene vector
    a = _img(db, "a.jpg", 1, dino=unit_vec(VDIM, 1), scene=graded(VDIM, 0, 1, 0.1))
    b = _img(db, "b.jpg", 2, dino=unit_vec(VDIM, 2), scene=graded(VDIM, 0, 1, 0.9))
    _refresh()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "lock"})
    assert {it["id"] for it in out["items"]} == {a, b}
    assert any("鎖定沒有套用" in w for w in out["warnings"])


def test_a_lock_that_leaves_nothing_says_so(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    _img(db, "look.jpg", 1, dino=unit_vec(VDIM, 1))           # ranks, has no scene
    _img(db, "scene.jpg", 2, scene=graded(VDIM, 0, 1, 0.1))   # scene only, no DINO
    _refresh()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "lock"})
    assert out["total"] == 0
    assert "限制太緊" in out["message"]


def test_explain_carries_the_constraint_axis_too(app_db, dino_on):
    """A constraint has no RRF route, so nothing else would record why it let a
    result through."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    keep = _img(db, "keep.jpg", 1, dino=unit_vec(VDIM, 1),
                scene=graded(VDIM, 0, 1, 0.1))
    _img(db, "drop.jpg", 2, dino=unit_vec(VDIM, 2), scene=graded(VDIM, 0, 1, 0.95))
    _refresh()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "lock"})
    assert out["items"][0]["id"] == keep
    explain = out["items"][0]["explain"]
    assert explain["scene_rank"] == 1
    assert explain["scene_score"] > 0.9
    assert out["source"]["modes"]["scene"] == "lock"


def test_a_mode_without_a_weight_is_ignored(app_db, dino_on):
    """Weight 0 means the axis is off, and a mode on an axis that is off is not
    an error — it is nothing."""
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    a = _img(db, "a.jpg", 1, dino=unit_vec(VDIM, 1), scene=graded(VDIM, 0, 1, 0.95))
    _refresh()

    out = search.neighborhood(q, {"overall": 1.0}, modes={"scene": "lock"})
    assert [it["id"] for it in out["items"]] == [a]
    assert "scene" not in out["axes"]


def test_unknown_mode_is_rejected(app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0))
    with pytest.raises(ValueError):
        search.neighborhood(q, {"overall": 1.0}, modes={"overall": "invert"})


def test_api_passes_modes_through(api_client, app_db, dino_on):
    db = app_db
    q = _img(db, "q.jpg", 0, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.0))
    near = _img(db, "near.jpg", 1, dino=unit_vec(VDIM, 5),
                scene=graded(VDIM, 0, 1, 0.1))
    _img(db, "far.jpg", 2, dino=unit_vec(VDIM, 0), scene=graded(VDIM, 0, 1, 0.95))
    _refresh()

    r = api_client.get(f"/api/neighborhood/{q}"
                       "?w_overall=1&w_scene=1&mode_scene=lock")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [it["id"] for it in body["items"]] == [near]
    assert body["axes"]["scene"]["mode"] == "lock"

    r = api_client.get(f"/api/neighborhood/{q}?w_overall=1&mode_overall=sideways")
    assert r.status_code == 400
