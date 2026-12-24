"""The box/SAM2 recipe switch for the scene and clothing axes
(legacy/docs/plans/PLAN-MULTI-AXIS-SEARCH-SAM2-SAM3-2026-09-23.md §4 P4).

Neither SAM2, DINOv2 nor CLIP is loaded here — every vector below is stored by
hand, because what is under test is not any encoder but the bookkeeping around
*which* stored vectors a query is allowed to read:

* `set_recipe` must refuse to switch an axis to SAM2 while photos it has not
  reached yet exist (rollback to box must never be refused, for the same
  reason a rollback must always work);
* `effective_recipe` must never let one query mix box vectors for some
  candidates with SAM2 vectors for others — a query that reaches video frames
  stays on box until every sampled frame has a SAM2 scan;
* the search entry points (`_scene_region`, `clothing_scores`,
  `clothing_instance_scores`, `similar_region`) must actually read the space
  the resolved recipe points at, and say which recipe answered in `meta`;
* switching back to box must never delete the SAM2 vectors already built —
  rollback is one setting write, not a migration.
"""
import numpy as np
import pytest

from app import db as db_mod
from app import indexer, models, regions, sam2_seg, search, visual_model
from tests.conftest import PRIMARY_MODEL, make_video, make_video_frame, unit_vec
from tests.test_clothing_axis import STANDING, _cloth_image, _finished, _images, _kp, _person
from tests.test_scene_axis import DIM as SCENE_DIM
from tests.test_scene_axis import _scene_image

VKEY = visual_model.DEFAULT_VISUAL_MODEL
DIM = 384


# ---------- defaults ----------

def test_both_axes_default_to_box(app_db):
    assert regions.selected_recipe(regions.AXIS_SCENE) == regions.RECIPE_BOX
    assert regions.selected_recipe(regions.AXIS_CLOTHING) == regions.RECIPE_BOX

    recipe, note = regions.effective_recipe(regions.AXIS_SCENE)
    assert recipe == regions.RECIPE_BOX and note is None
    recipe, note = regions.effective_recipe(regions.AXIS_CLOTHING)
    assert recipe == regions.RECIPE_BOX and note is None


# ---------- set_recipe: one step; the query switches once it is built ----------

def test_choosing_sam2_early_is_recorded_and_takes_effect_once_built(app_db, tmp_path):
    """使用者 2026-09-30:切換要一步完成。Choosing SAM2 is never refused; queries
    stay on the box recipe until the SAM2 photos reach RECIPE_READY_SHARE."""
    first = _scene_image(app_db, str(tmp_path / "a.jpg"), unit_vec(SCENE_DIM, 0))
    second = _scene_image(app_db, str(tmp_path / "b.jpg"), unit_vec(SCENE_DIM, 1))

    state = regions.set_recipe(regions.AXIS_SCENE, regions.RECIPE_SAM2)
    assert state["selected"] == regions.RECIPE_SAM2
    assert state["effective"] == regions.RECIPE_BOX
    recipe, note = regions.effective_recipe(regions.AXIS_SCENE, True, False)
    assert recipe == regions.RECIPE_BOX and "建立中" in note

    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [first])      # 50% < 98%
    assert regions.effective_recipe(regions.AXIS_SCENE, True, False)[0] == regions.RECIPE_BOX

    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [second])
    assert regions.effective_recipe(regions.AXIS_SCENE, True, False) == (regions.RECIPE_SAM2, None)

    # Rollback to box is immediate.
    state = regions.set_recipe(regions.AXIS_SCENE, regions.RECIPE_BOX)
    assert state["selected"] == state["effective"] == regions.RECIPE_BOX


def test_a_few_new_photos_do_not_flip_a_built_axis_back_to_box(app_db, tmp_path):
    ids = [_scene_image(app_db, str(tmp_path / f"{i}.jpg"), unit_vec(SCENE_DIM, 0))
           for i in range(60)]
    regions.mark_indexed(regions.AXIS_SCENE_SAM2, ids[:59])      # 59/60 = 98.3%
    regions.set_recipe(regions.AXIS_SCENE, regions.RECIPE_SAM2)

    assert regions.effective_recipe(regions.AXIS_SCENE, True, False)[0] == regions.RECIPE_SAM2


def test_set_recipe_rejects_bad_axis_or_recipe(app_db):
    with pytest.raises(ValueError):
        regions.set_recipe("pose", regions.RECIPE_SAM2)
    with pytest.raises(ValueError):
        regions.set_recipe(regions.AXIS_SCENE, "nonsense")


# ---------- effective_recipe: never mixes recipes across one query ----------

def test_effective_recipe_falls_back_to_box_until_every_sampled_frame_is_scanned(
        app_db, tmp_path):
    image_id = _scene_image(app_db, str(tmp_path / "a.jpg"), unit_vec(SCENE_DIM, 0))
    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [image_id])
    regions.set_recipe(regions.AXIS_SCENE, regions.RECIPE_SAM2)

    # Photos only: nothing to fall back for.
    recipe, note = regions.effective_recipe(regions.AXIS_SCENE, True, False)
    assert recipe == regions.RECIPE_SAM2 and note is None

    # A sampled frame the SAM2 scene axis has not looked at yet.
    video_id = make_video(app_db, str(tmp_path / "clip.mp4"))
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))

    recipe, note = regions.effective_recipe(regions.AXIS_SCENE, True, True)
    assert recipe == regions.RECIPE_BOX
    assert note is not None and "SAM2" in note

    # Once that frame has a scene_sam2 scan, the query switches as a whole.
    regions.mark_video_frame(video_id, 1.0, regions.AXIS_SCENE_SAM2, state="ready")

    recipe, note = regions.effective_recipe(regions.AXIS_SCENE, True, True)
    assert recipe == regions.RECIPE_SAM2 and note is None


# ---------- search wiring: scene ----------

def test_scene_region_search_switches_which_space_it_ranks(app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    center_id = _scene_image(app_db, str(tmp_path / "center.jpg"), unit_vec(SCENE_DIM, 0))
    a_id = _scene_image(app_db, str(tmp_path / "a.jpg"), unit_vec(SCENE_DIM, 0))
    b_id = _scene_image(app_db, str(tmp_path / "b.jpg"), unit_vec(SCENE_DIM, 1))
    # SAM2-space vectors rank the *other* way: b matches the centre, a does not.
    regions.store(regions.SCOPE_IMAGE, center_id, regions.SCENE_SPACE_SAM2, VKEY,
                 unit_vec(SCENE_DIM, 2))
    regions.store(regions.SCOPE_IMAGE, a_id, regions.SCENE_SPACE_SAM2, VKEY,
                 unit_vec(SCENE_DIM, 3))
    regions.store(regions.SCOPE_IMAGE, b_id, regions.SCENE_SPACE_SAM2, VKEY,
                 unit_vec(SCENE_DIM, 2))
    for axis in (regions.AXIS_SCENE, regions.AXIS_SCENE_SAM2):
        regions.mark_indexed(axis, [center_id, a_id, b_id])
    search.invalidate_embedding_cache()

    scores, warning, meta = search._scene_region(center_id, True, False)
    assert warning is None and meta["recipe"] == "box"
    assert scores[("image", a_id)] > scores[("image", b_id)]

    app_db.set_setting("region_recipe_scene", "sam2")
    search.invalidate_embedding_cache()
    scores2, warning2, meta2 = search._scene_region(center_id, True, False)
    assert warning2 is None and meta2["recipe"] == "sam2"
    assert scores2[("image", b_id)] > scores2[("image", a_id)]


def test_scene_region_search_falls_back_to_box_with_a_pending_frame_in_scope(
        app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    center_id = _scene_image(app_db, str(tmp_path / "center.jpg"), unit_vec(SCENE_DIM, 0))
    regions.store(regions.SCOPE_IMAGE, center_id, regions.SCENE_SPACE_SAM2, VKEY,
                 unit_vec(SCENE_DIM, 0))
    for axis in (regions.AXIS_SCENE, regions.AXIS_SCENE_SAM2):
        regions.mark_indexed(axis, [center_id])
    app_db.set_setting("region_recipe_scene", "sam2")
    video_id = make_video(app_db, str(tmp_path / "clip.mp4"))
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))     # pending: no scan yet
    search.invalidate_embedding_cache()

    scores, warning, meta = search._scene_region(center_id, True, True)

    assert meta["recipe"] == "box"
    assert "recipe_note" in meta
    assert meta["recipe_note"] in meta["notes"]


# ---------- search wiring: clothing ----------

def test_clothing_scores_only_see_the_selected_recipes_spaces(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    qid = _cloth_image(app_db, "q.jpg")
    q = _person(app_db, qid, _kp(**STANDING))
    other_id = _cloth_image(app_db, "other.jpg")
    other = _person(app_db, other_id, _kp(**STANDING))
    for instance_id in (q, other):
        for part in regions.cloth_parts(regions.RECIPE_SAM2):   # ("person",)
            regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                         regions.cloth_space(part, "dino", regions.RECIPE_SAM2),
                         VKEY, unit_vec(DIM, 0))
    search.invalidate_embedding_cache()

    # Box selected (the default): the sam2-only vectors are invisible.
    scores_box, _, _ = _images(search.clothing_scores(qid))
    assert scores_box == {}

    regions.mark_indexed(regions.AXIS_CLOTHING_SAM2, [qid, other_id])
    app_db.set_setting("region_recipe_clothing", "sam2")
    search.invalidate_embedding_cache()
    scores_sam2, warning, meta = _images(search.clothing_scores(qid))
    assert warning is None
    assert other_id in scores_sam2
    assert meta["recipe"] == "sam2"


def test_clothing_instance_scores_follow_the_same_recipe_switch(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    qid = _cloth_image(app_db, "q.jpg")
    q = _person(app_db, qid, _kp(**STANDING))
    other_id = _cloth_image(app_db, "other.jpg")
    other = _person(app_db, other_id, _kp(**STANDING))
    for instance_id in (q, other):
        regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                     regions.cloth_space(regions.CLOTH_PERSON_PART, "dino", regions.RECIPE_SAM2),
                     VKEY, unit_vec(DIM, 0))
    regions.mark_indexed(regions.AXIS_CLOTHING_SAM2, [qid, other_id])
    search.invalidate_embedding_cache()

    scores_box, _, _ = search.clothing_instance_scores(regions.SCOPE_POSE_INSTANCE, q)
    assert (regions.SCOPE_POSE_INSTANCE, other) not in scores_box

    app_db.set_setting("region_recipe_clothing", "sam2")
    search.invalidate_embedding_cache()
    scores_sam2, warning, meta = search.clothing_instance_scores(
        regions.SCOPE_POSE_INSTANCE, q)
    assert warning is None
    assert (regions.SCOPE_POSE_INSTANCE, other) in scores_sam2
    assert meta["recipe"] == "sam2"


# ---------- similar_region accepts the SAM2 scene space ----------

def test_similar_region_accepts_the_sam2_scene_space(app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    center_id = _scene_image(app_db, str(tmp_path / "c.jpg"), None)
    other_id = _scene_image(app_db, str(tmp_path / "o.jpg"), None)
    for image_id in (center_id, other_id):
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE_SAM2, VKEY,
                     unit_vec(SCENE_DIM, 0))
    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [center_id, other_id])
    search.invalidate_embedding_cache()

    res = search.similar_region(center_id, regions.SCENE_SPACE_SAM2, limit=10)

    assert res["recipe"] == "sam2"
    assert res["items"] and res["items"][0]["id"] == other_id


# ---------- API ----------

def test_recipes_api_shape_and_switch(api_client, app_db, tmp_path, monkeypatch):
    body = api_client.get("/api/regions/recipes").json()
    assert set(body) == {regions.AXIS_SCENE, regions.AXIS_CLOTHING, regions.AXIS_EXPOSURE}
    assert body[regions.AXIS_SCENE]["selected"] == "box"
    assert set(body[regions.AXIS_SCENE]["choices"]) == {"box", "sam2"}

    image_id = _scene_image(app_db, str(tmp_path / "a.jpg"), unit_vec(SCENE_DIM, 0))

    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: False)
    response = api_client.post(
        "/api/regions/recipes", json={"axis": regions.AXIS_SCENE, "recipe": "sam2"})
    assert response.status_code == 409          # nothing could ever build it

    # One step: choosing SAM2 also queues what its photo half still needs.
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: True)
    queued = []
    monkeypatch.setattr(indexer, "start_regions_backfill",
                        lambda axes: queued.append(axes) or 1)
    response = api_client.post(
        "/api/regions/recipes", json={"axis": regions.AXIS_SCENE, "recipe": "sam2"})
    assert response.status_code == 200
    body = response.json()
    assert body["selected"] == "sam2" and body["effective"] == "box"
    assert queued == [[regions.AXIS_SCENE_SAM2]] and body["started"] == ["photos"]

    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [image_id])
    assert api_client.get("/api/regions/recipes").json()[regions.AXIS_SCENE]["effective"] == "sam2"

    response = api_client.post(
        "/api/regions/recipes", json={"axis": "pose", "recipe": "sam2"})
    assert response.status_code == 400

    status = api_client.get("/api/regions/status").json()
    assert "recipes" in status
    assert status["recipes"][regions.AXIS_SCENE]["selected"] == "sam2"


# ---------- rollback keeps both spaces ----------

def test_rollback_to_box_does_not_delete_sam2_vectors(app_db, tmp_path):
    image_id = _scene_image(app_db, str(tmp_path / "a.jpg"), unit_vec(SCENE_DIM, 0))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE_SAM2, VKEY,
                 unit_vec(SCENE_DIM, 1))
    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [image_id])

    regions.set_recipe(regions.AXIS_SCENE, regions.RECIPE_SAM2)
    regions.set_recipe(regions.AXIS_SCENE, regions.RECIPE_BOX)

    assert regions.get_vector(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE,
                              VKEY) is not None
    assert regions.get_vector(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE_SAM2,
                              VKEY) is not None
