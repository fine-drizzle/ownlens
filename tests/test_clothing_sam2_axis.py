"""The SAM2-gated clothing axis: the whole owned silhouette, one ``person`` crop
(recipe v5; legacy/docs/plans/PLAN-MULTI-AXIS-SEARCH-SAM2-SAM3-2026-09-23.md §2.5).

Neither SAM2, DINOv2 nor CLIP is loaded here. The segmentation result and the
two encoders are all injected, so what is under test is the part that decides
*what pixels a vector is allowed to be pooled from*: a garment box alone (the
box recipe, ``app/regions.py``'s ``index_clothing_batch``) may contain
background; the SAM2 recipe instead cuts the person's own accepted, uncontested
silhouette (skin and clothes alike) out of the background. The three refusal states
(no_evidence / ambiguous / failed) must stay distinguishable in
``artifact_status`` for the same reason ``test_scene_sam2_axis.py`` insists on
it — collapsing "there is no garment" into "the pass never ran" would hide a
broken encoder behind a permanently low coverage number.
"""
import json

import numpy as np
import pytest
from PIL import Image

from app import indexer, models, person_masks, pose, regions, sam2_seg, visual_model
from tests.conftest import (
    PRIMARY_MODEL, make_image, make_person_mask, make_segmentation,
    patch_sam2_segmenter as _patch_segmenter, seed_composition_person, unit_vec,
)

DIM = 8
CLIP_DIM = 64
VKEY = visual_model.DEFAULT_VISUAL_MODEL
THRESH = float(pose.config()["visibility_threshold"])
IMG_W, IMG_H = 400, 600

STANDING = dict(L_SH=(0.60, 0.30), R_SH=(0.40, 0.30),
                L_HIP=(0.58, 0.55), R_HIP=(0.42, 0.55),
                L_KN=(0.57, 0.80), R_KN=(0.43, 0.80))
# Shoulders + hips but no knees/ankles: `regions.body_boxes` then yields only
# "upper" (see `regions.body_boxes`'s `lower_end = knee or ankle` gate), which
# makes several tests below deterministic about which single crop was cut.
TORSO_ONLY = {k: v for k, v in STANDING.items() if not k.startswith(("L_KN", "R_KN"))}


def _kp(**overrides) -> np.ndarray:
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    for joint, (x, y) in overrides.items():
        kp[getattr(pose, joint)] = (x, y, 0.9)
    return kp


def _person(db, image_id, kp: np.ndarray, person_idx=0) -> int:
    """A pose instance with no NudeNet row: `garment.for_person` therefore
    falls back to the skeleton crop for every part, same as
    `test_clothing_axis.py`'s box-recipe tests."""
    return seed_composition_person(db, image_id, kp=kp, person_idx=person_idx)


def _cloth_sam2_image(db, tmp_path, name="person.jpg", size=(IMG_W, IMG_H),
                      pose_indexed=True) -> int:
    path = tmp_path / name
    Image.new("RGB", size, (40, 80, 160)).save(path)
    image_id = make_image(db, str(path), unit_vec(512, 0))
    if pose_indexed:
        db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _rows(db, image_id):
    return db.query("SELECT id, path FROM images WHERE id=?", (image_id,))


def _artifact(db, image_id):
    rows = db.query(
        "SELECT state, detail, error FROM artifact_status "
        "WHERE entity_type='image' AND entity_id=? AND artifact=?",
        (image_id, regions.CLOTHING_SAM2_ARTIFACT))
    return rows[0] if rows else None


def _person_mask(instance_id, owned, status=person_masks.STATUS_READY,
                 reason=None, mask=None) -> person_masks.PersonMask:
    return make_person_mask(
        instance_id, owned, status=status, reason=reason, mask=mask,
        box_px=(0, 0, IMG_W, IMG_H))


def _segmentation(person: person_masks.PersonMask) -> dict:
    """A `person_masks.segment_people` result carrying exactly one person.

    `union`/`contested` are not read by the clothing batch (only the scene
    axis wants them), so they are left blank here.
    """
    return make_segmentation((IMG_W, IMG_H), people=[person], status=person.status)


def _patch_encoders(monkeypatch, *, dino=True, clip=True):
    """Deterministic fakes for both encoders; either can be made to fail.

    Returns a dict the test can inspect afterwards: `captured["images"]` and
    `captured["masks"]` are exactly what `embed_masked_images` was called
    with, in the order the accepted crops were produced.
    """
    captured: dict = {}

    def fake_dino(images, masks, key=None):
        captured["images"] = list(images)
        captured["masks"] = list(masks)
        if not dino:
            raise RuntimeError("DINO exploded")
        return [unit_vec(DIM, 0) for _ in images]

    def fake_clip(model, images):
        if not clip:
            raise RuntimeError("CLIP exploded")
        return np.stack([unit_vec(CLIP_DIM, 0) for _ in images])

    monkeypatch.setattr(visual_model, "embed_masked_images", fake_dino)
    monkeypatch.setattr(models, "embed_images", fake_clip)
    return captured


# ---------- storage: mask-gated crops land only in the *_sam2 spaces ----------

def test_a_ready_silhouette_stores_one_person_vector_only_in_the_sam2_spaces(
        app_db, tmp_path, monkeypatch):
    """The box recipe's spaces (`cloth_upper_dino`, ...) must stay empty: a new
    recipe is a new space, never a silent rewrite of the old one (plan §3.3).
    Recipe v5 stores one `person` part, not upper/lower."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    owned = np.ones((IMG_H, IMG_W), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 1
    for family in ("dino", "clip", "color"):
        model = VKEY if family == "dino" else (PRIMARY_MODEL if family == "clip"
                                                else regions.COLOR_MODEL)
        assert regions.get_vector(
            regions.SCOPE_POSE_INSTANCE, instance_id,
            regions.cloth_space(regions.CLOTH_PERSON_PART, family, regions.RECIPE_SAM2),
            model) is not None
        for part in regions.CLOTH_PARTS:
            # box recipe untouched: never written by this batch at all
            assert regions.get_vector(
                regions.SCOPE_POSE_INSTANCE, instance_id,
                regions.cloth_space(part, family), model) is None
            # and no upper/lower vector leaks into the sam2 spaces either
            assert regions.get_vector(
                regions.SCOPE_POSE_INSTANCE, instance_id,
                regions.cloth_space(part, family, regions.RECIPE_SAM2), model) is None
    assert _artifact(db, image_id)["state"] == "ready"
    assert regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2) == []


def test_an_older_colour_recipe_is_automatically_requeued(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path, "old-recipe.jpg")
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    owned = np.ones((IMG_H, IMG_W), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch)
    regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)
    assert regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2) == []

    row = _artifact(db, image_id)
    detail = json.loads(row["detail"])
    detail["recipe"] = regions.CLOTH_SAM2_RECIPE_VERSION - 1
    db.execute(
        "UPDATE artifact_status SET detail=? WHERE entity_type='image' "
        "AND entity_id=? AND artifact=?",
        (json.dumps(detail), image_id, regions.CLOTHING_SAM2_ARTIFACT))

    assert [r["id"] for r in regions.pending_image_rows(
        regions.AXIS_CLOTHING_SAM2)] == [image_id]


# ---------- the mask is the owned silhouette, and the crop is its tight box ----------

def test_the_crop_is_the_tight_box_of_the_owned_silhouette(app_db, tmp_path, monkeypatch):
    """A silhouette occupying only a rectangle of the frame must yield a crop of
    exactly that rectangle, and the mask handed to the encoders must be all-True
    inside it: the crop is not "the frame, dimmed", it is "exactly the owned
    pixels", so background pixels outside the silhouette are not in the mask."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    owned = np.zeros((IMG_H, IMG_W), dtype=bool)
    owned[100:400, 50:200] = True          # 150 wide x 300 tall
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    captured = _patch_encoders(monkeypatch)

    regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert len(captured.get("images", [])) == 1, "one crop per person"
    crop, mask = captured["images"][0], captured["masks"][0]
    assert crop.size == (150, 300)
    assert np.asarray(mask, dtype=bool).shape == (300, 150)
    assert bool(np.asarray(mask, dtype=bool).all())


def test_a_non_rectangular_silhouette_reaches_every_encoder_as_a_mask(
        app_db, tmp_path, monkeypatch):
    """The point of the recipe: pixels inside the garment box but outside the
    person must be *excluded*, not just cropped around. A diagonal silhouette
    cannot be expressed by tightening the crop, so the mask handed to DINO
    must contain False cells and CLIP must see the neutral fill there."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    ys, xs = np.mgrid[0:IMG_H, 0:IMG_W]
    owned = xs * IMG_H < ys * IMG_W            # lower-left triangle of the frame
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    captured = _patch_encoders(monkeypatch)
    seen_by_clip: list = []
    monkeypatch.setattr(models, "embed_images",
                        lambda model, images: (seen_by_clip.extend(images),
                                               np.stack([unit_vec(CLIP_DIM, 0)
                                                         for _ in images]))[1])

    regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    mask = np.asarray(captured["masks"][0], dtype=bool)
    assert mask.any() and not mask.all()
    pixels = np.asarray(seen_by_clip[0].convert("RGB"))
    assert (pixels[~mask] == 127).all()          # background neutralised for CLIP
    # garment colour untouched (within JPEG noise of the fixture's solid fill)
    assert np.abs(pixels[mask].astype(int) - (40, 80, 160)).max() <= 4


def test_weighted_colour_histogram_reduces_but_does_not_delete_low_weight_pixels():
    pixels = np.empty((40, 40, 3), dtype=np.uint8)
    pixels[:, :20] = (210, 150, 120)       # low-weight half (e.g. hip expansion)
    pixels[:, 20:] = (10, 10, 120)         # navy garment half
    weights = np.ones((40, 40), dtype=np.float32)
    weights[:, :20] = regions.CLOTH_COLOR_EXPANDED_WEIGHT

    image = Image.fromarray(pixels)
    mixed = regions.color_histogram(image)
    softened = regions.color_histogram(image, weights)
    navy = regions.color_histogram(Image.new("RGB", (40, 40), (10, 10, 120)))

    assert float(softened @ navy) > float(mixed @ navy)
    assert weights[:, :20].sum() > 0       # soft weighting, never hard deletion


# ---------- silhouette_people: the recipe's cutting rule, without the DB ----------

def test_silhouette_people_yields_one_person_crop_the_size_of_the_owned_rectangle():
    owned = np.zeros((IMG_H, IMG_W), dtype=bool)
    owned[120:420, 60:230] = True          # 170 wide x 300 tall inside a larger frame
    rgb = Image.new("RGB", (IMG_W, IMG_H), (40, 80, 160))
    segmentation = _segmentation(_person_mask(5, owned))

    accepted, decisions = regions.silhouette_people(rgb, [{"id": 5}], segmentation)

    assert len(accepted) == 1
    instance_id, part, crop, mask = accepted[0]
    assert (instance_id, part) == (5, regions.CLOTH_PERSON_PART)
    assert part == "person"
    assert crop.size == (170, 300)
    assert mask.shape == (300, 170) and bool(mask.all())
    verdict = decisions[0]["parts"][0]
    assert verdict["part"] == "person" and verdict["state"] == "ready"
    assert verdict["pixels"] == 170 * 300
    assert verdict["crop_px"] == [60, 120, 230, 420]


def test_silhouette_people_refuses_a_rejected_silhouette_without_a_box_fallback():
    rgb = Image.new("RGB", (IMG_W, IMG_H), (40, 80, 160))
    rejected = _person_mask(5, owned=None, status=person_masks.STATUS_NO_EVIDENCE,
                            reason="mask_is_the_box")

    accepted, decisions = regions.silhouette_people(
        rgb, [{"id": 5}], _segmentation(rejected))

    assert accepted == []
    verdict = decisions[0]["parts"][0]
    assert verdict["part"] == "person"
    assert verdict["state"] == "no_evidence"
    assert verdict["reason"] == "silhouette_rejected"


# ---------- rejected / ambiguous silhouettes never fall back to the box ----------

def test_a_rejected_silhouette_is_no_evidence_not_a_box_fallback(app_db, tmp_path, monkeypatch):
    """The old box recipe would still crop here; this recipe must refuse
    outright rather than quietly widen back out to the detector's box."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**STANDING))
    person = _person_mask(instance_id, owned=None, status=person_masks.STATUS_NO_EVIDENCE,
                          reason="mask_is_the_box")
    _patch_segmenter(monkeypatch, _segmentation(person))
    _patch_encoders(monkeypatch)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0
    assert not db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_POSE_INSTANCE, instance_id))
    row = _artifact(db, image_id)
    assert row["state"] == "no_evidence"
    detail = json.loads(row["detail"])
    parts = detail["detail"]["people"][0]["parts"]
    assert {p["reason"] for p in parts} == {"silhouette_rejected"}
    assert regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2) == []


def test_an_ambiguous_silhouette_is_unattributable_not_no_evidence(app_db, tmp_path, monkeypatch):
    """Ambiguous means "a garment is there but cannot be attributed to this
    person" — a different, narrower claim than "no garment evidence"."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**STANDING))
    person = _person_mask(instance_id, owned=np.zeros((IMG_H, IMG_W), dtype=bool),
                          status=person_masks.STATUS_AMBIGUOUS, reason="fully_contested")
    _patch_segmenter(monkeypatch, _segmentation(person))
    _patch_encoders(monkeypatch)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0 and counts["ambiguous"] == 1
    row = _artifact(db, image_id)
    assert row["state"] == "ambiguous"
    assert json.loads(row["detail"])["reason"] == "unattributable_garments"
    assert regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2) == []


def test_too_few_owned_pixels_refuses_rather_than_encoding_a_sliver(app_db, tmp_path, monkeypatch):
    """A silhouette smaller than `CLOTH_SAM2_MIN_PIXELS` carries no detail —
    same floor the box recipe already applies via `MIN_CROP_SIDE`."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**STANDING))
    owned = np.zeros((IMG_H, IMG_W), dtype=bool)
    owned[200:208, 100:108] = True     # 64px, well under 576
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0
    row = _artifact(db, image_id)
    assert row["state"] == "no_evidence"
    parts = json.loads(row["detail"])["detail"]["people"][0]["parts"]
    assert [p["part"] for p in parts] == [regions.CLOTH_PERSON_PART]
    assert parts[0]["reason"] == "too_few_person_pixels"
    assert parts[0]["pixels"] < regions.CLOTH_SAM2_MIN_PIXELS


# ---------- segmentation and encoder failures are retried, never finished ----------

def test_a_segmentation_error_fails_the_image_and_leaves_it_pending(app_db, tmp_path, monkeypatch):
    """An error must never look finished — the scene axis already enforces the
    same rule (`test_scene_sam2_axis.py`), and it applies here identically."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    _person(db, image_id, _kp(**STANDING))
    _patch_segmenter(monkeypatch, {"status": person_masks.STATUS_ERROR,
                                   "reason": "RuntimeError: cuda oom"})
    _patch_encoders(monkeypatch)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0 and counts["errors"]
    assert _artifact(db, image_id)["state"] == "failed"
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2)] == [image_id]


def test_both_encoders_failing_stores_nothing_and_leaves_the_image_pending(
        app_db, tmp_path, monkeypatch):
    """A technical failure is not an answer (same rule as the box recipe's
    `test_both_encoders_failing_leaves_the_image_pending`): colour alone would
    rank on hue only, so nothing is stored and the image is retried."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    owned = np.ones((IMG_H, IMG_W), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch, dino=False, clip=False)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0
    assert not db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_POSE_INSTANCE, instance_id))
    assert _artifact(db, image_id)["state"] == "failed"
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2)] == [image_id]


def test_one_encoder_failing_still_stores_dino_and_colour(app_db, tmp_path, monkeypatch):
    """CLIP is one of three independent families; losing it must not also
    lose DINO and colour, which never depended on it."""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    owned = np.ones((IMG_H, IMG_W), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch, dino=True, clip=False)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 1
    person = regions.CLOTH_PERSON_PART
    assert regions.get_vector(
        regions.SCOPE_POSE_INSTANCE, instance_id,
        regions.cloth_space(person, "dino", regions.RECIPE_SAM2), VKEY) is not None
    assert regions.get_vector(
        regions.SCOPE_POSE_INSTANCE, instance_id,
        regions.cloth_space(person, "color", regions.RECIPE_SAM2), regions.COLOR_MODEL) is not None
    assert regions.get_vector(
        regions.SCOPE_POSE_INSTANCE, instance_id,
        regions.cloth_space(person, "clip", regions.RECIPE_SAM2), PRIMARY_MODEL) is None
    assert _artifact(db, image_id)["state"] == "ready"


# ---------- no people at all ----------

def test_an_image_with_no_pose_instances_is_no_evidence_not_retried(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    _patch_encoders(monkeypatch)

    counts = regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0
    row = _artifact(db, image_id)
    assert row["state"] == "no_evidence"
    assert json.loads(row["detail"])["reason"] == "no_people"
    assert regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2) == []


# ---------- the box recipe is a separate, untouched space ----------

def test_existing_box_recipe_vectors_are_untouched_by_the_sam2_batch(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    original = unit_vec(DIM, 3)
    regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                  regions.cloth_space("upper", "dino"), VKEY, original)
    owned = np.ones((IMG_H, IMG_W), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch)

    regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    kept = regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                              regions.cloth_space("upper", "dino"), VKEY)
    assert np.array_equal(kept, original)
    sam2_vec = regions.get_vector(
        regions.SCOPE_POSE_INSTANCE, instance_id,
        regions.cloth_space(regions.CLOTH_PERSON_PART, "dino", regions.RECIPE_SAM2), VKEY)
    assert sam2_vec is not None and not np.array_equal(sam2_vec, original)


# ---------- reporting ----------

def test_status_reports_optional_outcomes_and_refusals(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    instance_id = _person(db, image_id, _kp(**STANDING))
    person = _person_mask(instance_id, owned=None, status=person_masks.STATUS_NO_EVIDENCE,
                          reason="mask_is_the_box")
    _patch_segmenter(monkeypatch, _segmentation(person))
    _patch_encoders(monkeypatch)
    regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)

    space = regions.status()["spaces"][regions.AXIS_CLOTHING_SAM2]

    assert space["optional"] is True
    assert space["outcomes"].get("no_evidence") == 1
    assert space["refusals"].get("silhouette_rejected") == 1   # one "person" part


# ---------- scheduling ----------

def test_a_nudenet_reindex_reopens_the_sam2_clothing_axis(app_db, tmp_path):
    """衣著(SAM2 版)一樣讀 NudeNet 的框(`garment.for_person`),所以重跑
    NudeNet 之後這張圖必須回到待辦 —— 和 box 版衣著軸同一條規則
    (`test_clothing_axis.py::test_a_nudenet_reindex_requeues_the_axes_that_read_its_boxes`)。"""
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)
    regions.mark_indexed(regions.AXIS_CLOTHING_SAM2, [image_id])
    assert regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2) == []

    db.execute("UPDATE images SET nudenet_indexed_at=? WHERE id=?", (db.now(), image_id))

    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING_SAM2)] == [image_id]


# ---------- API: read-only GET ----------

def test_get_endpoint_never_segments_and_lists_stored_vectors(
        api_client, app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _cloth_sam2_image(db, tmp_path)

    pending_body = api_client.get(f"/api/regions/clothing-sam2/{image_id}").json()
    assert pending_body["state"] == "pending"
    assert pending_body["vectors"] == []

    instance_id = _person(db, image_id, _kp(**TORSO_ONLY))
    owned = np.ones((IMG_H, IMG_W), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(_person_mask(instance_id, owned)))
    _patch_encoders(monkeypatch)
    regions.index_clothing_sam2_batch(_rows(db, image_id), VKEY, PRIMARY_MODEL)

    def explode(*_a, **_k):
        raise AssertionError("the GET must not segment anything")
    monkeypatch.setattr(person_masks, "segment_people", explode)

    body = api_client.get(f"/api/regions/clothing-sam2/{image_id}").json()
    assert body["state"] == "ready"
    assert body["vectors"] == [{"instance_id": instance_id, "part": "person"}]


# ---------- API: opt-in backfill needs the download, but is not silently dropped ----------

def test_backfill_api_requires_weights_but_enqueues_sam2_axes_by_name(
        api_client, app_db, monkeypatch):
    """Regression guard for `indexer.start_regions_backfill`: it used to filter
    the requested axes against `ALL_AXES`, which silently turned "backfill
    scene_sam2 / clothing_sam2" into "nothing to do" (409) even when the axis
    was asked for explicitly. It must filter against `REQUESTABLE_AXES`."""
    axes = [regions.AXIS_SCENE_SAM2, regions.AXIS_CLOTHING_SAM2]
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: False)

    refused = api_client.post("/api/regions/backfill", json={"axes": axes})
    assert refused.status_code == 409

    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: True)
    ok = api_client.post("/api/regions/backfill", json={"axes": axes})
    assert ok.status_code == 200, ok.text
    job_id = ok.json()["job_id"]
    payload = json.loads(
        app_db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]["payload"])
    assert set(payload["axes"]) == set(axes)


def test_start_regions_backfill_filters_against_requestable_not_all_axes(app_db, monkeypatch):
    """Same guard as above, one layer down: `indexer.start_regions_backfill`
    itself, without going through the HTTP route."""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)

    job_id = indexer.start_regions_backfill([regions.AXIS_CLOTHING_SAM2])

    assert job_id is not None
    payload = json.loads(
        app_db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]["payload"])
    assert payload["axes"] == [regions.AXIS_CLOTHING_SAM2]


# ---------- the backfill job unloads SAM2 even when the batch raises ----------

class _IndexerContext:
    """Minimal `jobs.JobContext` stand-in — same shape `test_video_axes_eta.py`
    uses to drive indexer job bodies without a real JobRunner thread."""

    def __init__(self, payload):
        self.payload = payload

    def report_progress(self, progress):
        pass

    def checkpoint(self):
        return None


def test_unload_runs_even_when_the_sam2_batch_raises(app_db, tmp_path, monkeypatch):
    """SAM2 has no idle evictor of its own (indexer.py's own comment, plan
    §3.2); a job that dies partway through must still release it, or a failed
    run leaks ~460MB of VRAM until the app restarts."""
    db = app_db
    _cloth_sam2_image(db, tmp_path)     # one pending row, so the axis has work
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: True)
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(visual_model, "load_with_progress", lambda cb=None, key=None: {})
    calls = []
    monkeypatch.setattr(sam2_seg, "unload", lambda: calls.append(1))

    def boom(rows, dino_model, clip_model, device=None):
        raise RuntimeError("sam2 exploded")
    monkeypatch.setattr(regions, "index_clothing_sam2_batch", boom)

    context = _IndexerContext({"model": VKEY, "axes": [regions.AXIS_CLOTHING_SAM2]})
    with pytest.raises(RuntimeError):
        indexer.run_regions_backfill_job(context)

    assert calls == [1]


# ---------- migration ----------

def test_migration_27_gives_an_existing_library_the_sam2_clothing_mark(app_db):
    """`COLUMN_MIGRATIONS` only reaches an existing database through a
    numbered migration (the migration-12 trap `test_database_migrations.py`
    already documents; this is the same shape for v27's three new columns)."""
    app_db.execute("ALTER TABLE images DROP COLUMN cloth_sam2_indexed_at")
    app_db.execute("ALTER TABLE video_axis_scans DROP COLUMN state")
    app_db.execute("ALTER TABLE video_axis_scans DROP COLUMN detail")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 27")

    app_db.init_db()

    image_columns = {row["name"] for row in app_db.query("PRAGMA table_info(images)")}
    scan_columns = {row["name"] for row in app_db.query("PRAGMA table_info(video_axis_scans)")}
    assert "cloth_sam2_indexed_at" in image_columns
    assert {"state", "detail"} <= scan_columns
    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == app_db.CURRENT_SCHEMA_VERSION
