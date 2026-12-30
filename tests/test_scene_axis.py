"""The scene axis: background-only similarity from masked patch tokens.

The DINOv2 checkpoint is never loaded here. What matters and is tested is the
part that is easy to get silently wrong: mapping a person box in *original
image* coordinates onto the patch grid the model actually saw (shortest-edge
resize + center crop), refusing to store a vector when people fill the frame,
and the ranking/backfill/API plumbing around the region_embeddings table.
"""
import json

import numpy as np
import pytest

from app import indexer, regions, search, visual_model
from tests.conftest import make_image, unit_vec

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL

# facebook/dinov2-small: resize shortest edge to 256, center crop 224, patch 14.
GEOM = {"patch": 14, "grid": (16, 16), "do_resize": True, "shortest_edge": 256,
        "resize_hw": (None, None), "do_center_crop": True, "crop_hw": (224, 224),
        "pixel_hw": (224, 224)}


def _scene_image(db, path, vector, bboxes=(), pose_indexed=True):
    """An image that is pose-indexed (so it is eligible for a scene vector)
    with its scene vector already stored."""
    image_id = make_image(db, path, unit_vec(512, 0))
    if pose_indexed:
        db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    for idx, box in enumerate(bboxes):
        db.execute(
            "INSERT INTO pose_instances(image_id, person_idx, bbox, kp2d, desc2d, "
            "desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?)",
            (image_id, idx, json.dumps(list(box)), b"", b"", b"", b"", 1.0))
    if vector is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY, vector)
    return image_id


# ---------- geometry ----------

def test_square_image_maps_box_straight_onto_the_grid():
    # A square image is resized to 256x256 then cropped to 224 — the crop keeps
    # the middle 87.5%, so a centered half-width box stays centered.
    mask = regions.foreground_mask([[0.25, 0.25, 0.75, 0.75]], GEOM, (1000, 1000))
    assert mask.any() and not mask.all()
    assert mask[8, 8]                      # image centre is inside the box
    assert not mask[0, 0] and not mask[15, 15]
    # symmetric box -> symmetric mask
    assert np.array_equal(mask, mask[::-1, :]) and np.array_equal(mask, mask[:, ::-1])


def test_center_crop_of_a_wide_image_drops_the_side_bands():
    """A 2:1 photo loses the left and right thirds to the center crop, so a
    person standing at the far left is not in the patch grid at all — masking
    must not smear them across the surviving cells."""
    mask = regions.foreground_mask([[0.0, 0.2, 0.08, 0.9]], GEOM, (2000, 1000))
    assert not mask.any()
    # …while a person in the middle is squarely inside the crop.
    mid = regions.foreground_mask([[0.45, 0.2, 0.55, 0.9]], GEOM, (2000, 1000))
    assert mid.any()
    assert mid[:, :4].sum() == 0 and mid[:, 12:].sum() == 0


def test_full_frame_box_marks_everything():
    mask = regions.foreground_mask([[0.0, 0.0, 1.0, 1.0]], GEOM, (800, 800))
    assert mask.all()


# ---------- pooling ----------

def test_scene_vector_pools_only_background_patches():
    patches = np.zeros((16, 16, 4), dtype=np.float32)
    patches[:, :, 0] = 1.0                      # background signal
    patches[4:12, 4:12, :] = 0.0
    patches[4:12, 4:12, 1] = 1.0                # a person block with its own signal
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, 4:12] = True

    vec = regions.scene_vector(patches, mask)
    assert vec is not None
    assert vec[0] == pytest.approx(1.0)         # pure background
    assert vec[1] == pytest.approx(0.0)         # the person contributed nothing
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)


def test_no_people_pools_the_whole_grid():
    patches = np.zeros((16, 16, 3), dtype=np.float32)
    patches[:, :, 2] = 2.0
    vec = regions.scene_vector(patches, np.zeros((16, 16), dtype=bool))
    assert vec is not None and vec[2] == pytest.approx(1.0)


def test_close_up_gets_no_scene_vector():
    """People filling the frame leave a few stray cells; a vector pooled from
    those is noise, so the image honestly has no scene."""
    patches = np.ones((16, 16, 3), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=bool)
    mask[:15, :] = True                          # 93.75% foreground
    assert regions.scene_vector(patches, mask) is None


# ---------- ranking ----------

def test_similar_region_ranks_by_scene_cosine(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    a = unit_vec(DIM, 0)
    near = a.copy(); near[1] = 0.05; near /= np.linalg.norm(near)
    far = unit_vec(DIM, 7)
    qid = _scene_image(db, "q.jpg", a)
    near_id = _scene_image(db, "near.jpg", near)
    far_id = _scene_image(db, "far.jpg", far)
    search.invalidate_embedding_cache()

    res = search.similar_region(qid, regions.SCENE_SPACE, limit=10)
    assert [it["id"] for it in res["items"]] == [near_id, far_id]
    assert res["items"][0]["explain"]["space"] == regions.SCENE_SPACE
    assert qid not in [it["id"] for it in res["items"]]


def test_similar_region_explains_a_missing_index(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    res = search.similar_region(1, regions.SCENE_SPACE, limit=10)
    assert res["total"] == 0 and "場景索引" in res["message"]

    _scene_image(db, "other.jpg", unit_vec(DIM, 0))
    ghost = _scene_image(db, "ghost.jpg", None)          # eligible but no vector
    search.invalidate_embedding_cache()
    # Indexing has not reached this image yet: genuinely pending, so the settings button applies.
    res = search.similar_region(ghost, regions.SCENE_SPACE, limit=10)
    assert res["total"] == 0 and "索引" in res["message"]
    # Already scanned and found no usable background — prompting the user to re-index would be misleading.
    db.execute("UPDATE images SET scene_indexed_at=? WHERE id=?", (db.now(), ghost))
    res = search.similar_region(ghost, regions.SCENE_SPACE, limit=10)
    assert res["total"] == 0 and "沒有場景向量" in res["message"]
    assert "還沒建索引" not in res["message"]


def test_similar_region_off_when_dino_disabled(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    res = search.similar_region(1, regions.SCENE_SPACE, limit=10)
    assert res["total"] == 0 and "關閉" in res["message"]


# ---------- eligibility & backfill ----------

def test_only_pose_indexed_images_are_eligible(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    scanned = _scene_image(db, "scanned.jpg", None)
    _scene_image(db, "unscanned.jpg", None, pose_indexed=False)
    done = _scene_image(db, "done.jpg", unit_vec(DIM, 0))
    regions.mark_indexed(regions.AXIS_SCENE, [done])

    pending = [r["id"] for r in regions.pending_image_rows(regions.AXIS_SCENE)]
    assert pending == [scanned]                 # not the unscanned one, not the done one
    assert regions.eligible_total() == 2
    assert regions.axis_done_count(regions.AXIS_SCENE) == 1
    assert regions.indexed_count(regions.SCENE_SPACE, VKEY) == 1
    assert done not in pending


def test_an_image_with_no_scene_still_counts_as_done(app_db, monkeypatch):
    """A close-up produces no vector, and that is an answer, not a failure: it
    must not be re-queued forever, and the coverage bar must be able to reach
    100% (the flaw the per-axis timestamp columns replaced)."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    closeup = _scene_image(db, "closeup.jpg", None)
    regions.mark_indexed(regions.AXIS_SCENE, [closeup])

    assert regions.pending_image_rows(regions.AXIS_SCENE) == []
    assert regions.axis_done_count(regions.AXIS_SCENE) == regions.eligible_total() == 1
    assert regions.indexed_count(regions.SCENE_SPACE, VKEY) == 0

    # re-running pose detection invalidates the mark and re-queues the image
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
               ("2999-01-01T00:00:00+00:00", closeup))
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_SCENE)] == [closeup]


def test_backfill_stores_masked_vectors(app_db, monkeypatch, tmp_path):
    db = app_db
    from PIL import Image as PILImage
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(visual_model, "load_with_progress", lambda cb=None, key=None: {})

    path = tmp_path / "photo.jpg"
    PILImage.new("RGB", (400, 400), (30, 60, 90)).save(path)
    image_id = _scene_image(db, str(path), None, bboxes=[[0.3, 0.3, 0.7, 0.7]])

    patches = np.zeros((1, 16, 16, 4), dtype=np.float32)
    patches[0, :, :, 0] = 1.0
    patches[0, 6:10, 6:10, :] = 0.0
    patches[0, 6:10, 6:10, 3] = 1.0             # the person cells carry axis 3
    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (np.zeros((1, 4), dtype=np.float32), patches, GEOM))

    stored, skipped, errors = regions.index_scene_batch(
        [{"id": image_id, "path": str(path)}], VKEY)
    assert (stored, skipped, errors) == (1, 0, [])
    vec = regions.get_vector(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY)
    assert vec is not None
    assert vec[0] == pytest.approx(1.0) and vec[3] == pytest.approx(0.0)


def test_backfill_job_is_opt_in_and_single_flight(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    _scene_image(db, "pending.jpg", None)
    job_id = indexer.start_regions_backfill()
    assert job_id is not None
    assert indexer.start_regions_backfill() is None      # already queued
    row = db.query("SELECT kind, payload FROM jobs WHERE id=?", (job_id,))[0]
    assert row["kind"] == "backfill_regions"
    assert json.loads(row["payload"])["axes"] == list(regions.DEFAULT_AXES)


def test_backfill_can_be_asked_for_one_axis(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    _scene_image(db, "pending.jpg", None)
    job_id = indexer.start_regions_backfill(axes=[regions.AXIS_SCENE, "nonsense"])
    row = db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]
    assert json.loads(row["payload"])["axes"] == [regions.AXIS_SCENE]


# ---------- API ----------

def test_api_routes_scene_similarity_and_status(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    a = unit_vec(DIM, 0)
    qid = _scene_image(db, "q.jpg", a)
    other = _scene_image(db, "other.jpg", unit_vec(DIM, 1))
    search.invalidate_embedding_cache()

    r = api_client.get(f"/api/similar/{qid}?space=scene")
    assert r.status_code == 200, r.text
    assert [it["id"] for it in r.json()["items"]] == [other]

    r = api_client.get("/api/regions/status")
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == VKEY
    scene = body["spaces"][regions.AXIS_SCENE]
    assert scene["vectors"] == 2 and scene["eligible"] == 2
    assert scene["indexed"] == 0 and scene["pending"] == 2   # marks not written yet
    regions.mark_indexed(regions.AXIS_SCENE, [qid, other])
    scene = api_client.get("/api/regions/status").json()["spaces"][regions.AXIS_SCENE]
    assert scene["indexed"] == 2 and scene["pending"] == 0
    assert regions.AXIS_CLOTHING in body["spaces"]


def test_api_backfill_conflicts_when_disabled(api_client, monkeypatch):
    """DINOv2 off blocks the axes that need it — and only those.

    Coverage measures pixels, so refusing it too would make a working axis look
    broken. Asking for "everything" therefore still starts a job; the response
    says which axes it actually covers, because doing less than was asked and
    saying nothing is the same lie as refusing outright.
    """
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    r = api_client.post("/api/regions/backfill", json={"axes": [regions.AXIS_SCENE]})
    assert r.status_code == 409

    r = api_client.post("/api/regions/backfill", json={})
    assert r.status_code == 200, r.text
    assert r.json()["axes"] == [regions.AXIS_EXPOSURE]


# ---------- patch coverage vs. axis thresholds (plan §2.4) ----------
#
# A 256x256 source needs no resize (shortest edge is already 256) and the
# centre crop then removes 16 pixels on each side, so original pixel
# (16 + x, 16 + y) is crop pixel (x, y) and DINO cell (r, c) is crop rows
# 14r..14r+14, columns 14c..14c+14. That makes it possible to build a mask
# covering an exact fraction of one cell.

def _square_mask(rows=None, cols=None):
    mask = np.zeros((256, 256), dtype=bool)
    if rows is not None and cols is not None:
        mask[rows, cols] = True
    return mask


def test_patch_coverage_reports_the_fraction_without_a_threshold():
    half = _square_mask(slice(16, 23), slice(16, 30))      # 7 of cell (0,0)'s 14 rows
    sliver = _square_mask(slice(16, 18), slice(16, 30))    # 2 of 14 rows = 0.143

    coverage = visual_model.patch_coverage(half, GEOM)
    thin = visual_model.patch_coverage(sliver, GEOM)

    assert coverage[0, 0] == pytest.approx(0.5, abs=0.01)
    assert thin[0, 0] == pytest.approx(2 / 14, abs=0.01)
    assert coverage.shape == (16, 16)
    assert coverage[1:, :].sum() == 0


def test_the_garment_threshold_lives_outside_the_geometry():
    """The 0.20 cut is a garment-axis rule, not a property of the grid.

    Keeping it in ``_mask_patch_weights`` and out of ``patch_coverage`` is what
    lets the background axis take a complement that is still arithmetically a
    complement.
    """
    sliver = _square_mask(slice(16, 18), slice(16, 30))    # 14% of cell [0, 0]
    sliver[30:44, 30:44] = True                             # solid cell [1, 1]

    assert visual_model.patch_coverage(sliver, GEOM)[0, 0] > 0
    assert visual_model._mask_patch_weights(sliver, GEOM)[0, 0] == 0.0


def test_background_weights_never_promote_a_partly_covered_cell_to_clean():
    """The bug this split exists to prevent.

    A cell 14% covered by a person is 86% background. Taking the complement of
    the *thresholded* foreground would call it 100% background instead, handing
    every outline sliver full voting power in the scene vector.
    """
    person = _square_mask(slice(16, 18), slice(16, 30))    # 14% of cell [0, 0]
    person[30:44, 30:44] = True                             # solid body cell [1, 1]

    honest = 1.0 - visual_model.patch_coverage(person, GEOM)
    poisoned = 1.0 - visual_model._mask_patch_weights(person, GEOM)

    assert honest[0, 0] == pytest.approx(1 - 2 / 14, abs=0.01)
    assert poisoned[0, 0] == 1.0
    assert honest[0, 0] < poisoned[0, 0]


def test_patch_coverage_handles_the_empty_and_full_extremes():
    assert visual_model.patch_coverage(_square_mask(), GEOM).sum() == 0
    full = visual_model.patch_coverage(
        np.ones((256, 256), dtype=bool), GEOM)
    assert np.allclose(full, 1.0)


# ---------- soft-coverage scene vector (plan §2.4) ----------

def _patch_grid(dim=8):
    """Distinct token per cell, so pooling weights are visible in the result."""
    grid = np.zeros((16, 16, dim), dtype=np.float32)
    grid[:, :, 0] = 1.0
    grid[:8, :, 1] = 1.0        # top half carries a second component
    return grid


def test_soft_scene_vector_weights_cells_by_their_background_share():
    patches = _patch_grid()
    coverage = np.zeros((16, 16), dtype=np.float32)
    coverage[:8, :] = 1.0       # people occupy the top half entirely

    vector, info = regions.scene_vector_from_coverage(patches, coverage)

    assert info["foreground_fraction"] == pytest.approx(0.5)
    assert info["reason"] is None
    # Every remaining cell is bottom-half, so the second component is gone.
    assert vector[1] == pytest.approx(0.0, abs=1e-6)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_a_partly_covered_cell_still_votes_in_proportion():
    patches = _patch_grid()
    half_covered = np.full((16, 16), 0.5, dtype=np.float32)
    uncovered = np.zeros((16, 16), dtype=np.float32)

    partial, _ = regions.scene_vector_from_coverage(patches, half_covered)
    clean, _ = regions.scene_vector_from_coverage(patches, uncovered)

    # Uniform coverage scales every weight equally, so direction is unchanged —
    # which is the point: the weighting is proportional, not a cut-off.
    assert np.allclose(partial, clean, atol=1e-6)


def test_foreground_is_measured_before_any_threshold():
    """Occupancy is judged on real coverage, not on what survived a cut.

    A grid where people cover 90% of every cell is a close-up and must produce
    no vector. Had small weights been zeroed first, the same grid would look
    like clean background everywhere.
    """
    patches = _patch_grid()
    coverage = np.full((16, 16), 0.9, dtype=np.float32)

    vector, info = regions.scene_vector_from_coverage(patches, coverage)

    assert vector is None
    assert info["reason"] == "people_fill_frame"
    assert info["foreground_fraction"] == pytest.approx(0.9)


def test_a_fully_covered_frame_reports_why_instead_of_returning_zeros():
    patches = _patch_grid()
    vector, info = regions.scene_vector_from_coverage(
        patches, np.ones((16, 16), dtype=np.float32))

    assert vector is None
    assert info["reason"] == "people_fill_frame"


def test_coverage_shape_mismatch_is_an_error_not_a_broadcast():
    with pytest.raises(ValueError):
        regions.scene_vector_from_coverage(
            _patch_grid(), np.zeros((8, 8), dtype=np.float32))


def test_the_silhouette_space_is_separate_from_the_box_space():
    """Mixing the two in one query would compare differently-built vectors."""
    assert regions.SCENE_SPACE_SAM2 != regions.SCENE_SPACE
