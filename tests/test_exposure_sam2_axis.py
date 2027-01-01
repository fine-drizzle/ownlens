"""SAM2 silhouette version of exposure: scores only torso and hips/legs,
sampling skin tone exclusively within the person's silhouette
(`coverage_vector_sam2` / `exposure_sam2_people` / `index_exposure_sam2_batch` in app/regions.py).

Neither SAM2 nor DINOv2 is loaded here — `person_masks.segment_people` is
monkeypatched exactly as `tests/test_clothing_sam2_axis.py` does, and this
axis needs no other model at all (`regions.DINO_FREE_AXES`).

What is under test:

1. The vector is 2 covered-ratios + 2 present-flags, never 4+4 — arms and
   lower legs are deliberately excluded from this version's judgement.
2. NudeNet still wins over skin when it has an opinion, even when there is no
   usable silhouette at all (`keep=None`) — a covered/exposed box is not a
   guess the missing silhouette should be able to veto.
3. With no silhouette and no NudeNet, a region is *absent*, never "bare" —
   the box recipe's skin fallback (`coverage_vector`) would have measured it
   from the raw keypoint box regardless; that is exactly the error this
   version exists to remove, so the restriction is tested against the box
   version directly on the same pixels.
4. The batch's ready/no_evidence/ambiguous/failed contract, retry rules and
   the delete-on-now-measures-nothing behaviour, mirroring
   `test_clothing_sam2_axis.py`'s shape for the exposure axis.
5. The recipe switch (`regions.set_recipe`) and the search wiring
   (`search.exposure_scores`), mirroring `test_region_recipes.py`.
6. The read-only inspection endpoint and the indexer wiring (DINOv2 stays
   off; only SAM2 is needed).
"""
import json

import numpy as np
import pytest
from PIL import Image as PILImage

from app import indexer, person_masks, regions, sam2_seg, search, visual_model
from tests.conftest import (
    make_image, make_person_mask, make_segmentation,
    patch_sam2_segmenter as _patch_segmenter, unit_vec,
)
from tests.test_clothing_axis import _kp, _person
from tests.test_exposure_axis import (
    BACKGROUND, FIGURE, GARMENT, SIZE, SKIN, THRESH, UPPER_BODY_ONLY,
    _figure_image, _ycc,
)

VKEY = visual_model.DEFAULT_VISUAL_MODEL


# ---------- fakes: mirror test_clothing_sam2_axis.py's shape ----------

def _person_mask(instance_id, owned, status=person_masks.STATUS_READY,
                 reason=None) -> person_masks.PersonMask:
    return make_person_mask(instance_id, owned, status=status, reason=reason,
                            box_px=(0, 0, SIZE, SIZE))


def _segmentation(people=None, status=person_masks.STATUS_READY) -> dict:
    return make_segmentation((SIZE, SIZE), people=people, status=status)


def _image(db, path) -> int:
    _figure_image().save(path)
    image_id = make_image(db, str(path), unit_vec(512, 0))
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _rows(db, image_id):
    return db.query("SELECT id, path FROM images WHERE id=?", (image_id,))


def _artifact(db, image_id):
    rows = db.query(
        "SELECT state, detail, error FROM artifact_status "
        "WHERE entity_type='image' AND entity_id=? AND artifact=?",
        (image_id, regions.EXPOSURE_SAM2_ARTIFACT))
    return rows[0] if rows else None


# ---------- the measurement: coverage_vector_sam2 ----------

def test_vector_shape_and_only_torso_hips_are_judged(app_db):
    """4 numbers, not 8 — and arms/lower-legs skin never moves them."""
    kp = _kp(**FIGURE)
    keep = np.ones((SIZE, SIZE), dtype=bool)
    base, verdicts = regions.coverage_vector_sam2(
        _ycc(_figure_image()), kp, THRESH, None, keep)

    assert base is not None and base.shape == (regions.COVER_DIM_SAM2,) == (4,)
    assert {v["part"] for v in verdicts} == set(regions.COVER_PARTS_SAM2)

    # Repainting arms and calves (lower legs — neither is in COVER_PARTS_SAM2)
    # must not change a single number.
    changed, _ = regions.coverage_vector_sam2(
        _ycc(_figure_image(arms=GARMENT, calves=GARMENT)), kp, THRESH, None, keep)
    np.testing.assert_array_equal(base, changed)


def test_nudenet_state_overrides_skin_even_without_a_silhouette(app_db):
    """A covered/exposed NudeNet box answers on its own — `keep=None` (no
    usable silhouette at all) must not veto it. The input is
    ``nudenet_coverage``'s covered share per part (exposure v2)."""
    kp = _kp(**FIGURE)
    ycc = _ycc(_figure_image())
    n = len(regions.COVER_PARTS_SAM2)
    upper_idx = regions.COVER_PARTS_SAM2.index("upper")

    covered, verdicts_c = regions.coverage_vector_sam2(
        ycc, kp, THRESH, {"breast": 1.0, "belly": 1.0}, None)
    assert covered is not None
    assert covered[upper_idx] == pytest.approx(1.0)
    assert covered[n + upper_idx] == 1.0
    upper_verdict = next(v for v in verdicts_c if v["part"] == "upper")
    assert upper_verdict["source"] == "nudenet"

    exposed, _ = regions.coverage_vector_sam2(
        ycc, kp, THRESH, {"breast": 0.0, "belly": 0.0}, None)
    assert exposed[upper_idx] == pytest.approx(0.0)

    # lower has no NudeNet opinion here and no silhouette either: absent.
    lower_verdict = next(v for v in verdicts_c if v["part"] == "lower")
    assert lower_verdict["source"] is None
    assert lower_verdict["reason"] == "no_usable_silhouette"


def test_no_silhouette_and_no_nudenet_leaves_both_regions_absent(app_db):
    kp = _kp(**FIGURE)
    vector, verdicts = regions.coverage_vector_sam2(
        _ycc(_figure_image()), kp, THRESH, None, None)

    assert vector is None
    assert {v["reason"] for v in verdicts} == {"no_usable_silhouette"}
    assert all(v["source"] is None for v in verdicts)


def test_the_silhouette_restriction_is_what_the_box_version_lacks(app_db):
    """Half of the torso sampling patch sits on skin, half on a non-skin
    backdrop. Restricted to the person's own silhouette (SAM2 recipe) it reads
    as bare; the box recipe has no silhouette to restrict to, samples the
    backdrop too, and reads meaningfully more "covered" on the exact same
    pixels. This is the one error the SAM2 recipe exists to remove."""
    boundary = SIZE // 2
    pixels = np.full((SIZE, SIZE, 3), BACKGROUND, dtype=np.uint8)
    pixels[:, :boundary] = SKIN
    ycc = np.asarray(PILImage.fromarray(pixels).convert("YCbCr"), dtype=np.uint8)

    # Shoulders/hips straddle the boundary (x=300); a face kept well inside
    # the skin half gives both versions the same personal skin reference.
    kp = _kp(L_SH=(0.60, 0.30), R_SH=(0.40, 0.30),
             L_HIP=(0.58, 0.55), R_HIP=(0.42, 0.55),
             NOSE=(0.30, 0.15), L_EYE=(0.32, 0.14), R_EYE=(0.28, 0.14))

    keep = np.zeros((SIZE, SIZE), dtype=bool)
    keep[:, :boundary] = True          # only the skin half is "this person"

    masked, _ = regions.coverage_vector_sam2(ycc, kp, THRESH, None, keep)
    upper_idx = regions.COVER_PARTS_SAM2.index("upper")
    assert masked[upper_idx] < 0.15                    # ~all-skin sample: bare

    unmasked = regions.coverage_vector(ycc, kp, THRESH, None)
    box_upper_idx = regions.COVER_PARTS.index("upper")
    assert unmasked[box_upper_idx] > 0.3                # backdrop reads as "covered"


# ---------- the indexing pass ----------

def test_a_ready_silhouette_stores_a_vector_and_marks_the_image(app_db, tmp_path,
                                                                monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")
    instance_id = _person(db, image_id, _kp(**FIGURE))
    owned = np.ones((SIZE, SIZE), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation([_person_mask(instance_id, owned)]))

    counts = regions.index_exposure_sam2_batch(_rows(db, image_id))

    assert counts["stored"] == 1
    vector = regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                                regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2)
    assert vector is not None and vector.shape == (regions.COVER_DIM_SAM2,)
    assert _artifact(db, image_id)["state"] == "ready"
    row = db.query("SELECT cover_sam2_indexed_at FROM images WHERE id=?", (image_id,))[0]
    assert row["cover_sam2_indexed_at"] is not None
    assert regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2) == []


def test_a_segmentation_error_fails_and_leaves_it_pending(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")
    _person(db, image_id, _kp(**FIGURE))
    _patch_segmenter(monkeypatch,
                     {"status": person_masks.STATUS_ERROR, "reason": "RuntimeError: cuda oom"})

    counts = regions.index_exposure_sam2_batch(_rows(db, image_id))

    assert counts["stored"] == 0 and counts["errors"]
    assert _artifact(db, image_id)["state"] == "failed"
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2)] == [image_id]


def test_an_ambiguous_silhouette_with_no_nudenet_is_ambiguous(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")
    instance_id = _person(db, image_id, _kp(**FIGURE))
    person = _person_mask(instance_id, owned=np.zeros((SIZE, SIZE), dtype=bool),
                          status=person_masks.STATUS_AMBIGUOUS, reason="fully_contested")
    _patch_segmenter(monkeypatch, _segmentation([person], status=person_masks.STATUS_AMBIGUOUS))

    counts = regions.index_exposure_sam2_batch(_rows(db, image_id))

    assert counts["stored"] == 0 and counts["ambiguous"] == 1
    row = _artifact(db, image_id)
    assert row["state"] == "ambiguous"
    assert json.loads(row["detail"])["reason"] == "unattributable_people"
    assert regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2) == []


def test_no_pose_instances_is_no_evidence_and_marked(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")

    counts = regions.index_exposure_sam2_batch(_rows(db, image_id))

    assert counts["stored"] == 0
    row = _artifact(db, image_id)
    assert row["state"] == "no_evidence"
    assert json.loads(row["detail"])["reason"] == "no_people"
    assert regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2) == []


def test_a_person_who_now_measures_nothing_loses_their_old_vector(app_db, tmp_path,
                                                                   monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")
    instance_id = _person(db, image_id, _kp(**FIGURE))
    owned = np.ones((SIZE, SIZE), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation([_person_mask(instance_id, owned)]))
    regions.index_exposure_sam2_batch(_rows(db, image_id))
    assert regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                              regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2) is not None

    rejected = _person_mask(instance_id, owned=None, status=person_masks.STATUS_NO_EVIDENCE,
                            reason="mask_is_the_box")
    _patch_segmenter(monkeypatch, _segmentation([rejected], status=person_masks.STATUS_NO_EVIDENCE))
    regions.index_exposure_sam2_batch(_rows(db, image_id))

    assert regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                              regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2) is None


def test_a_nudenet_reindex_reopens_the_exposure_sam2_axis(app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")
    instance_id = _person(db, image_id, _kp(**FIGURE))
    owned = np.ones((SIZE, SIZE), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation([_person_mask(instance_id, owned)]))
    regions.index_exposure_sam2_batch(_rows(db, image_id))
    assert regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2) == []

    db.execute("UPDATE images SET nudenet_indexed_at=? WHERE id=?",
              ("2099-01-01T00:00:00+00:00", image_id))

    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2)] == [image_id]


# ---------- recipe switch and search wiring ----------

def test_recipe_switch_gates_on_readiness_and_search_reads_the_sam2_space(app_db, tmp_path):
    db = app_db
    unready_id = _image(db, tmp_path / "unready.png")

    # Chosen before it is built: recorded, but queries stay on the box recipe.
    state = regions.set_recipe(regions.AXIS_EXPOSURE, regions.RECIPE_SAM2)
    assert state["selected"] == regions.RECIPE_SAM2
    assert state["effective"] == regions.RECIPE_BOX

    regions.mark_indexed(regions.AXIS_EXPOSURE_SAM2, [unready_id])
    assert regions.recipe_state(regions.AXIS_EXPOSURE)["effective"] == regions.RECIPE_SAM2

    query_id = _image(db, tmp_path / "q.png")
    query_instance = _person(db, query_id, _kp(**FIGURE))
    other_id = _image(db, tmp_path / "other.png")
    other_instance = _person(db, other_id, _kp(**FIGURE))
    decoy_id = _image(db, tmp_path / "decoy.png")
    decoy_instance = _person(db, decoy_id, _kp(**FIGURE))
    # Mark every eligible photo done on the sam2 axis: these tests store
    # vectors by hand, and without the marks the axis is legitimately
    # `unbuilt` and says so — not what this test is about.
    regions.mark_indexed(regions.AXIS_EXPOSURE_SAM2, [query_id, other_id, decoy_id])

    def _sam2_vec(ratios):
        return np.asarray(list(ratios) + [1.0, 1.0], dtype=np.float32)

    regions.store(regions.SCOPE_POSE_INSTANCE, query_instance, regions.COVER_SPACE_SAM2,
                 regions.COVER_MODEL_SAM2, _sam2_vec((0.9, 0.9)))
    regions.store(regions.SCOPE_POSE_INSTANCE, other_instance, regions.COVER_SPACE_SAM2,
                 regions.COVER_MODEL_SAM2, _sam2_vec((0.85, 0.9)))
    # A decoy only in the box space: invisible while the sam2 recipe is selected.
    box_vec = np.asarray([0.9, 0.9, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    regions.store(regions.SCOPE_POSE_INSTANCE, decoy_instance, regions.COVER_SPACE,
                 regions.COVER_MODEL, box_vec)
    search.invalidate_region_cache()

    scores, warning, meta = search.exposure_scores(query_id)

    assert warning is None
    assert ("image", other_id) in scores
    assert ("image", decoy_id) not in scores
    assert meta["recipe"] == "sam2"
    assert meta["parts"] == ["upper", "lower"]

    # Rollback to box must always succeed, readiness or not.
    state = regions.set_recipe(regions.AXIS_EXPOSURE, regions.RECIPE_BOX)
    assert state["selected"] == regions.RECIPE_BOX


# ---------- read-only inspection endpoint ----------

def test_get_endpoint_pending_then_stored_with_null_for_the_absent_region(
        api_client, app_db, tmp_path, monkeypatch):
    db = app_db
    image_id = _image(db, tmp_path / "p.png")

    pending = api_client.get(f"/api/regions/exposure-sam2/{image_id}").json()
    assert pending["state"] == "pending"
    assert pending["vectors"] == []

    # No knees/ankles: "lower" has no bone to walk, so its present flag is 0.
    instance_id = _person(db, image_id, _kp(**UPPER_BODY_ONLY))
    owned = np.ones((SIZE, SIZE), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation([_person_mask(instance_id, owned)]))
    regions.index_exposure_sam2_batch(_rows(db, image_id))

    def explode(*_a, **_k):
        raise AssertionError("the GET must not segment anything")
    monkeypatch.setattr(person_masks, "segment_people", explode)

    body = api_client.get(f"/api/regions/exposure-sam2/{image_id}").json()
    assert body["state"] == "ready"
    assert body["parts"] == ["upper", "lower"]
    assert len(body["vectors"]) == 1
    vector = body["vectors"][0]
    assert vector["instance_id"] == instance_id
    assert vector["covered"]["upper"] is not None
    assert vector["covered"]["lower"] is None


# ---------- indexer wiring: DINOv2 stays off ----------

class _IndexerContext:
    """Minimal `jobs.JobContext` stand-in, same shape as
    `test_clothing_sam2_axis.py`'s, to drive the job body without a real
    JobRunner thread."""

    def __init__(self, payload):
        self.payload = payload

    def report_progress(self, progress):
        pass

    def checkpoint(self):
        return None


def test_start_regions_backfill_returns_a_job_id_with_dinov2_off(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)

    job_id = indexer.start_regions_backfill([regions.AXIS_EXPOSURE_SAM2])

    assert job_id is not None
    payload = json.loads(
        app_db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]["payload"])
    assert payload["axes"] == [regions.AXIS_EXPOSURE_SAM2]


def test_the_job_body_never_loads_dinov2_for_an_exposure_sam2_only_run(
        app_db, tmp_path, monkeypatch):
    db = app_db
    _image(db, tmp_path / "p.png")          # one pending row, so the axis has work
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: True)
    monkeypatch.setattr(visual_model, "active_key", lambda: None)

    def boom(*a, **k):
        raise AssertionError("exposure_sam2 needs no DINOv2 weights")
    monkeypatch.setattr(visual_model, "load_with_progress", boom)

    def fake_batch(rows, device=None):
        return {"stored": 0, "no_coverage": len(rows), "ambiguous": 0, "reasons": {},
                "errors": []}
    monkeypatch.setattr(regions, "index_exposure_sam2_batch", fake_batch)
    released = []
    monkeypatch.setattr(sam2_seg, "unload", lambda: released.append(1))

    context = _IndexerContext({"model": None, "axes": [regions.AXIS_EXPOSURE_SAM2]})
    indexer.run_regions_backfill_job(context)

    assert released == [1]


# ---------- the blind-eval tool can run this axis under either recipe ----------

def test_eval_tool_runs_exposure_under_each_forced_recipe(app_db, tmp_path):
    """`tools/research/eval_multi_axis.py run_axis` forces the recipe regardless of the
    stored setting (still box here), and drops the query photo itself."""
    evaluation = pytest.importorskip(
        "tools.research.eval_multi_axis",
        reason="internal research tool tools/research/eval_multi_axis.py is not included in the public repo",
    )

    db = app_db
    ids = {name: _image(db, tmp_path / f"{name}.png") for name in ("q", "sam2", "box")}
    people = {name: _person(db, image_id, _kp(**FIGURE)) for name, image_id in ids.items()}
    regions.mark_indexed(regions.AXIS_EXPOSURE_SAM2, list(ids.values()))
    regions.mark_indexed(regions.AXIS_EXPOSURE, list(ids.values()))
    sam2_vec = np.asarray([0.9, 0.9, 1.0, 1.0], dtype=np.float32)
    box_vec = np.asarray([0.9, 0.9, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    for name in ("q", "sam2"):
        regions.store(regions.SCOPE_POSE_INSTANCE, people[name], regions.COVER_SPACE_SAM2,
                      regions.COVER_MODEL_SAM2, sam2_vec)
    for name in ("q", "box"):
        regions.store(regions.SCOPE_POSE_INSTANCE, people[name], regions.COVER_SPACE,
                      regions.COVER_MODEL, box_vec)
    search.invalidate_region_cache()
    item = {"kind": "photo", "id": ids["q"]}

    sam2_scores, _, sam2_meta = evaluation.run_axis("exposure", "sam2", item, False)
    box_scores, _, box_meta = evaluation.run_axis("exposure", "box", item, False)

    assert set(sam2_scores) == {("image", ids["sam2"])}
    assert set(box_scores) == {("image", ids["box"])}
    assert sam2_meta["recipe"] == "sam2" and box_meta["recipe"] == "box"
    assert regions.recipe_state(regions.AXIS_EXPOSURE)["selected"] == regions.RECIPE_BOX
