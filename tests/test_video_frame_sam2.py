"""The SAM2 video-frame axes: scene silhouette and clothing box ∧ silhouette,
both run from one already-decoded frame (`app/regions.py`'s
`_index_frame_sam2`, PLAN-MULTI-AXIS-SEARCH-SAM2-SAM3-2026-09-23 §4 P3).

Neither SAM2 nor DINOv2 is loaded here — same posture as
`tests/test_scene_sam2_axis.py` and `tests/test_clothing_sam2_axis.py`, whose
fakes this file reuses almost verbatim. What is new on the video side, and
therefore what these tests are actually about:

1. **One segmentation serves both frame axes.** The photo side segments once
   per axis because its two axes are separate batches over separate image
   lists; here the frame is already decoded in memory, so both axes must
   share the one `person_masks.segment_people` call.
2. **The outcome lives on `video_axis_scans`, not `artifact_status`** — a
   frame has no artifact row, so `mark_video_frame`'s `state`/`detail`
   columns are the only record of ready/no_evidence/ambiguous for a frame.
3. **The two SAM2 axes are opt-in by name** (`VIDEO_FRAME_SAM2_AXES`), never
   implied by the default `VIDEO_FRAME_AXES` the sampler and the box-recipe
   backfill use — so a plain call must never touch SAM2 at all.
"""
import json

import numpy as np
import pytest
from PIL import Image

from app import models, person_masks, regions, sam2_seg, visual_model
from tests.conftest import (
    PRIMARY_MODEL, make_person_mask as _person_mask, make_segmentation as _segmentation,
    make_video, patch_sam2_segmenter as _patch_segmenter, unit_vec,
)
from tests.test_clothing_axis import _kp
from tests.test_exposure_axis import FIGURE, _figure_image
from tests.test_video_frame_axes import BBOX, _insert_instance, _make_video

DIM = 8
CLIP_DIM = 64
VKEY = visual_model.DEFAULT_VISUAL_MODEL
# facebook/dinov2-small geometry (matches tests.test_scene_axis.GEOM).
GEOM = {"patch": 14, "grid": (16, 16), "do_resize": True, "shortest_edge": 256,
        "resize_hw": (None, None), "do_center_crop": True, "crop_hw": (224, 224),
        "pixel_hw": (224, 224)}
FRAME_SIZE = (64, 48)          # (width, height) — matches test_scene_sam2_axis.py


def _frame_image(size=FRAME_SIZE) -> Image.Image:
    return Image.new("RGB", size, (90, 120, 160))


def _patch_dino_frame(monkeypatch, count=1):
    """A DINOv2 forward pass with a distinguishable top half, so a coverage
    mask that excludes half the grid produces a non-degenerate vector."""
    tokens = np.zeros((count, 16, 16, DIM), dtype=np.float32)
    tokens[:, :, :, 0] = 1.0
    tokens[:, :8, :, 1] = 1.0
    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (np.zeros((len(images), DIM), np.float32),
                                  tokens[:len(images)], GEOM))


def _patch_clothing_encoders(monkeypatch, *, dino=True, clip=True):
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


def _scan(app_db, video_id, ts, axis):
    rows = app_db.query(
        "SELECT state, detail FROM video_axis_scans WHERE video_id=? AND ts=? AND axis=?",
        (video_id, ts, axis))
    return rows[0] if rows else None


# ---------- one segmentation, two axes ----------

def test_one_segmentation_call_serves_both_sam2_axes(app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    instance_id = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    owned = np.ones((600, 600), dtype=bool)
    calls = _patch_segmenter(monkeypatch, _segmentation(
        (600, 600), union=np.zeros((600, 600), dtype=bool),
        people=[_person_mask(instance_id, owned, box_px=(0, 0, 600, 600))]))
    _patch_dino_frame(monkeypatch)
    _patch_clothing_encoders(monkeypatch)

    regions.index_video_frame_axes(
        video_id, 1.0, _figure_image(), VKEY,
        axes=(regions.AXIS_SCENE_SAM2, regions.AXIS_CLOTHING_SAM2))

    assert len(calls) == 1


# ---------- scene: ready / no_evidence / deletes a stale vector ----------

def test_a_usable_union_stores_a_scene_sam2_frame_vector(app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    union = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0]), dtype=bool)
    union[:FRAME_SIZE[1] // 2, :] = True             # half the frame
    _patch_segmenter(monkeypatch, _segmentation(FRAME_SIZE, union=union))
    _patch_dino_frame(monkeypatch)

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _frame_image(), VKEY, axes=(regions.AXIS_SCENE_SAM2,))

    assert stored[regions.AXIS_SCENE_SAM2] == 1
    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE_SAM2,
                                    VKEY) is not None
    row = _scan(app_db, video_id, 1.0, regions.AXIS_SCENE_SAM2)
    assert row["state"] == "ready"
    detail = json.loads(row["detail"])
    assert detail["version"] == sam2_seg.MODEL_VERSION
    assert detail["foreground_fraction"] == pytest.approx(0.5, abs=0.02)


def test_a_frame_full_of_people_is_no_evidence_and_drops_a_stale_vector(
        app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    # A previous (box-recipe-shaped) SAM2 vector from an earlier pass.
    regions.store_frame(video_id, 1.0, regions.SCENE_SPACE_SAM2, VKEY,
                        unit_vec(DIM, 0))
    full = np.ones((FRAME_SIZE[1], FRAME_SIZE[0]), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(FRAME_SIZE, union=full))
    _patch_dino_frame(monkeypatch)

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _frame_image(), VKEY, axes=(regions.AXIS_SCENE_SAM2,))

    assert stored[regions.AXIS_SCENE_SAM2] == 0
    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE_SAM2,
                                    VKEY) is None
    row = _scan(app_db, video_id, 1.0, regions.AXIS_SCENE_SAM2)
    assert row["state"] == "no_evidence"
    assert json.loads(row["detail"])["reason"] == "people_fill_frame"


# ---------- segmentation error: nothing marked, nothing stored ----------

def test_a_segmentation_error_marks_neither_sam2_axis(app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    instance_id = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    _patch_segmenter(monkeypatch, _segmentation(
        FRAME_SIZE, status=person_masks.STATUS_ERROR, reason="RuntimeError: cuda oom"))
    _patch_dino_frame(monkeypatch)

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _frame_image(), VKEY,
        axes=(regions.AXIS_SCENE_SAM2, regions.AXIS_CLOTHING_SAM2))

    assert stored[regions.AXIS_SCENE_SAM2] == 0
    assert stored[regions.AXIS_CLOTHING_SAM2] == 0
    # Not marked at all: a later backfill must still see this frame as pending,
    # not "looked at and found nothing".
    assert _scan(app_db, video_id, 1.0, regions.AXIS_SCENE_SAM2) is None
    assert _scan(app_db, video_id, 1.0, regions.AXIS_CLOTHING_SAM2) is None
    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE_SAM2,
                                    VKEY) is None
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id))


# ---------- clothing: ready / rejected / no people ----------

def test_a_ready_silhouette_stores_clothing_sam2_vectors_for_the_frame(
        app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    instance_id = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    owned = np.ones((600, 600), dtype=bool)
    _patch_segmenter(monkeypatch, _segmentation(
        (600, 600), people=[_person_mask(instance_id, owned, box_px=(0, 0, 600, 600))]))
    _patch_clothing_encoders(monkeypatch)

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _figure_image(), VKEY, axes=(regions.AXIS_CLOTHING_SAM2,))

    assert stored[regions.AXIS_CLOTHING_SAM2] > 0
    for family, model in (("dino", VKEY), ("clip", PRIMARY_MODEL),
                          ("color", regions.COLOR_MODEL)):
        # recipe v5: one whole-person vector per family, no upper/lower split
        assert regions.get_vector(
            regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id,
            regions.cloth_space(regions.CLOTH_PERSON_PART, family, regions.RECIPE_SAM2),
            model) is not None
        for part in regions.CLOTH_PARTS:
            assert regions.get_vector(
                regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id,
                regions.cloth_space(part, family, regions.RECIPE_SAM2), model) is None
    row = _scan(app_db, video_id, 1.0, regions.AXIS_CLOTHING_SAM2)
    assert row["state"] == "ready"


def test_a_rejected_silhouette_is_no_evidence_with_no_vectors(
        app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    instance_id = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    person = _person_mask(instance_id, owned=None,
                          status=person_masks.STATUS_NO_EVIDENCE,
                          reason="mask_is_the_box", box_px=(0, 0, 600, 600))
    _patch_segmenter(monkeypatch, _segmentation((600, 600), people=[person]))
    _patch_clothing_encoders(monkeypatch)

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _figure_image(), VKEY, axes=(regions.AXIS_CLOTHING_SAM2,))

    assert stored[regions.AXIS_CLOTHING_SAM2] == 0
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id))
    row = _scan(app_db, video_id, 1.0, regions.AXIS_CLOTHING_SAM2)
    assert row["state"] == "no_evidence"


def test_a_frame_with_no_pose_instances_is_no_evidence(app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    _patch_segmenter(monkeypatch, _segmentation((600, 600)))
    _patch_clothing_encoders(monkeypatch)

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _figure_image(), VKEY, axes=(regions.AXIS_CLOTHING_SAM2,))

    assert stored[regions.AXIS_CLOTHING_SAM2] == 0
    row = _scan(app_db, video_id, 1.0, regions.AXIS_CLOTHING_SAM2)
    assert row["state"] == "no_evidence"


# ---------- the default axes never touch SAM2 ----------

def test_the_default_axes_never_call_segment_people(app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)

    def explode(*a, **k):
        raise AssertionError("the box-recipe pass must not segment anything")
    monkeypatch.setattr(person_masks, "segment_people", explode)
    _patch_dino_frame(monkeypatch)

    regions.index_video_frame_axes(video_id, 1.0, _frame_image(), VKEY)   # axes=None

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE,
                                    VKEY) is not None


# ---------- the box-recipe frame vector is untouched by a SAM2-only run ----------

def test_a_sam2_only_run_leaves_the_box_recipe_frame_vector_alone(
        app_db, tmp_path, monkeypatch):
    video_id = _make_video(app_db, tmp_path)
    box_vector = unit_vec(DIM, 3)
    regions.store_frame(video_id, 1.0, regions.SCENE_SPACE, VKEY, box_vector)
    union = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0]), dtype=bool)
    union[:FRAME_SIZE[1] // 2, :] = True
    _patch_segmenter(monkeypatch, _segmentation(FRAME_SIZE, union=union))
    _patch_dino_frame(monkeypatch)

    regions.index_video_frame_axes(
        video_id, 1.0, _frame_image(), VKEY, axes=(regions.AXIS_SCENE_SAM2,))

    kept = regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE, VKEY)
    assert kept is not None
    assert np.array_equal(kept, box_vector)
    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE_SAM2,
                                    VKEY) is not None


# ---------- reporting ----------

def test_video_frame_status_counts_sam2_scene_outcomes(app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    video_id = _make_video(app_db, tmp_path)
    regions.mark_video_frame(video_id, 1.0, regions.AXIS_SCENE_SAM2, state="ready",
                             detail={"version": sam2_seg.MODEL_VERSION})
    regions.mark_video_frame(video_id, 2.0, regions.AXIS_SCENE_SAM2, state="no_evidence",
                             detail={"reason": "people_fill_frame"})
    regions.mark_video_frame(video_id, 3.0, regions.AXIS_SCENE_SAM2, state="ready",
                             detail={"version": sam2_seg.MODEL_VERSION})

    status = regions.video_frame_status()

    outcomes = status["spaces"]["scene_sam2"]["outcomes"]
    assert outcomes == {"ready": 2, "no_evidence": 1}


def test_frame_silhouettes_from_an_older_segmenter_recipe_are_pending_again(
        app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    video_id = _make_video(app_db, tmp_path)
    regions.mark_video_frame(video_id, 1.0, regions.AXIS_EXPOSURE_SAM2, state="ready",
                             detail={"version": "sam2-old/r1"})
    regions.mark_video_frame(video_id, 2.0, regions.AXIS_EXPOSURE_SAM2, state="ready",
                             detail={"version": sam2_seg.MODEL_VERSION})
    regions.mark_video_frame(video_id, 3.0, regions.AXIS_EXPOSURE_SAM2, state="no_evidence",
                             detail={"reason": "no_people"})

    current = regions.frame_scan_current_sql(regions.AXIS_EXPOSURE_SAM2)
    standing = [r["ts"] for r in app_db.query(
        f"SELECT s.ts FROM video_axis_scans s WHERE s.video_id=? AND s.axis=? "
        f"AND {current} ORDER BY s.ts", (video_id, regions.AXIS_EXPOSURE_SAM2))]
    assert standing == [2.0, 3.0]


# ---------- API / job: refuses without weights, always releases SAM2 ----------

def test_video_backfill_api_refuses_sam2_axes_without_weights(api_client, app_db,
                                                               monkeypatch):
    app_db.set_setting("videos_enabled", "1")
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: False)

    response = api_client.post("/api/videos/axes/backfill",
                               json={"axes": [regions.AXIS_SCENE_SAM2]})

    assert response.status_code == 409
    assert "SAM2" in response.json()["detail"]


def test_the_backfill_job_releases_sam2_even_when_indexing_raises(app_db, monkeypatch):
    """`_run_video_axes_backfill_job` wraps the per-frame pass in
    try/finally so `sam2_seg.unload()` always runs when a SAM2 axis was
    requested — including when the per-frame pass itself blows up.

    Driving this through the real pending-frame loop would require an
    exception that survives `_run_video_axes_frames`'s own per-frame
    try/except (it deliberately swallows ordinary exceptions so one bad
    frame does not abort the whole backfill — see D-6 in
    tests/test_video_axes_backfill.py). The only exceptions that escape
    that loop are jobs.JobCancelled/JobShutdownRequested, so this test goes
    one level down and monkeypatches indexer._run_video_axes_frames itself
    to raise, driving indexer.run_video_axes_backfill_job directly with a
    minimal fake JobContext (payload/report_progress/checkpoint) rather than
    a real lease — the thing under test is the finally block, not the lease.
    """
    from app import indexer

    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: True)
    released = []
    monkeypatch.setattr(sam2_seg, "unload", lambda: released.append(1))

    def boom(*a, **k):
        raise RuntimeError("index blew up")
    monkeypatch.setattr(indexer, "_run_video_axes_frames", boom)

    from types import SimpleNamespace
    context = SimpleNamespace(
        payload={"model": VKEY, "axes": [regions.AXIS_SCENE_SAM2]},
        report_progress=lambda p: None, checkpoint=lambda: None)

    with pytest.raises(RuntimeError, match="index blew up"):
        indexer.run_video_axes_backfill_job(context)

    assert released == [1]
