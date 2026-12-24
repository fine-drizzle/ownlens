"""The video-frame NudeNet staleness fix (使用者 2026-09-24; `app/regions.py`'s
`frame_scan_current_sql`).

Four axes read NudeNet's boxes for their frame-side measurement
(`NUDENET_FED_AXES`: exposure, clothing, clothing_sam2, exposure_sam2). The
photo side already re-queues an image when its `nudenet_indexed_at` outruns
the axis's own mark (`_stale_sql`, exercised in the other axis test files);
this file is the frame counterpart, where progress lives on a
`video_axis_scans` row instead of a column, so the same rule has to be
expressed as "is there a newer `nudenet` scan row for this exact frame" —
`frame_scan_current_sql`. Every reader of frame progress
(`pending_video_frames`, `video_axis_done_count`, `video_frame_axis_done`,
`video_frame_outcomes`, and `recipe_readiness` via `_frames_pending`) goes
through that one predicate, so they cannot disagree with each other.

Scene axes (`scene`, `scene_sam2`) read no NudeNet box and must never be
reopened by it, however recent the NudeNet scan.

No model is loaded here except in the one test that drives
`index_video_frame_axes` end to end, where `person_masks.segment_people` is
faked the same way `tests/test_video_frame_sam2.py` fakes it.
"""
import json

import numpy as np
import pytest

from app import person_masks, regions, sam2_seg
from tests.conftest import PRIMARY_MODEL, make_video_frame, unit_vec
from tests.test_clothing_axis import _kp
from tests.test_exposure_axis import FIGURE, SIZE, _figure_image
from tests.test_video_frame_axes import BBOX, _insert_instance, _make_video

NUDENET_FED = (regions.AXIS_EXPOSURE, regions.AXIS_CLOTHING,
              regions.AXIS_CLOTHING_SAM2, regions.AXIS_EXPOSURE_SAM2)
SCENE_AXES = (regions.AXIS_SCENE, regions.AXIS_SCENE_SAM2)

T1 = "2026-01-01T00:00:00+00:00"
T2 = "2026-01-02T00:00:00+00:00"


def _insert_scan(db, video_id, ts, axis, scanned_at, state="ready"):
    db.execute(
        "INSERT OR REPLACE INTO video_axis_scans(video_id, ts, axis, scanned_at, state, detail) "
        "VALUES (?,?,?,?,?,?)",
        (int(video_id), float(ts), axis, scanned_at, state, None))


def _scan(db, video_id, ts, axis):
    rows = db.query(
        "SELECT state, detail FROM video_axis_scans WHERE video_id=? AND ts=? AND axis=?",
        (video_id, ts, axis))
    return rows[0] if rows else None


# ---------- NudeNet-fed axes: a newer nudenet scan reopens the frame ----------

@pytest.mark.parametrize("axis", NUDENET_FED)
def test_a_newer_nudenet_scan_reopens_the_frame(app_db, tmp_path, axis):
    db = app_db
    video_id = _make_video(db, tmp_path)
    make_video_frame(db, video_id, 1.0, unit_vec(4, 0))
    _insert_scan(db, video_id, 1.0, axis, T1, state="ready")
    _insert_scan(db, video_id, 1.0, "nudenet", T2)          # newer than the axis's own scan

    pending = regions.pending_video_frames(axis, PRIMARY_MODEL)
    assert [(int(r["video_id"]), float(r["ts"])) for r in pending] == [(video_id, 1.0)]
    assert regions.video_axis_done_count(axis) == 0
    assert regions.video_frame_axis_done(axis, video_id, 1.0) is False
    assert regions.video_frame_outcomes(axis) == {}


@pytest.mark.parametrize("axis", NUDENET_FED)
def test_an_axis_scan_newer_than_nudenet_is_done(app_db, tmp_path, axis):
    db = app_db
    video_id = _make_video(db, tmp_path)
    make_video_frame(db, video_id, 1.0, unit_vec(4, 0))
    _insert_scan(db, video_id, 1.0, "nudenet", T1)
    _insert_scan(db, video_id, 1.0, axis, T2, state="ready")  # newer than nudenet

    assert regions.pending_video_frames(axis, PRIMARY_MODEL) == []
    assert regions.video_axis_done_count(axis) == 1
    assert regions.video_frame_axis_done(axis, video_id, 1.0) is True
    assert regions.video_frame_outcomes(axis) == {"ready": 1}


@pytest.mark.parametrize("axis", NUDENET_FED)
def test_no_nudenet_scan_at_all_is_simply_done_once_scanned(app_db, tmp_path, axis):
    db = app_db
    video_id = _make_video(db, tmp_path)
    make_video_frame(db, video_id, 1.0, unit_vec(4, 0))
    _insert_scan(db, video_id, 1.0, axis, T1, state="ready")

    assert regions.pending_video_frames(axis, PRIMARY_MODEL) == []
    assert regions.video_axis_done_count(axis) == 1
    assert regions.video_frame_axis_done(axis, video_id, 1.0) is True
    assert regions.video_frame_outcomes(axis) == {"ready": 1}


def test_an_older_clothing_sam2_recipe_reopens_the_frame(app_db, tmp_path):
    db = app_db
    video_id = _make_video(db, tmp_path)
    make_video_frame(db, video_id, 1.0, unit_vec(4, 0))
    _insert_scan(db, video_id, 1.0, regions.AXIS_CLOTHING_SAM2, T1)
    db.execute(
        "UPDATE video_axis_scans SET detail=? WHERE video_id=? AND ts=? AND axis=?",
        (json.dumps({"recipe": regions.CLOTH_SAM2_RECIPE_VERSION - 1}),
         video_id, 1.0, regions.AXIS_CLOTHING_SAM2))

    assert [(r["video_id"], r["ts"]) for r in regions.pending_video_frames(
        regions.AXIS_CLOTHING_SAM2, PRIMARY_MODEL)] == [(video_id, 1.0)]

    db.execute(
        "UPDATE video_axis_scans SET detail=? WHERE video_id=? AND ts=? AND axis=?",
        (json.dumps({"recipe": regions.CLOTH_SAM2_RECIPE_VERSION}),
         video_id, 1.0, regions.AXIS_CLOTHING_SAM2))
    assert regions.pending_video_frames(
        regions.AXIS_CLOTHING_SAM2, PRIMARY_MODEL) == []


# ---------- scene axes read no NudeNet box: never superseded by it ----------

@pytest.mark.parametrize("axis", SCENE_AXES)
def test_scene_axes_are_never_superseded_by_a_newer_nudenet_scan(app_db, tmp_path, axis):
    db = app_db
    video_id = _make_video(db, tmp_path)
    make_video_frame(db, video_id, 1.0, unit_vec(4, 0))
    _insert_scan(db, video_id, 1.0, axis, T1, state="ready")
    _insert_scan(db, video_id, 1.0, "nudenet", T2)          # later, but irrelevant to scene

    assert regions.pending_video_frames(axis, PRIMARY_MODEL) == []
    assert regions.video_axis_done_count(axis) == 1
    assert regions.video_frame_axis_done(axis, video_id, 1.0) is True
    assert regions.video_frame_outcomes(axis) == {"ready": 1}


# ---------- recipe_readiness counts a superseded exposure_sam2 frame ----------

def test_recipe_readiness_counts_a_superseded_exposure_sam2_frame(app_db, tmp_path):
    db = app_db
    video_id = _make_video(db, tmp_path)
    make_video_frame(db, video_id, 1.0, unit_vec(4, 0))
    _insert_scan(db, video_id, 1.0, regions.AXIS_EXPOSURE_SAM2, T1, state="ready")
    _insert_scan(db, video_id, 1.0, "nudenet", T2)

    readiness = regions.recipe_readiness(regions.AXIS_EXPOSURE)

    assert readiness["frames_pending"] == 1
    assert readiness["frames_ready"] is False


# ---------- index_video_frame_axes: exposure_sam2 alone, no DINO at all ----------

def _frame_segmentation(people):
    blank = np.zeros((SIZE, SIZE), dtype=bool)
    return {"people": people, "union": blank, "union_sources": ["mask"], "contested": blank,
            "status": person_masks.STATUS_READY, "version": sam2_seg.MODEL_VERSION,
            "device": "cpu", "seconds": 0.01}


def _frame_person_mask(instance_id, owned) -> person_masks.PersonMask:
    return person_masks.PersonMask(
        index=0, instance_id=instance_id, box_px=(0, 0, SIZE, SIZE),
        status=person_masks.STATUS_READY, mask=owned, owned=owned,
        scores={"sam_score": 0.9, "kp_coverage": 0.8})


def test_index_video_frame_axes_exposure_sam2_only_needs_no_dino(app_db, tmp_path,
                                                                  monkeypatch):
    db = app_db
    video_id = _make_video(db, tmp_path)
    instance_id = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    owned = np.ones((SIZE, SIZE), dtype=bool)
    monkeypatch.setattr(
        person_masks, "segment_people",
        lambda image, people, **kw: _frame_segmentation([_frame_person_mask(instance_id, owned)]))

    stored = regions.index_video_frame_axes(
        video_id, 1.0, _figure_image(), None, axes=(regions.AXIS_EXPOSURE_SAM2,))

    assert stored[regions.AXIS_EXPOSURE_SAM2] == 1
    assert regions.get_vector(regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id,
                              regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2) is not None
    row = _scan(db, video_id, 1.0, regions.AXIS_EXPOSURE_SAM2)
    assert row is not None and row["state"] is not None
