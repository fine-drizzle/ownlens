"""Front/back from NudeNet's body parts on top of the geometric view
(使用者 2026-10-04: 朝向 v2 搬進 app; pose.facing_evidence,
with_nudenet_facing, and the places that keep stored orientations in step)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

import app.nudenet as nn
import app.nudenet_index as ni
import app.pose as pose
from tests.conftest import (
    add_image_row as _add_image,
    add_pose_row as _add_pose,
    make_video,
    synth_kp2d,
    write_image_file as _write_image,
)
from tests.test_nudenet_index import CROP, _add_frame_pose, _fake_detector, _job_context, _mark_pose_indexed

INSIDE = [0.4, 0.4, 0.6, 0.6]
NO_FACE = np.zeros(pose.N_KEYPOINTS)
FACE = NO_FACE.copy()
FACE[[pose.NOSE, pose.L_EYE, pose.R_EYE]] = 0.9


def box(label: str, score: float) -> dict:
    return {"label": label, "score": score, "box": list(INSIDE)}


def geometry(orientation=pose.ORIENTATION_UNKNOWN, conf=0.0, head=pose.FACING_UNKNOWN, head_conf=0.0):
    return {"orientation": orientation, "orientation_confidence": conf,
            "orientation_reason": "geometry", "head_facing": head, "head_facing_confidence": head_conf}


def evidence(boxes=(), vis=NO_FACE, **geo):
    return pose.facing_evidence(geometry(**geo), vis, list(boxes))


# ---------------------------------------------------------------------------
# facing_evidence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["FEMALE_BREAST_COVERED", "FEMALE_BREAST_EXPOSED",
                                   "MALE_BREAST_EXPOSED", "FACE_FEMALE", "FACE_MALE",
                                   "BELLY_COVERED", "FEMALE_GENITALIA_EXPOSED"])
def test_front_parts_alone_are_positive(label):
    value, parts = evidence([box(label, 0.8)])
    assert value > 0 and len(parts) == 1


@pytest.mark.parametrize("label", ["BUTTOCKS_COVERED", "BUTTOCKS_EXPOSED", "ANUS_COVERED", "ANUS_EXPOSED"])
def test_back_parts_alone_are_negative(label):
    value, parts = evidence([box(label, 0.8)])
    assert value < 0 and len(parts) == 1


def test_breast_value_is_weight_times_score_through_tanh():
    value, parts = evidence([box("FEMALE_BREAST_COVERED", 0.8)])
    assert parts == [("breast", pytest.approx(1.6 * 0.8))]
    assert value == pytest.approx(math.tanh(1.6 * 0.8 / pose.FACING_SCALE))


def test_breast_and_buttocks_of_similar_score_nearly_cancel():
    breast = evidence([box("FEMALE_BREAST_COVERED", 0.8)])[0]
    buttocks = evidence([box("BUTTOCKS_EXPOSED", 0.8)])[0]
    both = evidence([box("FEMALE_BREAST_COVERED", 0.8), box("BUTTOCKS_EXPOSED", 0.8)])[0]
    assert abs(both) < min(abs(breast), abs(buttocks))
    assert abs(evidence([box("FEMALE_BREAST_COVERED", 0.6), box("BUTTOCKS_EXPOSED", 0.96)])[0]) < 0.01


def test_the_strongest_box_of_a_part_counts_once():
    _, parts = evidence([box("FEMALE_BREAST_COVERED", 0.5), box("FEMALE_BREAST_EXPOSED", 0.9),
                         box("FEMALE_BREAST_COVERED", 0.3)])
    assert parts == [("breast", pytest.approx(1.6 * 0.9))]


def test_the_geometric_view_counts_by_its_confidence():
    value, parts = evidence(orientation=pose.ORIENTATION_BACK, conf=0.9)
    assert parts == [("pose back", pytest.approx(-0.8 * 0.9))]
    assert value == pytest.approx(math.tanh(-0.8 * 0.9 / pose.FACING_SCALE))
    assert evidence(orientation=pose.ORIENTATION_THREE_QUARTER, conf=1.0)[1] == [
        ("pose three_quarter", pytest.approx(0.4))]


def test_a_side_view_is_zero_not_missing():
    value, parts = evidence(orientation=pose.ORIENTATION_SIDE, conf=0.9)
    assert value == 0.0 and len(parts) == 1


def test_head_direction_and_a_visible_face_add_up():
    away, _ = evidence(head=pose.FACING_AWAY, head_conf=0.8)
    toward, parts = evidence(head=pose.FACING_TOWARD, head_conf=0.8, vis=FACE)
    assert away < 0 < toward
    assert [name for name, _ in parts] == ["head toward", "face keypoints"]


def test_face_keypoints_need_nose_and_both_eyes():
    vis = FACE.copy()
    vis[pose.R_EYE] = 0.4
    assert np.isnan(evidence(vis=vis)[0])


def test_nothing_at_all_is_nan_with_no_parts():
    value, parts = evidence([box("FEET_EXPOSED", 0.9)])
    assert np.isnan(value) and parts == []


def test_parts_are_named_in_order_and_summed():
    value, parts = evidence([box("BUTTOCKS_EXPOSED", 0.4), box("FEMALE_BREAST_COVERED", 0.7),
                             box("FACE_FEMALE", 0.9)], vis=FACE,
                            orientation=pose.ORIENTATION_FRONT, conf=0.6,
                            head=pose.FACING_TOWARD, head_conf=0.7)
    assert [name for name, _ in parts] == ["breast", "face", "buttocks", "pose front",
                                           "head toward", "face keypoints"]
    assert value == pytest.approx(math.tanh(sum(v for _, v in parts) / pose.FACING_SCALE))


def test_the_score_stays_inside_minus_one_and_one():
    rng = np.random.default_rng(7)
    classes = [c for _, cs, _ in pose.FACING_NUDENET for c in cs]
    views = [pose.ORIENTATION_UNKNOWN, *pose.FACING_VIEW_SIGN]
    for _ in range(300):
        boxes = [box(classes[int(rng.integers(len(classes)))], float(rng.random()))
                 for _ in range(int(rng.integers(0, 12)))]
        value, parts = evidence(boxes, vis=FACE if rng.random() < 0.5 else NO_FACE,
                                orientation=views[int(rng.integers(len(views)))],
                                conf=float(rng.random()),
                                head=[pose.FACING_UNKNOWN, pose.FACING_TOWARD,
                                      pose.FACING_AWAY][int(rng.integers(3))],
                                head_conf=float(rng.random()))
        assert (-1.0 <= value <= 1.0) if parts else np.isnan(value)


# ---------------------------------------------------------------------------
# with_nudenet_facing
# ---------------------------------------------------------------------------

def test_without_a_body_part_box_the_geometry_stands():
    geo = geometry(pose.ORIENTATION_BACK, 0.7)
    assert pose.with_nudenet_facing(geo, FACE, None) is geo
    assert pose.with_nudenet_facing(geo, FACE, []) is geo
    assert pose.with_nudenet_facing(geo, FACE, [box("FACE_FEMALE", 0.95)]) is geo   # the head only


@pytest.mark.parametrize("geo_view,want", [(pose.ORIENTATION_BACK, pose.ORIENTATION_FRONT),
                                           (pose.ORIENTATION_BACK_THREE_QUARTER,
                                            pose.ORIENTATION_THREE_QUARTER)])
def test_a_breast_turns_a_back_view_around_keeping_the_yaw(geo_view, want):
    out = pose.with_nudenet_facing(geometry(geo_view, 0.6), NO_FACE, [box("FEMALE_BREAST_COVERED", 0.8)])
    score = math.tanh((1.6 * 0.8 + 0.8 * pose.FACING_VIEW_SIGN[geo_view] * 0.6) / pose.FACING_SCALE)
    assert out["orientation"] == want
    assert out["orientation_confidence"] == pytest.approx(abs(score))
    assert out["orientation_reason"].startswith("geometry; nudenet facing=+")


def test_buttocks_turn_a_weak_front_view_to_the_back():
    out = pose.with_nudenet_facing(geometry(pose.ORIENTATION_FRONT, 0.3), NO_FACE,
                                   [box("BUTTOCKS_EXPOSED", 0.9)])
    assert out["orientation"] == pose.ORIENTATION_BACK


def test_agreeing_evidence_keeps_the_view_and_raises_the_confidence():
    out = pose.with_nudenet_facing(geometry(pose.ORIENTATION_FRONT, 0.5), NO_FACE,
                                   [box("FEMALE_BREAST_EXPOSED", 0.9)])
    assert out["orientation"] == pose.ORIENTATION_FRONT
    assert out["orientation_confidence"] > 0.5


def test_weak_evidence_keeps_the_geometric_side():
    # breast and buttocks cancel; the sum is a hair negative, under FACING_MIN_SCORE
    out = pose.with_nudenet_facing(geometry(pose.ORIENTATION_THREE_QUARTER, 0.0), NO_FACE,
                                   [box("FEMALE_BREAST_COVERED", 0.6), box("BUTTOCKS_EXPOSED", 1.0)])
    assert out["orientation"] == pose.ORIENTATION_THREE_QUARTER
    assert out["orientation_confidence"] < pose.FACING_MIN_SCORE


def test_a_side_view_stays_a_side_view():
    geo = geometry(pose.ORIENTATION_SIDE, 0.8)
    assert pose.with_nudenet_facing(geo, NO_FACE, [box("FEMALE_BREAST_EXPOSED", 0.9)]) is geo


def test_unreadable_hips_get_a_side_when_the_evidence_is_clear():
    out = pose.with_nudenet_facing(geometry(), NO_FACE, [box("FEMALE_BREAST_EXPOSED", 0.9)])
    assert out["orientation"] == pose.ORIENTATION_FRONT
    out = pose.with_nudenet_facing(geometry(), NO_FACE, [box("ANUS_EXPOSED", 0.9)])
    assert out["orientation"] == pose.ORIENTATION_BACK
    weak = geometry()
    assert pose.with_nudenet_facing(weak, NO_FACE, [box("FEMALE_GENITALIA_COVERED", 0.3)]) is weak


def test_the_head_is_left_alone():
    geo = geometry(pose.ORIENTATION_BACK, 0.6, pose.FACING_AWAY, 0.7)
    out = pose.with_nudenet_facing(geo, NO_FACE, [box("FEMALE_BREAST_COVERED", 0.9)])
    assert (out["head_facing"], out["head_facing_confidence"]) == (pose.FACING_AWAY, 0.7)


# ---------------------------------------------------------------------------
# stored orientations follow the boxes
# ---------------------------------------------------------------------------

def _wide_back_person(app_db, tmp_path, name="a.png"):
    """A photo of someone seen square-on from the back (wide hips, facing away)."""
    image_id = _add_image(app_db, _write_image(tmp_path / name, size=(400, 400)))
    app_db.execute("UPDATE images SET width=400, height=400 WHERE id=?", (image_id,))
    pid = _add_pose(app_db, image_id, facing="away")
    kp, score = synth_kp2d("away")
    kp[pose.L_HIP], kp[pose.R_HIP] = [0.45, 0.60], [0.55, 0.60]
    kp[pose.L_KN], kp[pose.R_KN] = [0.45, 0.75], [0.55, 0.75]
    app_db.execute("UPDATE pose_instances SET kp2d=? WHERE id=?",
                   (np.column_stack((kp, score)).astype(np.float32).tobytes(), pid))
    return image_id, pid


def _orientation(app_db, table, pid):
    return app_db.query(f"SELECT orientation FROM {table} WHERE id=?", (pid,))[0]["orientation"]


def test_reclassify_reads_the_persons_nudenet_boxes(app_db, tmp_path):
    image_id, pid = _wide_back_person(app_db, tmp_path)
    pose.reclassify_stored_orientations()
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_BACK
    ni.store_person(ni.SCOPE_IMAGE, pid, image_id, None, CROP,
                    [box("FEMALE_BREAST_EXPOSED", 0.9)], None, ni.NudeNetSettings())
    assert pose.reclassify_stored_orientations()["photos"] == 1
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_FRONT


def test_reclassify_can_be_limited_to_some_people(app_db, tmp_path):
    a_img, a = _wide_back_person(app_db, tmp_path, "a.png")
    b_img, b = _wide_back_person(app_db, tmp_path, "b.png")
    pose.reclassify_stored_orientations()
    for image_id, pid in ((a_img, a), (b_img, b)):
        ni.store_person(ni.SCOPE_IMAGE, pid, image_id, None, CROP,
                        [box("FEMALE_BREAST_EXPOSED", 0.9)], None, ni.NudeNetSettings())
    assert pose.reclassify_stored_orientations(photos=[a], frames=[]) == {
        "photos": 1, "frames": 0, "frames_skipped": 0}
    assert _orientation(app_db, "pose_instances", a) == pose.ORIENTATION_FRONT
    assert _orientation(app_db, "pose_instances", b) == pose.ORIENTATION_BACK
    assert pose.reclassify_stored_orientations(photos=[], frames=[]) == {
        "photos": 0, "frames": 0, "frames_skipped": 0}


def test_the_nudenet_job_updates_front_and_back_of_photos_and_frames(app_db, tmp_path, monkeypatch):
    _fake_detector(monkeypatch, boxes_for=lambda image: [
        {"label": "FEMALE_BREAST_EXPOSED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]}])
    import app.video as video_mod
    monkeypatch.setattr(video_mod, "extract_frame_at", lambda path, ts, max_side: Image.new("RGB", (400, 400)))
    image_id, pid = _wide_back_person(app_db, tmp_path)
    _mark_pose_indexed(app_db, image_id)
    vid = make_video(app_db, str(tmp_path / "v.mp4"))
    fid = _add_frame_pose(app_db, vid, 2.5)
    app_db.execute("UPDATE video_pose_instances SET orientation='back', orientation_confidence=0.9 "
                   "WHERE id=?", (fid,))
    pose.db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 400)).save(pose.db.VIDEO_THUMB_DIR / f"{vid}_2500.jpg")
    pose.reclassify_stored_orientations(photos=[pid], frames=[])
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_BACK

    ni.run_index_job(_job_context({}))
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_FRONT
    assert _orientation(app_db, "video_pose_instances", fid) in (
        pose.ORIENTATION_FRONT, pose.ORIENTATION_THREE_QUARTER)


def test_a_rule_change_that_drops_the_box_gives_the_geometry_back(app_db, tmp_path):
    image_id, pid = _wide_back_person(app_db, tmp_path)
    ni.store_person(ni.SCOPE_IMAGE, pid, image_id, None, CROP,
                    [box("FEMALE_BREAST_EXPOSED", 0.85)], None, ni.NudeNetSettings())
    pose.reclassify_stored_orientations()
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_FRONT
    rules = ni.NudeNetSettings(min_score=0.9)
    ni.save_settings(ni.IndexSettings(rules=rules))
    assert ni.rederive(rules) == 1
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_BACK


def test_a_failed_nudenet_run_is_no_evidence(app_db, tmp_path):
    image_id, pid = _wide_back_person(app_db, tmp_path)
    ni.store_person(ni.SCOPE_IMAGE, pid, image_id, None, CROP, None, "detect: boom", ni.NudeNetSettings())
    pose.reclassify_stored_orientations()
    assert _orientation(app_db, "pose_instances", pid) == pose.ORIENTATION_BACK
