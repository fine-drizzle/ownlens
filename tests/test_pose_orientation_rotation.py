"""Front/back read across the body's own up direction (使用者 2026-10-04 #949:
lying face down with the buttocks at the top of the frame came out as facing
the camera), and re-deriving stored orientations from the stored keypoints."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import app.pose as pose
from tests.conftest import insert_pose_instance, make_image, make_video, synth_kp2d

TH = 0.45      # pose.config()["visibility_threshold"] default


def rotated(kp: np.ndarray, degrees: float, center=(0.5, 0.5)) -> np.ndarray:
    """The pose turned within the picture (aspect 1)."""
    t = np.radians(degrees)
    r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (kp - center) @ r.T + center


def classify(kp, score, aspect=1.0):
    return pose.classify_orientation(score, kp2d=kp, aspect=aspect)


# ---------------------------------------------------------------------------
# _body_across
# ---------------------------------------------------------------------------

def test_body_across_upright_is_the_frame_x_axis():
    kp, score = synth_kp2d()
    across, tilt = pose._body_across(kp, score, TH)
    assert across == pytest.approx([1.0, 0.0])
    assert tilt == pytest.approx(0.0)


@pytest.mark.parametrize("degrees,want", [(180, [-1.0, 0.0]), (90, [0.0, 1.0]), (-90, [0.0, -1.0])])
def test_body_across_turns_with_the_body(degrees, want):
    kp, score = synth_kp2d()
    across, tilt = pose._body_across(rotated(kp, degrees), score, TH)
    assert across == pytest.approx(want, abs=1e-9)
    assert abs(tilt) == pytest.approx(abs(degrees))


def test_body_across_keeps_x_when_the_torso_points_at_the_camera():
    kp, score = synth_kp2d()
    kp[pose.NECK] = [0.5, 0.58]          # torso 0.02, shoulders 0.10 apart
    assert pose._body_across(kp, score, TH)[0] is pose._X_AXIS


@pytest.mark.parametrize("joint", [pose.NECK, pose.HIP_C])
def test_body_across_keeps_x_when_neck_or_hip_centre_is_unsure(joint):
    kp, score = synth_kp2d()
    kp = rotated(kp, 180)
    score[joint] = 0.2
    assert pose._body_across(kp, score, TH)[0] is pose._X_AXIS


# ---------------------------------------------------------------------------
# classify_orientation on turned bodies
# ---------------------------------------------------------------------------

def wide_hips(kp: np.ndarray) -> np.ndarray:
    """synth_kp2d's hips are narrow (a 3/4 view); these are square-on (front / back)."""
    kp = kp.copy()
    sign = 1.0 if kp[pose.L_HIP][0] > 0.5 else -1.0
    kp[pose.L_HIP], kp[pose.R_HIP] = [0.5 + sign * 0.05, 0.60], [0.5 - sign * 0.05, 0.60]
    kp[pose.L_KN], kp[pose.R_KN] = [0.5 + sign * 0.05, 0.75], [0.5 - sign * 0.05, 0.75]
    return kp


@pytest.mark.parametrize("degrees", [0, 30, 90, 150, 180, -90, -135])
@pytest.mark.parametrize("facing,orientation,head", [
    ("toward", pose.ORIENTATION_FRONT, pose.FACING_TOWARD),
    ("away", pose.ORIENTATION_BACK, pose.FACING_AWAY)])
def test_turning_the_picture_never_turns_the_person_around(degrees, facing, orientation, head):
    kp, score = synth_kp2d(facing)
    result = classify(rotated(wide_hips(kp), degrees), score)
    assert result["orientation"] == orientation
    assert result["head_facing"] == head


def test_upside_down_back_view_is_back_not_front():
    """#949: the plain x-order rule reads this as facing the camera."""
    kp, score = synth_kp2d("away")
    upside_down = rotated(wide_hips(kp), 180)
    assert upside_down[pose.L_HIP][0] > upside_down[pose.R_HIP][0]     # what fooled the old rule
    assert classify(upside_down, score)["orientation"] == pose.ORIENTATION_BACK


@pytest.mark.parametrize("square,bin_", [(False, pose.ORIENTATION_THREE_QUARTER),
                                         (True, pose.ORIENTATION_FRONT)])
def test_the_yaw_bin_survives_rotation(square, bin_):
    kp, score = synth_kp2d()
    kp = wide_hips(kp) if square else kp
    assert classify(kp, score)["orientation"] == bin_
    for degrees in (180, 90, -60):
        assert classify(rotated(kp, degrees), score)["orientation"] == bin_


def test_a_tilted_body_says_so_in_the_reason():
    kp, score = synth_kp2d()
    assert "body tilted" not in classify(kp, score)["orientation_reason"]
    assert "body tilted 180°" in classify(rotated(kp, 180), score)["orientation_reason"]


# ---------------------------------------------------------------------------
# reclassify_stored_orientations / ensure_orientation_rules
# ---------------------------------------------------------------------------

def _kp2d_blob(kp, score) -> bytes:
    return np.concatenate([kp, score[:, None]], axis=1).astype(np.float32).tobytes()


def _photo_person(app_db, kp, score, *, orientation, head, path="a.jpg"):
    image_id = make_image(app_db, path, np.ones(4))          # 10 x 10: aspect 1
    pid = insert_pose_instance(app_db, image_id, orientation=orientation, confidence=0.5,
                               head_facing=head, head_confidence=0.5)
    app_db.execute("UPDATE pose_instances SET kp2d=? WHERE id=?", (_kp2d_blob(kp, score), pid))
    return image_id, pid


def _frame_person(app_db, video_id, ts, kp, score, *, orientation, head, thumb=True):
    if thumb:
        pose.db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 20)).save(pose.db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg")
    blank = np.zeros(4, dtype=np.float32).tobytes()
    return app_db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, desc2d_mirror, "
        "conf2d, quality2d, orientation, orientation_confidence, head_facing, head_facing_confidence) "
        "VALUES (?,?,0,?,?,?,?,0.8,?,0.5,?,0.5)",
        (video_id, ts, _kp2d_blob(kp, score), blank, blank, blank, orientation, head))


def _stored(app_db, table, pid):
    return dict(app_db.query(f"SELECT orientation, head_facing, orientation_reason FROM {table} "
                             f"WHERE id=?", (pid,))[0])


def test_reclassify_rewrites_an_upside_down_person_from_its_keypoints(app_db):
    kp, score = synth_kp2d("away")
    _, pid = _photo_person(app_db, rotated(kp, 180), score,
                           orientation=pose.ORIENTATION_THREE_QUARTER, head=pose.FACING_TOWARD)
    assert pose.reclassify_stored_orientations()["photos"] == 1
    row = _stored(app_db, "pose_instances", pid)
    assert (row["orientation"], row["head_facing"]) == (pose.ORIENTATION_BACK_THREE_QUARTER,
                                                        pose.FACING_AWAY)
    assert "body tilted 180°" in row["orientation_reason"]


def test_reclassify_leaves_a_row_that_already_holds_todays_answer(app_db):
    kp, score = synth_kp2d()
    now = classify(kp, score)
    _, pid = _photo_person(app_db, kp, score, orientation=now["orientation"],
                           head=now["head_facing"])
    app_db.execute("UPDATE pose_instances SET orientation_confidence=?, head_facing_confidence=?, "
                   "orientation_reason='kept' WHERE id=?",
                   (now["orientation_confidence"], now["head_facing_confidence"], pid))
    assert pose.reclassify_stored_orientations() == {"photos": 0, "frames": 0, "frames_skipped": 0}
    assert _stored(app_db, "pose_instances", pid)["orientation_reason"] == "kept"


def test_reclassify_is_idempotent_and_invalidates_the_pose_cache(app_db, monkeypatch):
    calls = []
    monkeypatch.setattr(pose, "invalidate_cache", lambda: calls.append(1))
    kp, score = synth_kp2d("away")
    _photo_person(app_db, rotated(kp, 180), score, orientation="front", head="toward")
    assert pose.reclassify_stored_orientations()["photos"] == 1
    assert calls == [1]
    assert pose.reclassify_stored_orientations()["photos"] == 0
    assert calls == [1]


def test_reclassify_uses_the_image_aspect(app_db):
    # drawn for a 2:1 frame: x squeezed by half, so only aspect 2 restores the body
    kp, score = synth_kp2d("away")
    kp = rotated(kp, 180)
    kp[:, 0] = 0.5 + (kp[:, 0] - 0.5) / 2
    image_id, pid = _photo_person(app_db, kp, score, orientation="front", head="toward")
    app_db.execute("UPDATE images SET width=20, height=10 WHERE id=?", (image_id,))
    pose.reclassify_stored_orientations()
    assert _stored(app_db, "pose_instances", pid)["orientation"] == pose.ORIENTATION_BACK_THREE_QUARTER


def test_reclassify_skips_a_photo_without_a_size(app_db):
    kp, score = synth_kp2d("away")
    image_id, pid = _photo_person(app_db, rotated(kp, 180), score, orientation="front", head="toward")
    app_db.execute("UPDATE images SET width=NULL WHERE id=?", (image_id,))
    assert pose.reclassify_stored_orientations()["photos"] == 0
    assert _stored(app_db, "pose_instances", pid)["orientation"] == "front"


def test_reclassify_covers_video_frames_by_their_thumbnail(app_db):
    vid = make_video(app_db, "v.mp4")
    kp, score = synth_kp2d("toward")
    with_thumb = _frame_person(app_db, vid, 1.0, rotated(kp, 90), score,
                               orientation="back", head="away")
    no_thumb = _frame_person(app_db, vid, 2.0, rotated(kp, 90), score,
                             orientation="back", head="away", thumb=False)
    counts = pose.reclassify_stored_orientations()
    assert counts == {"photos": 0, "frames": 1, "frames_skipped": 1}
    assert _stored(app_db, "video_pose_instances", with_thumb)["orientation"] == pose.ORIENTATION_THREE_QUARTER
    assert _stored(app_db, "video_pose_instances", no_thumb)["orientation"] == "back"


def test_ensure_orientation_rules_runs_once_per_version(app_db, monkeypatch):
    kp, score = synth_kp2d("away")
    _, pid = _photo_person(app_db, rotated(kp, 180), score, orientation="front", head="toward")
    assert pose.ensure_orientation_rules() == {"photos": 1, "frames": 0, "frames_skipped": 0}
    assert app_db.get_setting(pose.ORIENTATION_RULES_SETTING) == pose.ORIENTATION_RULES_VERSION
    app_db.execute("UPDATE pose_instances SET orientation='front' WHERE id=?", (pid,))
    assert pose.ensure_orientation_rules() is None                     # same version: not again
    assert _stored(app_db, "pose_instances", pid)["orientation"] == "front"
    monkeypatch.setattr(pose, "ORIENTATION_RULES_VERSION", "next")
    assert pose.ensure_orientation_rules()["photos"] == 1
