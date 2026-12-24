"""Facing-direction classification and the similarity penalty it feeds.

The classifier is purely geometric: yaw magnitude from the hip-width /
femur-length ratio, and facing polarity from each girdle's left/right
x-ordering (a person facing the camera has their LEFT side on the viewer's
RIGHT). Keypoint confidence is deliberately NOT a facing cue -- RTMPose
scores stay high for confidently-guessed occluded joints, and measurement
showed the facing-camera and facing-away groups indistinguishable by score.
"""

import numpy as np
from conftest import synth_kp2d

import app.pose as pose


def _kp_and_score(ratio: float, facing: str = "toward", aspect: float = 1.0):
    """A pose with a chosen hip-width / femur-length ratio and facing.

    The ratio drives the yaw bin; the sign of the left/right offset drives
    the polarity. Femur length is fixed at 1.0 so `ratio` is literally the
    hip width.
    """
    kp, score = synth_kp2d(facing=facing)
    sign = 1.0 if facing == "toward" else -1.0
    half = sign * ratio / 2.0
    kp[pose.L_HIP] = [0.5 + half, 0.0]
    kp[pose.R_HIP] = [0.5 - half, 0.0]
    kp[pose.L_KN] = [0.5 + half, 1.0]
    kp[pose.R_KN] = [0.5 - half, 1.0]
    # Keep the torso anchors so _body_scale has something to normalize by.
    kp[pose.HIP_C] = [0.5, 0.0]
    kp[pose.NECK] = [0.5, -0.8]
    return kp, score


def test_yaw_bins_come_from_the_hip_ratio():
    for ratio, expected in ((0.80, pose.ORIENTATION_FRONT),
                            (0.45, pose.ORIENTATION_THREE_QUARTER),
                            (0.10, pose.ORIENTATION_SIDE)):
        kp, score = _kp_and_score(ratio)
        result = pose.classify_orientation(score, kp2d=kp, aspect=1.0)
        assert result["orientation"] == expected, (ratio, result)


def test_facing_away_flips_the_bin_to_the_back_half():
    for ratio, expected in ((0.80, pose.ORIENTATION_BACK),
                            (0.45, pose.ORIENTATION_BACK_THREE_QUARTER)):
        kp, score = _kp_and_score(ratio, facing="away")
        result = pose.classify_orientation(score, kp2d=kp, aspect=1.0)
        assert result["orientation"] == expected, (ratio, result)


def test_facing_is_read_from_left_right_ordering_not_confidence():
    """The same geometry with the face scored down must not change facing.

    This is the regression guard for the old BlazePose heuristic, which
    inferred "back" from face landmarks going invisible.
    """
    kp, score = _kp_and_score(0.80)
    faceless = score.copy()
    faceless[[pose.NOSE, pose.L_EYE, pose.R_EYE, pose.L_EAR, pose.R_EAR]] = 0.02

    assert (pose.classify_orientation(faceless, kp2d=kp, aspect=1.0)["orientation"]
            == pose.classify_orientation(score, kp2d=kp, aspect=1.0)["orientation"]
            == pose.ORIENTATION_FRONT)


def test_head_facing_is_reported_separately_from_the_hips():
    """A head turned back over the shoulder is a real pose, so the head
    girdle gets its own verdict rather than inheriting the hips'."""
    kp, score = _kp_and_score(0.80)          # hips face the camera
    for joint in (pose.L_EAR, pose.R_EAR, pose.L_EYE, pose.R_EYE):
        kp[joint][0] = 1.0 - kp[joint][0]    # mirror just the head
    result = pose.classify_orientation(score, kp2d=kp, aspect=1.0)

    assert pose.hip_facing(result["orientation"]) == pose.FACING_TOWARD
    assert result["head_facing"] == pose.FACING_AWAY
    assert result["head_facing_confidence"] > 0.0


def test_edge_on_girdle_reports_unknown_facing_instead_of_guessing():
    """Below the measured separation floor the sign is a coin flip, so the
    classifier must decline rather than emit a 50/50 answer."""
    kp, score = _kp_and_score(0.80)
    for joint in (pose.L_EAR, pose.R_EAR, pose.L_EYE, pose.R_EYE):
        kp[joint][0] = 0.5                   # ears and eyes exactly coincident
    result = pose.classify_orientation(score, kp2d=kp, aspect=1.0)

    assert result["head_facing"] == pose.FACING_UNKNOWN
    assert result["head_facing_confidence"] == 0.0


def test_missing_hip_geometry_is_unknown_but_still_reports_the_head():
    kp, score = _kp_and_score(0.80)
    score[[pose.L_HIP, pose.R_HIP, pose.L_KN, pose.R_KN]] = 0.0
    result = pose.classify_orientation(score, kp2d=kp, aspect=1.0)

    assert result["orientation"] == pose.ORIENTATION_UNKNOWN
    assert result["orientation_confidence"] == 0.0
    assert result["head_facing"] == pose.FACING_TOWARD


def test_hip_facing_is_derived_from_the_view_class():
    assert pose.hip_facing(pose.ORIENTATION_FRONT) == pose.FACING_TOWARD
    assert pose.hip_facing(pose.ORIENTATION_THREE_QUARTER) == pose.FACING_TOWARD
    assert pose.hip_facing(pose.ORIENTATION_BACK) == pose.FACING_AWAY
    assert pose.hip_facing(pose.ORIENTATION_BACK_THREE_QUARTER) == pose.FACING_AWAY
    assert pose.hip_facing(pose.ORIENTATION_SIDE) == pose.FACING_UNKNOWN
    assert pose.hip_facing(pose.ORIENTATION_UNKNOWN) == pose.FACING_UNKNOWN


def test_view_penalty_is_ordered_across_the_five_bins():
    """Folding left/right mirrors makes the yaw circle a line, so front and
    back are the two ends and bin distance is a real distance."""
    penalties, conflicts = pose.orientation_penalties(
        pose.ORIENTATION_FRONT, 0.9,
        [pose.ORIENTATION_FRONT, pose.ORIENTATION_THREE_QUARTER,
         pose.ORIENTATION_SIDE, pose.ORIENTATION_BACK_THREE_QUARTER,
         pose.ORIENTATION_BACK],
        np.array([0.9] * 5, dtype=np.float32),
    )
    # Capped at conflict_penalty (0.15), which bins 3 and 4 both reach.
    assert penalties.tolist() == [0.0, 0.05, 0.10, 0.15, 0.15]
    assert conflicts.tolist() == [False, True, True, True, True]


def test_unknown_direction_never_penalizes():
    penalties, conflicts = pose.orientation_penalties(
        pose.ORIENTATION_UNKNOWN, 0.0,
        [pose.ORIENTATION_FRONT, pose.ORIENTATION_BACK],
        np.array([0.9, 0.9], dtype=np.float32),
    )
    assert not penalties.any()
    assert not conflicts.any()


def test_legacy_back_candidate_label_still_bins():
    """Rows written by the BlazePose pipeline used 'back_candidate'; the
    alias keeps them from silently dropping out of the penalty logic."""
    penalties, _ = pose.orientation_penalties(
        pose.ORIENTATION_FRONT, 0.9, ["back_candidate"],
        np.array([0.9], dtype=np.float32),
    )
    assert penalties[0] > 0.0
