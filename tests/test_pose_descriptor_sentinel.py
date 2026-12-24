"""S-P1/S-P2 — protects pose.py's descriptor math (build_descriptor_2d,
build_instance_2d, masked_distance) against accidental perturbation.

Replaces the earlier 3D sentinel, which guarded build_descriptor() against the
world-landmark pipeline that retired with MediaPipe. Same discipline, new
subject: S-P1 is a byte-level snapshot (the bootstrap-then-compare pattern
also used by S1 in test_train_baseline.py), and S-P2 asserts geometric
properties that must hold for ANY correct implementation, independent of the
exact numbers.

Why a byte snapshot at all: a subtly wrong descriptor still produces
plausible-looking numbers and plausible-looking search results. Nothing in
the app would fail loudly, and the whole index would quietly shift.
"""
from pathlib import Path

import numpy as np
from conftest import synth_kp2d

import app.pose as pose

FIXTURE_DESC = Path(__file__).parent / "fixtures" / "pose_desc2d_baseline.npy"


def test_s_p1_descriptor_byte_snapshot():
    kp, score = synth_kp2d()
    built = pose.build_descriptor_2d(kp, score, aspect=1.0)
    assert built is not None
    desc, conf, quality = built
    assert desc.shape == (pose.N_BONES, 2)

    if not FIXTURE_DESC.exists():
        FIXTURE_DESC.parent.mkdir(parents=True, exist_ok=True)
        np.save(FIXTURE_DESC, desc)
        return   # bootstrap run: nothing to compare against yet
    expected = np.load(FIXTURE_DESC)
    assert np.array_equal(desc, expected), (
        "build_descriptor_2d()'s output changed for a fixed synthetic input. "
        "If that was intentional, the whole pose index must be rebuilt, and "
        "this fixture regenerated in the same commit.")


def test_s_p2_translation_and_scale_are_normalized_away():
    kp, score = synth_kp2d()
    base_desc, base_conf, _ = pose.build_descriptor_2d(kp, score, aspect=1.0)
    # Same pose, half the size, shifted across the frame.
    moved = kp * 0.5 + np.array([0.2, 0.05])
    moved_desc, moved_conf, _ = pose.build_descriptor_2d(moved, score, aspect=1.0)

    d = pose.masked_distance(
        moved_desc[None], moved_conf[None], base_desc, base_conf,
        vis_th=0.5, min_bones=1)[0]
    assert d < 0.02, f"camera distance and framing must not matter, got {d}"


def test_s_p2_symmetric_pose_equals_its_own_mirror():
    kp, score = synth_kp2d()   # bilaterally symmetric by construction
    inst = pose.build_instance_2d(kp, score, aspect=1.0)
    assert inst is not None
    conf_mirror = inst["conf2d"][pose.MIRROR_BONE_PERM]

    d = pose.masked_distance(
        inst["desc2d_mirror"][None], conf_mirror[None],
        inst["desc2d"], inst["conf2d"], vis_th=0.5, min_bones=1)[0]
    assert d < 0.02, f"a bilaterally symmetric pose must match its own mirror, got {d}"


def test_s_p2_single_arm_change_is_partial_not_extreme():
    kp, score = synth_kp2d()
    base_desc, base_conf, _ = pose.build_descriptor_2d(kp, score, aspect=1.0)

    raised = kp.copy()
    raised[pose.L_EL] = [0.60, 0.30]   # raise the left arm
    raised[pose.L_WR] = [0.62, 0.18]
    arm_desc, arm_conf, _ = pose.build_descriptor_2d(raised, score, aspect=1.0)

    d = pose.masked_distance(
        arm_desc[None], arm_conf[None], base_desc, base_conf,
        vis_th=0.5, min_bones=1)[0]
    # 2 of 14 bones changed (upper arm + forearm) -- a real difference, but
    # nowhere near the 1.0 ceiling (completely opposite directions).
    assert 0.02 < d < 0.4, f"expected a partial difference, got {d}"
