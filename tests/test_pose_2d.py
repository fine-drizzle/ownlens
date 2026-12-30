"""The image-plane bone descriptor (build_descriptor_2d, build_instance_2d,
_mirror_keypoints_2d) and pose_matrix(), on RTMPose's Halpe-26 topology."""
import numpy as np
from conftest import make_image, synth_kp2d, unit_vec

import app.pose as pose


def _synth_kp2d():
    return synth_kp2d()


def test_translation_and_scale_invariance():
    kp, vis = _synth_kp2d()
    base = pose.build_descriptor_2d(kp, vis, aspect=1.0)
    assert base is not None

    transformed = kp * 0.5 + 0.1   # same pose, different position/size in frame
    moved = pose.build_descriptor_2d(transformed, vis, aspect=1.0)
    assert moved is not None
    assert np.allclose(base[0], moved[0], atol=1e-4)


def test_aspect_correction_changes_descriptor():
    kp, vis = _synth_kp2d()
    square = pose.build_descriptor_2d(kp, vis, aspect=1.0)
    wide = pose.build_descriptor_2d(kp, vis, aspect=2.0)
    assert square is not None and wide is not None
    assert not np.allclose(square[0], wide[0], atol=1e-3)


def test_viewing_angle_is_not_normalized_away():
    """The descriptor deliberately keeps viewing angle, so it must NOT
    cancel out a real configuration change -- that is the whole point of
    normalizing only translation and scale."""
    kp, vis = _synth_kp2d()
    base = pose.build_descriptor_2d(kp, vis, aspect=1.0)
    kp2 = kp.copy()
    # arms raised straight up instead of down at the sides -- a dramatic,
    # unambiguous configuration change (not a subtle nudge).
    kp2[pose.L_EL] = [0.55, 0.20]
    kp2[pose.R_EL] = [0.45, 0.20]
    kp2[pose.L_WR] = [0.55, 0.05]
    kp2[pose.R_WR] = [0.45, 0.05]
    changed = pose.build_descriptor_2d(kp2, vis, aspect=1.0)
    assert changed is not None

    d = pose.masked_distance(
        changed[0][None], changed[1][None], base[0], base[1], vis_th=0.5, min_bones=1)[0]
    assert d > 0.1


def test_half_body_fallback_when_hips_missing():
    kp, vis = _synth_kp2d()
    vis_half = vis.copy()
    vis_half[pose.L_HIP] = 0.0
    vis_half[pose.R_HIP] = 0.0

    built = pose.build_descriptor_2d(kp, vis_half, aspect=1.0)
    assert built is not None
    desc, conf, quality = built
    assert conf[2] == 0.0   # hip-line bone unusable (its own joints invisible)

    full_quality = pose.build_descriptor_2d(kp, vis, aspect=1.0)[2]
    assert quality < full_quality   # degraded (neck-anchored) but still usable


def test_full_degradation_returns_none():
    kp, _ = _synth_kp2d()
    nobody_visible = np.zeros(pose.N_KEYPOINTS, dtype=np.float64)
    assert pose.build_descriptor_2d(kp, nobody_visible, aspect=1.0) is None


def test_mirror_keypoints_2d_flips_around_frame_center_not_zero():
    """The mirror formula must be x'=1-x (image-plane normalized coords),
    NOT x'=-x (that's the 3D world-landmark version's formula -- copying it
    here would be a real, easy-to-miss bug)."""
    kp, _ = _synth_kp2d()
    m = pose._mirror_keypoints_2d(kp)
    assert abs(m[pose.R_SH, 0] - (1.0 - kp[pose.L_SH, 0])) < 1e-9
    assert abs(m[pose.R_SH, 1] - kp[pose.L_SH, 1]) < 1e-9


def test_mirror_of_symmetric_pose_is_close_to_itself():
    kp, vis = _synth_kp2d()   # bilaterally symmetric by construction
    inst = pose.build_instance_2d(kp, vis, aspect=1.0)
    assert inst is not None
    conf_mirror = inst["conf2d"][pose.MIRROR_BONE_PERM]

    d = pose.masked_distance(
        inst["desc2d_mirror"][None], conf_mirror[None],
        inst["desc2d"], inst["conf2d"], vis_th=0.5, min_bones=1)[0]
    assert d < 0.02


def test_pose_matrix_loads_the_descriptor_columns(app_db):
    img = make_image(app_db, "new.jpg", unit_vec(4, 0))
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    desc = np.ones((pose.N_BONES, 2), dtype=np.float32)
    conf = np.full(pose.N_BONES, 0.5, dtype=np.float32)
    app_db.execute(
        "INSERT INTO pose_instances(image_id, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?)",
        (img, 0, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), 0.6))

    pose.invalidate_cache()
    mat = pose.pose_matrix()

    i = mat["image_ids"].tolist().index(img)
    assert np.allclose(mat["D"][i], desc)
    assert np.allclose(mat["C"][i], conf)
    assert abs(float(mat["Q"][i]) - 0.6) < 1e-6
    # head_facing defaults to unknown rather than being absent.
    assert mat["head_facings"][i] == pose.FACING_UNKNOWN


def _flat_descriptor_2d():
    desc = np.tile(np.array([1.0, 0.0], dtype=np.float32), (pose.N_BONES, 1))
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    return desc, conf


def _distance_with_changed_bone(bone_idx):
    query, conf = _flat_descriptor_2d()
    target = query.copy()
    target[bone_idx] = [-1.0, 0.0]
    return float(pose.masked_distance(
        target[None], conf[None], query, conf,
        vis_th=0.5, min_bones=1)[0])


def test_anatomical_weights_prioritize_thigh_then_upper_arm():
    thigh = _distance_with_changed_bone(8)
    upper_arm = _distance_with_changed_bone(4)
    forearm = _distance_with_changed_bone(5)

    assert thigh > upper_arm > forearm


def test_occlusion_adds_uncertainty_without_making_pair_incomparable():
    desc, full_conf = _flat_descriptor_2d()
    upper_body_conf = full_conf.copy()
    upper_body_conf[8:] = 0.0

    full_query_to_occluded = float(pose.masked_distance(
        desc[None], upper_body_conf[None], desc, full_conf,
        vis_th=0.5, min_bones=3)[0])
    occluded_query_to_full = float(pose.masked_distance(
        desc[None], full_conf[None], desc, upper_body_conf,
        vis_th=0.5, min_bones=3)[0])

    assert np.isfinite(full_query_to_occluded)
    assert 0.0 < full_query_to_occluded < 0.2
    assert occluded_query_to_full == 0.0


def test_local_limb_error_is_not_diluted_by_simple_mean():
    thigh = _distance_with_changed_bone(8)
    assert thigh > 0.35


class _FakeNmsDetector:
    """Mimics rtmlib YOLOX around a built-in-NMS ONNX: dets come back as
    [1,N,5] in model-input pixels, and preprocess reports the resize ratio."""

    def __init__(self, dets, ratio=0.5):
        self.dets = np.asarray(dets, dtype=np.float32)[None]
        self.ratio = ratio

    def preprocess(self, bgr):
        return bgr, self.ratio

    def inference(self, img):
        return [self.dets, np.zeros((1, self.dets.shape[1]))]


def test_person_boxes_applies_the_configured_threshold_and_limit():
    detector = _FakeNmsDetector([
        [0, 0, 10, 10, 0.35],
        [0, 0, 20, 20, 0.90],
        [0, 0, 30, 30, 0.55],
        [0, 0, 40, 40, 0.10],
    ])
    boxes = pose.person_boxes(detector, np.zeros((8, 8, 3), np.uint8), 0.5, limit=6)
    # Highest score first, below-threshold boxes dropped, scaled back by ratio.
    assert boxes.tolist() == [[0, 0, 40, 40], [0, 0, 60, 60]]

    loose = pose.person_boxes(detector, np.zeros((8, 8, 3), np.uint8), 0.3, limit=2)
    assert loose.tolist() == [[0, 0, 40, 40], [0, 0, 60, 60]]
    assert pose.person_boxes(detector, np.zeros((8, 8, 3), np.uint8), 0.95, 6).shape == (0, 4)
