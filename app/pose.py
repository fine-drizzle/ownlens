"""Pose pipeline: RTMPose (Halpe-26) keypoints -> bone-direction descriptors ->
similar-pose search.

Top-down two-stage detector: YOLOX boxes each person, then crops each to
256x192 for SimCC keypoint regression. Unlike alignment-based BlazePose
(which estimated a rotated ROI before regressing), every person is scaled to a
fixed resolution, eliminating the failure mode where a misrotated ROI collapses
the whole skeleton — far more reliable for side views, lying poses, and small
subjects.

Descriptors match visually: only translation (hip center) and scale (torso
length) are normalized, deliberately *not* viewpoint, so front and side views
stay distinct while half-body shots remain comparable whenever shoulders show.

Mirrored poses (left arm raised = right arm raised) are always treated as
identical: indexing also stores a mirrored descriptor (swap left/right joints
AND negate x around the image midline before re-normalizing — omitting either
step is a bug), and queries take the smaller normal/mirrored distance with no
toggle.

All tunable parameters live in ``config/pose_config.yaml``, auto-reloaded on
modification time.
"""
import json
import shutil
import threading
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import db, downloads, jobs, licenses, util, visual_model
from .i18n import N_, tr
from .image_io import oriented_rgb

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "pose_config.yaml"
POSE_MODEL_DIR = db.MODELS_DIR / "pose"
RTM_MODEL_DIR = POSE_MODEL_DIR / "rtmpose"
DINO_CLS_WEIGHT = 0.25
PERSON_CROP_MARGIN = 0.10
DETECT_MAX_SIDE = 1024   # Downscale before detection: negligible accuracy loss, several times faster

# mmdeploy SDK archives; we extract end2end.onnx (NMS is baked into the graph).
# YOLOX uses the HumanArt-trained variant (photos plus paintings/sculptures),
# which detects atypical/extreme poses more reliably than COCO-only weights.
MODEL_URLS = {
    "yolox_nano": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                  "yolox_nano_8xb8-300e_humanart-40f6f0d0.zip",
    "rtmpose_m": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                 "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
    "rtmpose_l": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                 "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.zip",
}
# Pinned SHA-256 digests. Verify the archive before opening ZipFile (zip
# parsing is an attack surface), then verify the extracted end2end.onnx again
# before moving it into place for onnxruntime.
MODEL_SHA256 = {
    "yolox_nano": "cd4fbef13d5325fb550e06ac70c8dc06b082f206ea24abc5bc4b1e60652a2596",
    "rtmpose_m": "55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18",
    "rtmpose_l": "5a30a83a9836b3cb0c1b036ca905eac9e21e9a5c795f5301a8f4843fb7ad76ba",
}
ONNX_SHA256 = {
    "yolox_nano": "1450966de24902b18aada1a78913d7efd8fc8dcd51bd4d0d5591476bd4a38821",
    "rtmpose_m": "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
    "rtmpose_l": "6b95f37de424b77dfc439d354b7ecd08c7c058668cbd51a5a4b8b83bdc721af9",
}
# License for each downloaded pose model (app/licenses.py). The detector runs
# on the default path and carries the highest commercial exposure here because
# it was trained on Human-Art (non-commercial dataset). Keep this metadata here
# so the Settings page can surface it directly.
MODEL_LICENSES = {
    "yolox_nano": licenses.NONCOMMERCIAL_TRAINING_DATA,
    "rtmpose_m": licenses.APACHE_2_WEIGHTS_UNSTATED,
    "rtmpose_l": licenses.APACHE_2_WEIGHTS_UNSTATED,
}
# Person-box detector shared as stage 1 by all pose variants.
DETECTOR_MODEL = "yolox_nano"
POSE_VARIANTS = ("rtmpose_m", "rtmpose_l")

DEFAULT_CONFIG = {
    "model_variant": "rtmpose_l",
    "num_poses": 4,
    "min_detection_confidence": 0.3,
    "auto_index": True,
    # RTMPose scores are SimCC peaks, different from MediaPipe visibility.
    # 0.45 is the measured alignment point keeping median comparable bones at 9,
    # matching the pre-migration index.
    "visibility_threshold": 0.45,
    # Visual priority: torso/thighs first, upper arms/shins second.
    # Missing bones add uncertainty instead of counting as zero error.
    "missing_bone_penalty": 0.20,
    # Relative limb angles derived from existing descriptors; no reindex.
    "joint_angle_weight": 0.25,
    "bone_weights": {
        "spine": 5.0,
        "shoulder_line": 0.75,
        "hip_line": 0.75,
        "neck_head": 0.5,
        "upper_arm": 2.0,
        "forearm": 1.0,
        "thigh": 5.0,
        "shin": 2.0,
        "foot": 0.5,
    },
    # min_quality is ~0.9x pre-migration values (RTMPose median core score is
    # 0.645 vs. MediaPipe's 0.715). Hot-reloaded from config for live tuning.
    "strictness": {
        "嚴": {"max_distance": 0.10, "min_bones": 5, "min_quality": 0.36},
        "中": {"max_distance": 0.14, "min_bones": 4, "min_quality": 0.29},
        "寬": {"max_distance": 0.18, "min_bones": 3, "min_quality": 0.22},
        "更寬": {"max_distance": 0.24, "min_bones": 2, "min_quality": 0.16},
    },
    # Facing direction is a soft, confidence-gated signal.  Unknown/occluded
    # instances never receive a direction penalty.
    "orientation": {
        "enabled": True,
        # Facing comes from left/right x-ordering (see _girdle_facing). Below
        # facing_min_separation the sign is a coin flip (returns unknown); full
        # confidence is reached at facing_full_separation. Both are measured.
        "facing_min_separation": 0.05,
        "facing_full_separation": 0.15,
        "hip_ratio_front": 0.60,
        "hip_ratio_three_quarter": 0.34,
        "hip_ratio_profile": 0.18,
        "hip_min_visibility": 0.30,
        "view_step_penalty": 0.05,
        "min_confidence": 0.55,
        "conflict_penalty": 0.15,
    },
}
DEFAULT_STRICTNESS = "寬"
# Strictness names are config keys and API values, so they stay fixed; listed
# here with N_() for i18n_sync and translated via tr() in the UI.
STRICTNESS_LABELS = (N_("嚴"), N_("中"), N_("寬"), N_("更寬"))

# Single descriptor space: "pose2d" is canonical; "pose" is a legacy alias
# kept from the retired 3D world-landmark space for old calls and bookmarks.
POSE_SPACE = "pose2d"
POSE_SPACE_ALIASES = (POSE_SPACE, "pose")

# ---- Halpe-26 keypoint indices (RTMPose body8 output) ----
# Adds head, neck, hip center, and feet (toes/heels) over COCO-17. Neck and
# hip center are annotated real joints rather than computed midpoints.
N_KEYPOINTS = 26
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SH, R_SH = 5, 6
L_EL, R_EL = 7, 8
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12
L_KN, R_KN = 13, 14
L_AN, R_AN = 15, 16
HEAD, NECK, HIP_C = 17, 18, 19
L_TOE, R_TOE = 20, 21           # big toe
L_STOE, R_STOE = 22, 23         # small toe
L_HEEL, R_HEEL = 24, 25

# Left/right symmetric keypoint mapping (swapped on mirror); midline unchanged.
SYM = list(range(N_KEYPOINTS))
for _l, _r in [(L_EYE, R_EYE), (L_EAR, R_EAR), (L_SH, R_SH), (L_EL, R_EL),
               (L_WR, R_WR), (L_HIP, R_HIP), (L_KN, R_KN), (L_AN, R_AN),
               (L_TOE, R_TOE), (L_STOE, R_STOE), (L_HEEL, R_HEEL)]:
    SYM[_l], SYM[_r] = _r, _l

# 14 primary bones: (start, end). Order matches bone_weights, MIRROR_BONE_PERM,
# and BONE_DEBUG_LABELS — do not reorder.
BONES = [
    (HIP_C, NECK),       # 0  spine
    (L_SH, R_SH),        # 1  shoulder line
    (L_HIP, R_HIP),      # 2  hip line
    (NECK, NOSE),        # 3  neck / head
    (L_SH, L_EL),        # 4  left upper arm
    (L_EL, L_WR),        # 5  left forearm
    (R_SH, R_EL),        # 6  right upper arm
    (R_EL, R_WR),        # 7  right forearm
    (L_HIP, L_KN),       # 8  left thigh
    (L_KN, L_AN),        # 9  left shin
    (R_HIP, R_KN),       # 10 right thigh
    (R_KN, R_AN),        # 11 right shin
    (L_AN, L_TOE),       # 12 left foot
    (R_AN, R_TOE),       # 13 right foot
]
N_BONES = len(BONES)

# View bin = yaw magnitude x toward/away polarity. Folding left/right mirrors
# turns the yaw circle into a line, so the five values are ordered (_orientation_bin).
ORIENTATION_FRONT = "front"
ORIENTATION_THREE_QUARTER = "three_quarter"
ORIENTATION_SIDE = "side"
ORIENTATION_BACK_THREE_QUARTER = "back_three_quarter"
ORIENTATION_BACK = "back"
ORIENTATION_UNKNOWN = "unknown"
# Note: "back_candidate" is a legacy value from the previous pipeline; kept as
# an alias so existing data/bookmarks never cause _orientation_bin to return None.
_ORIENTATION_BACK_LABELS = {ORIENTATION_BACK, ORIENTATION_BACK_THREE_QUARTER,
                            "back_candidate"}

# Facing: whether a body girdle (head/hips) faces toward or away from camera.
FACING_TOWARD = "toward"
FACING_AWAY = "away"
FACING_UNKNOWN = "unknown"

# Human-readable labels used by the pose inspection endpoint and the UI.
BONE_DEBUG_LABELS = [
    ("脊柱", "軀幹"), ("肩線", "軀幹"), ("髖線", "軀幹"), ("頸／頭", "軀幹"),
    ("左大手臂", "大手臂"), ("左前臂", "前臂"), ("右大手臂", "大手臂"), ("右前臂", "前臂"),
    ("左大腿", "大腿"), ("左小腿", "小腿"), ("右大腿", "大腿"), ("右小腿", "小腿"),
    ("左腳", "腳"), ("右腳", "腳"),
]
# Bone permutation on mirror (swap left/right, keep midline) to remap bone_conf.
MIRROR_BONE_PERM = [0, 1, 2, 3, 6, 7, 4, 5, 10, 11, 8, 9, 13, 12]
# Signed image-plane relations, NOT anatomical 3D joint measurements.
# (label, first bone, second bone, importance). Mirroring is still performed
# on the entire query, with the corresponding confidence permutation.
POSE_RELATIONS = (
    ("軀幹／左大腿", 0, 8, 5.0),
    ("軀幹／右大腿", 0, 10, 5.0),
    ("雙腿開合", 8, 10, 5.0),
    ("左膝彎曲", 8, 9, 3.0),
    ("右膝彎曲", 10, 11, 3.0),
    ("軀幹／左上臂", 0, 4, 1.0),
    ("軀幹／右上臂", 0, 6, 1.0),
    ("左肘彎曲", 4, 5, 0.5),
    ("右肘彎曲", 6, 7, 0.5),
    ("肩髖相對方向", 1, 2, 1.0),
)
# Quality score is the mean confidence of these core joints.
CORE_JOINTS = [NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR,
               L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]

_TORSO_EPS = 1e-3


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _orientation_cfg(name: str, default: float | bool):
    values = config().get("orientation") or {}
    return values.get(name, default)


def _mean_visibility(vis: np.ndarray, joints: tuple[int, ...]) -> float:
    values = [float(vis[j]) for j in joints if 0 <= j < len(vis)]
    return float(np.mean(values)) if values else 0.0


def _hip_view_features(kp2d: np.ndarray | None, vis: np.ndarray,
                       aspect: float = 1.0) -> dict | None:
    """Estimate yaw magnitude from the 2D hip width/femur length ratio.

    The ratio is scale-invariant and remains useful when the camera is not
    calibrated. It is only a confidence-gated cue: a bent leg, cropped hip,
    or hidden far hip can make the projection misleading.
    """
    if kp2d is None:
        return None
    try:
        pts = np.asarray(kp2d, dtype=np.float64)
        vis = np.asarray(vis, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (pts.ndim != 2 or pts.shape[0] < N_KEYPOINTS or pts.shape[1] < 2
            or len(vis) < N_KEYPOINTS):
        return None
    pts = pts[:, :2].copy()
    pts[:, 0] *= float(aspect) if aspect and aspect > 0 else 1.0
    min_vis = float(_orientation_cfg("hip_min_visibility", 0.45))
    hip_visibility = min(float(vis[L_HIP]), float(vis[R_HIP]))
    if hip_visibility < min_vis:
        return None
    hip_width = float(np.linalg.norm(pts[L_HIP] - pts[R_HIP]))
    femurs = []
    femur_confidences = []
    for hip, knee in ((L_HIP, L_KN), (R_HIP, R_KN)):
        confidence = min(float(vis[hip]), float(vis[knee]))
        length = float(np.linalg.norm(pts[hip] - pts[knee]))
        if confidence >= min_vis and length > _TORSO_EPS:
            femurs.append(length)
            femur_confidences.append(confidence)
    if not femurs:
        return None
    femur_length = float(np.median(femurs))
    if femur_length < _TORSO_EPS:
        return None
    ratio = float(np.clip(hip_width / femur_length, 0.0, 4.0))
    coverage = len(femurs) / 2.0
    confidence = _clip01(min(hip_visibility, float(np.median(femur_confidences))) *
                          (0.75 + 0.25 * coverage))
    return {
        "hip_ratio": ratio,
        "hip_confidence": confidence,
        "hip_width": hip_width,
        "femur_length": femur_length,
        "femur_count": len(femurs),
    }


def _body_scale(pts: np.ndarray, vis: np.ndarray, vis_th: float) -> float:
    """A scale-invariant body length for normalizing girdle separations."""
    if vis[NECK] > vis_th and vis[HIP_C] > vis_th:
        torso = float(np.linalg.norm(pts[NECK] - pts[HIP_C]))
        if torso > _TORSO_EPS:
            return torso
    if vis[L_SH] > vis_th and vis[R_SH] > vis_th:
        shoulders = float(np.linalg.norm(pts[L_SH] - pts[R_SH]))
        if shoulders > _TORSO_EPS:
            return shoulders
    return 0.0


_X_AXIS = np.array([1.0, 0.0])


def _body_across(pts: np.ndarray, vis: np.ndarray, vis_th: float) -> tuple[np.ndarray, float]:
    """(the viewer's right for this body, how far it is tilted in degrees).

    The viewer's right is the body's up direction (hip centre → neck) turned
    a quarter: upright it is the frame's x axis and nothing changes, upside
    down it points left, lying down it points along the frame's y axis
    (e.g. someone lying face down with the buttocks at the
    top of the frame came out as facing the camera, because the left/right
    x-order swaps when the body is upside down). An in-picture rotation keeps
    which side is which, so ordering the girdle along this direction is right
    at any angle.

    Unreadable — neck or hip centre unsure, or the torso pointing at the
    camera (shorter than half the shoulder width) — keeps the x axis: the
    upright assumption is then all there is.
    """
    if vis[NECK] <= vis_th or vis[HIP_C] <= vis_th:
        return _X_AXIS, 0.0
    up = pts[NECK] - pts[HIP_C]
    length = float(np.linalg.norm(up))
    if length <= _TORSO_EPS:
        return _X_AXIS, 0.0
    if (vis[L_SH] > vis_th and vis[R_SH] > vis_th
            and length < 0.5 * float(np.linalg.norm(pts[L_SH] - pts[R_SH]))):
        return _X_AXIS, 0.0
    up = up / length
    tilt = float(np.degrees(np.arctan2(up[0], -up[1])))
    return np.array([-up[1], up[0]]), tilt


def _girdle_facing(pts: np.ndarray, vis: np.ndarray, left: int, right: int,
                   scale: float, across: np.ndarray = _X_AXIS) -> tuple[str, float, float]:
    """(facing, confidence, normalized separation) for one left/right pair.

    A person facing the camera has their LEFT side on the viewer's RIGHT, so
    left comes after right along ``across`` (:func:`_body_across`; for an
    upright body simply x[left] > x[right]); facing away flips the ordering.
    This is the only facing cue used, because it is the only one that survived
    validation:

      - Mirroring an image cannot change whether someone faces the camera, so
        a real facing cue must be mirror-invariant. Measured on this library:
        99% (shoulders) / 96% (ears) / 94% (hips) stable, against 50% chance.
      - Keypoint confidence, which the previous BlazePose pipeline used, is
        NOT a facing cue for RTMPose. Its scores are SimCC peak heights that
        stay high for confidently-guessed occluded joints: the facing-camera
        and facing-away groups had eye/ear score ratios of 0.98 vs 1.11 and
        indistinguishable face scores. It is deliberately ignored here.

    Near edge-on the two points nearly coincide and the sign is a coin flip
    (measured: 67-78% mirror-stable below 0.05 of body scale, 90-100% above),
    so confidence ramps with the separation and the caller gets `unknown`
    rather than a guess.
    """
    if scale <= _TORSO_EPS or max(left, right) >= len(vis):
        return FACING_UNKNOWN, 0.0, 0.0
    order = float((pts[left] - pts[right]) @ across)
    separation = abs(order) / scale
    floor = float(_orientation_cfg("facing_min_separation", 0.05))
    ceiling = float(_orientation_cfg("facing_full_separation", 0.15))
    if separation < floor:
        return FACING_UNKNOWN, 0.0, separation
    span = max(ceiling - floor, 1e-6)
    geometry = _clip01((separation - floor) / span)
    confidence = _clip01(geometry * min(float(vis[left]), float(vis[right])))
    facing = FACING_TOWARD if order > 0 else FACING_AWAY
    return facing, confidence, separation


def classify_orientation(vis: np.ndarray,
                         kp2d: np.ndarray | None = None,
                         aspect: float = 1.0) -> dict:
    """Classify the view as one of five ordered bins, plus a head facing.

    Two independent measurements, both purely geometric:

      yaw magnitude  hip width / median femur length (`_hip_view_features`).
                     Scale-invariant, and it says how square-on the hips are
                     without pretending to estimate an exact angle.
      facing         the left/right x-ordering of a girdle (`_girdle_facing`).
                     Applied separately to the hips and to the head, because
                     they genuinely disagree in twisted poses (~4% here).

    Combining them gives front / three-quarter / side / back-three-quarter /
    back, where `back` is now an actual determination rather than the old
    "back candidate" guess. `head_facing` is reported alongside because a
    head turned back over the shoulder is a real and searchable distinction.
    """
    unknown = {
        "orientation": ORIENTATION_UNKNOWN,
        "orientation_confidence": 0.0,
        "orientation_reason": "orientation disabled",
        "head_facing": FACING_UNKNOWN,
        "head_facing_confidence": 0.0,
    }
    if not bool(_orientation_cfg("enabled", True)):
        return unknown
    vis = np.asarray(vis, dtype=np.float64)
    if len(vis) < N_KEYPOINTS or kp2d is None:
        return unknown | {"orientation_reason": "incomplete pose landmarks"}
    pts = np.asarray(kp2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < N_KEYPOINTS or pts.shape[1] < 2:
        return unknown | {"orientation_reason": "incomplete pose landmarks"}
    pts = pts[:, :2].copy()
    pts[:, 0] *= float(aspect) if aspect and aspect > 0 else 1.0

    vis_th = float(config()["visibility_threshold"])
    scale = _body_scale(pts, vis, vis_th)
    across, tilt = _body_across(pts, vis, vis_th)

    # Head facing: ears carry it best (they sit on the sides of the skull);
    # eyes are the fallback when the ears are occluded by hair or a hat.
    head_facing, head_confidence, head_sep = _girdle_facing(
        pts, vis, L_EAR, R_EAR, scale, across)
    if head_facing == FACING_UNKNOWN:
        head_facing, head_confidence, head_sep = _girdle_facing(
            pts, vis, L_EYE, R_EYE, scale, across)
    hip_facing, hip_facing_confidence, hip_sep = _girdle_facing(
        pts, vis, L_HIP, R_HIP, scale, across)

    facing_fields = {"head_facing": head_facing,
                     "head_facing_confidence": head_confidence}
    hip_view = _hip_view_features(kp2d, vis, aspect)
    if hip_view is None:
        # Hips cropped or occluded: the yaw magnitude is unmeasurable. Say so
        # instead of guessing a bin from the head alone -- head_facing is
        # still reported and is the honest half of the answer.
        return {"orientation": ORIENTATION_UNKNOWN,
                "orientation_confidence": 0.0,
                "orientation_reason": f"hip geometry unavailable; "
                                      f"head={head_facing}({head_confidence:.2f})",
                **facing_fields}

    ratio = hip_view["hip_ratio"]
    hip_confidence = hip_view["hip_confidence"]
    front_ratio = float(_orientation_cfg("hip_ratio_front", 0.60))
    three_ratio = float(_orientation_cfg("hip_ratio_three_quarter", 0.34))
    square = ratio >= max(front_ratio, three_ratio)
    angled = not square and ratio >= three_ratio

    reason = (f"hip-ratio={ratio:.2f}; hip-conf={hip_confidence:.2f}; "
              f"femurs={hip_view['femur_count']}; "
              f"hip-facing={hip_facing}({hip_facing_confidence:.2f}, "
              f"sep={hip_sep:.2f}); "
              f"head-facing={head_facing}({head_confidence:.2f}, "
              f"sep={head_sep:.2f})")
    if abs(tilt) >= 45:
        reason += f"; body tilted {tilt:.0f}°"

    if not square and not angled:
        # Edge-on. Facing is genuinely undefined here, and the measurement
        # confirms it: below 0.05 separation the sign is a coin flip.
        return {"orientation": ORIENTATION_SIDE,
                "orientation_confidence": _clip01(hip_confidence),
                "orientation_reason": reason,
                **facing_fields}

    # The hips decide the bin's polarity; fall back to the head when the hip
    # girdle is too edge-on to read but the yaw magnitude still says square.
    facing, facing_confidence = hip_facing, hip_facing_confidence
    if facing == FACING_UNKNOWN:
        facing, facing_confidence = head_facing, head_confidence * 0.8
        reason += "; polarity from head"
    if facing == FACING_UNKNOWN:
        return {"orientation": ORIENTATION_UNKNOWN,
                "orientation_confidence": 0.0,
                "orientation_reason": reason + "; facing undetermined",
                **facing_fields}

    if facing == FACING_TOWARD:
        orientation = ORIENTATION_FRONT if square else ORIENTATION_THREE_QUARTER
    else:
        orientation = ORIENTATION_BACK if square else ORIENTATION_BACK_THREE_QUARTER
    confidence = _clip01(0.6 * hip_confidence + 0.4 * facing_confidence)
    return {"orientation": orientation,
            "orientation_confidence": confidence,
            "orientation_reason": reason,
            **facing_fields}


# ---------- front / back from NudeNet's body parts ----------
#
# The left/right order of a girdle is a weak cue on its own; what NudeNet found
# on the body says much more about which side the camera sees: a breast,
# covered or bare, is never seen from the back, buttocks lean towards a back
# (or side) view. Validated against manual axis-map checks, where it
# outperformed geometry alone.
# (part, NudeNet classes, weight × box score); + = the camera sees the front.
FACING_NUDENET = (
    ("breast", ("FEMALE_BREAST_COVERED", "FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED"), 1.6),
    ("face", ("FACE_FEMALE", "FACE_MALE"), 0.3),
    ("belly", ("BELLY_COVERED", "BELLY_EXPOSED"), 0.6),
    # also visible from behind when bending over, hence weaker than the breast
    ("genitalia", ("FEMALE_GENITALIA_COVERED", "FEMALE_GENITALIA_EXPOSED",
                   "MALE_GENITALIA_EXPOSED"), 0.4),
    ("buttocks", ("BUTTOCKS_COVERED", "BUTTOCKS_EXPOSED"), -1.0),
    ("anus", ("ANUS_COVERED", "ANUS_EXPOSED"), -1.2),
)
# Only these decide; a face (and the head below) describes the head, which a
# back view looking over the shoulder also shows (#370 #435 #1006).
FACING_BODY_PARTS = {"breast", "belly", "genitalia", "buttocks", "anus"}
FACING_VIEW_SIGN = {ORIENTATION_FRONT: 1.0, ORIENTATION_THREE_QUARTER: 0.5,
                    ORIENTATION_SIDE: 0.0, ORIENTATION_BACK_THREE_QUARTER: -0.5,
                    ORIENTATION_BACK: -1.0}
FACING_POSE_WEIGHT = 0.8
FACING_HEAD_WEIGHT = 0.25
FACING_FACE_KP_WEIGHT = 0.15
FACING_SCALE = 1.5           # tanh(sum / scale)
FACING_MIN_SCORE = 0.2       # below this the summed evidence does not overrule the geometry


def facing_evidence(geometry: dict, vis: np.ndarray, kept: list[dict]
                    ) -> tuple[float, list[tuple[str, float]]]:
    """-1 (back) to +1 (front) from everything known about one person, and the
    terms it was summed from: NudeNet's kept boxes (:data:`FACING_NUDENET`),
    the geometric view class and head direction (``classify_orientation``'s
    answer) and whether nose and both eyes are clearly visible. NaN when
    there is nothing at all."""
    parts: list[tuple[str, float]] = []
    best: dict[str, float] = {}
    for b in kept:
        best[b["label"]] = max(best.get(b["label"], 0.0), float(b["score"]))
    for name, classes, weight in FACING_NUDENET:
        score = max((best.get(c, 0.0) for c in classes), default=0.0)
        if score > 0:
            parts.append((name, weight * score))
    sign = FACING_VIEW_SIGN.get(geometry.get("orientation"))
    if sign is not None:
        parts.append((f"pose {geometry['orientation']}",
                      FACING_POSE_WEIGHT * sign * float(geometry.get("orientation_confidence") or 0.0)))
    head = {FACING_TOWARD: 1.0, FACING_AWAY: -1.0}.get(geometry.get("head_facing"))
    if head is not None:
        parts.append((f"head {geometry['head_facing']}",
                      FACING_HEAD_WEIGHT * head * float(geometry.get("head_facing_confidence") or 0.0)))
    if len(vis) > R_EYE and all(float(vis[i]) >= 0.5 for i in (NOSE, L_EYE, R_EYE)):
        parts.append(("face keypoints", FACING_FACE_KP_WEIGHT))
    if not parts:
        return float("nan"), parts
    return float(np.tanh(sum(v for _, v in parts) / FACING_SCALE)), parts


def with_nudenet_facing(geometry: dict, vis: np.ndarray, kept: list[dict] | None) -> dict:
    """``classify_orientation``'s answer with front/back decided by
    :func:`facing_evidence` whenever NudeNet boxed a body part.

    How square-on the body is (front / three-quarter / side) stays the
    geometry's — box counts say nothing about yaw — so only the polarity
    moves, and a side view stays a side view. A body whose hips were
    unreadable (``unknown``) gets front or back when the evidence is clear:
    a bust shot with a breast in it faces the camera. The confidence becomes
    the strength of the summed evidence. Without a body-part box (NudeNet not
    run, nothing found, only a face) the geometry stands unchanged.
    """
    kept = kept or []
    labels = {b["label"] for b in kept}
    if not any(name in FACING_BODY_PARTS and labels & set(classes)
               for name, classes, _ in FACING_NUDENET):
        return geometry
    score, parts = facing_evidence(geometry, vis, kept)
    orientation = geometry["orientation"]
    if np.isnan(score) or orientation == ORIENTATION_SIDE:
        return geometry
    if orientation == ORIENTATION_UNKNOWN:
        if abs(score) < FACING_MIN_SCORE:
            return geometry
        square = True
        front = score > 0
    else:
        square = orientation in (ORIENTATION_FRONT, ORIENTATION_BACK)
        front = (score > 0 if abs(score) >= FACING_MIN_SCORE
                 else orientation in (ORIENTATION_FRONT, ORIENTATION_THREE_QUARTER))
    if front:
        label = ORIENTATION_FRONT if square else ORIENTATION_THREE_QUARTER
    else:
        label = ORIENTATION_BACK if square else ORIENTATION_BACK_THREE_QUARTER
    terms = ", ".join(f"{name} {value:+.2f}" for name, value in parts)
    return {**geometry, "orientation": label, "orientation_confidence": _clip01(abs(score)),
            "orientation_reason": (geometry.get("orientation_reason") or "")
            + f"; nudenet facing={score:+.2f} ({terms})"}


# Bumped whenever the stored orientation would come out differently from the
# same keypoints and boxes, so the next start re-derives every stored answer
# (ensure_orientation_rules).
#   body-axis: left/right ordered across the body's own up direction;
#   nudenet:   front/back from NudeNet's body parts (both 2026-10-04).
ORIENTATION_RULES_VERSION = "body-axis+nudenet-2026-10-04"
ORIENTATION_RULES_SETTING = "pose_orientation_rules"
_ORIENTATION_COLUMNS = ("orientation", "orientation_confidence", "orientation_reason",
                        "head_facing", "head_facing_confidence")


def _frame_aspect(video_id: int, ts: float) -> float | None:
    """The aspect a sampled frame was detected at: its thumbnail's, which is
    the image detection read (``videos.width/height`` is the coded size, before
    any rotation, so it is wrong for portrait phone videos)."""
    thumb = db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg"
    try:
        with Image.open(thumb) as img:     # written by us, upright: no EXIF turn
            w, h = img.size
    except (OSError, ValueError):
        return None
    return w / h if w and h else None


def _orientation_changed(row, new: dict) -> bool:
    """Only a different answer counts: the reason text alone and float noise
    from the stored float32 keypoints never cause a write."""
    return (row["orientation"] != new["orientation"]
            or row["head_facing"] != new["head_facing"]
            or abs(float(row["orientation_confidence"] or 0.0) - new["orientation_confidence"]) > 1e-3
            or abs(float(row["head_facing_confidence"] or 0.0) - new["head_facing_confidence"]) > 1e-3)


def stored_orientation(kp2d_blob: bytes, aspect: float, kept: list[dict] | None) -> dict | None:
    """The orientation a stored person should have: the geometry of its
    keypoints, then NudeNet's body parts (:func:`with_nudenet_facing`)."""
    kp = util.from_f32_blob(kp2d_blob)
    if kp.size < N_KEYPOINTS * 3:
        return None
    kp = kp.reshape(-1, 3)[:N_KEYPOINTS].astype(np.float64)
    geometry = classify_orientation(kp[:, 2], kp2d=kp[:, :2], aspect=aspect)
    return with_nudenet_facing(geometry, kp[:, 2], kept)


def reclassify_stored_orientations(photos: list[int] | None = None,
                                   frames: list[int] | None = None) -> dict[str, int]:
    """Re-derive the orientation of stored people from their keypoints and
    NudeNet boxes, and write back the answers that changed. No model runs.

    ``photos`` / ``frames`` are pose_instances / video_pose_instances ids;
    None means every one, an empty list none. The aspect is the detected
    image's, as at detection time: the oriented image size for photos, the
    frame thumbnail's for video frames (a frame whose thumbnail is gone is
    skipped and keeps its answer).

    Returns ``{"photos": n, "frames": n, "frames_skipped": n}``.
    """
    from . import nudenet_index
    counts = {"photos": 0, "frames": 0, "frames_skipped": 0}
    cols = ", ".join(f"p.{c}" for c in _ORIENTATION_COLUMNS)

    def fetch_rows(base_sql: str, ids: list[int] | None):
        if ids is None:
            return db.query(base_sql)
        return util.query_in_chunks(f"{base_sql} WHERE p.id IN ({{holes}})", [int(i) for i in ids])

    def collect(rows, aspect_of, kept_of: dict[int, list[dict]]) -> list[tuple]:
        updates = []
        for r in rows:
            aspect = aspect_of(r)
            if aspect is None:
                continue
            new = stored_orientation(r["kp2d"], aspect, kept_of.get(int(r["id"])))
            if new is None or not _orientation_changed(r, new):
                continue
            updates.append(tuple(new[c] for c in _ORIENTATION_COLUMNS) + (int(r["id"]),))
        return updates

    photo_updates: list[tuple] = []
    if photos is None or photos:
        rows = fetch_rows(
            f"SELECT p.id, p.kp2d, {cols}, i.width, i.height FROM pose_instances p "
            f"JOIN images i ON i.id = p.image_id", photos)
        photo_updates = collect(
            rows, lambda r: (r["width"] / r["height"]) if r["width"] and r["height"] else None,
            nudenet_index.kept_by_person(nudenet_index.SCOPE_IMAGE, photos))

    frame_updates: list[tuple] = []
    if frames is None or frames:
        rows = fetch_rows(
            f"SELECT p.id, p.video_id, p.ts, p.kp2d, {cols} "
            f"FROM video_pose_instances p", frames)
        aspects: dict[tuple[int, float], float | None] = {}

        def frame_aspect(r) -> float | None:
            key = (int(r["video_id"]), float(r["ts"]))
            if key not in aspects:
                aspects[key] = _frame_aspect(*key)
            if aspects[key] is None:
                counts["frames_skipped"] += 1
            return aspects[key]

        frame_updates = collect(rows, frame_aspect,
                                nudenet_index.kept_by_person(nudenet_index.SCOPE_FRAME, frames))

    sets = ", ".join(f"{c}=?" for c in _ORIENTATION_COLUMNS)
    with db.transaction() as conn:
        if photo_updates:
            conn.executemany(f"UPDATE pose_instances SET {sets} WHERE id=?", photo_updates)
        if frame_updates:
            conn.executemany(f"UPDATE video_pose_instances SET {sets} WHERE id=?", frame_updates)
    counts["photos"], counts["frames"] = len(photo_updates), len(frame_updates)
    if photo_updates or frame_updates:
        invalidate_cache()
    return counts


def ensure_orientation_rules() -> dict[str, int] | None:
    """At start: re-derive stored orientations once per rules version.
    Returns the counts when it ran, None when the library was already current."""
    if db.get_setting(ORIENTATION_RULES_SETTING) == ORIENTATION_RULES_VERSION:
        return None
    counts = reclassify_stored_orientations()
    db.set_setting(ORIENTATION_RULES_SETTING, ORIENTATION_RULES_VERSION)
    return counts


def hip_facing(orientation: str | None) -> str:
    """The hip girdle's facing, read back out of the view class.

    It is not stored separately because it is exactly what decides the
    orientation bin's polarity — duplicating it in a column would be two
    copies of one fact, free to drift apart. `head_facing` IS stored, because
    a head turned back over the shoulder genuinely disagrees with the hips.
    """
    if orientation in (ORIENTATION_FRONT, ORIENTATION_THREE_QUARTER):
        return FACING_TOWARD
    if orientation in _ORIENTATION_BACK_LABELS:
        return FACING_AWAY
    return FACING_UNKNOWN


def _orientation_bin(label: str | None) -> int | None:
    """Map the view classes to an ordered yaw/polarity bin.

    Folding left/right mirrors (which pose matching treats as identical)
    turns the yaw circle into a line, so bin distance is a real measure of
    how far apart two views are: front and back are 4 apart, front and
    three-quarter only 1.
    """
    return {
        ORIENTATION_FRONT: 0,
        ORIENTATION_THREE_QUARTER: 1,
        ORIENTATION_SIDE: 2,
        ORIENTATION_BACK_THREE_QUARTER: 3,
        ORIENTATION_BACK: 4,
        "back_candidate": 4,   # legacy label from the BlazePose pipeline
    }.get(label)


def orientation_penalties(query_orientation: str | None,
                          query_confidence: float,
                          candidate_orientations: list[str] | np.ndarray,
                          candidate_confidences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return confidence-gated soft penalties for different view bins."""
    n = len(candidate_orientations)
    penalties = np.zeros(n, dtype=np.float64)
    conflicts = np.zeros(n, dtype=bool)
    if not bool(_orientation_cfg("enabled", True)):
        return penalties, conflicts
    minimum = float(_orientation_cfg("min_confidence", 0.55))
    query_bin = _orientation_bin(query_orientation)
    if query_bin is None or float(query_confidence or 0.0) < minimum:
        return penalties, conflicts
    maximum = float(_orientation_cfg("conflict_penalty", 0.15))
    step = float(_orientation_cfg("view_step_penalty", 0.05))
    for i, label in enumerate(candidate_orientations):
        candidate_bin = _orientation_bin(label)
        if (candidate_bin is None or
                float(candidate_confidences[i] or 0.0) < minimum):
            continue
        delta = abs(candidate_bin - query_bin)
        if delta:
            penalties[i] = min(maximum, step * delta)
            conflicts[i] = True
    return penalties, conflicts

def _bone_weights() -> np.ndarray:
    """Return the 14 anatomical weights, with safe defaults for missing keys."""
    weights = config().get("bone_weights") or {}

    def value(name: str, default: float) -> float:
        return float(weights.get(name, default))

    return np.array([
        value("spine", 5.0),
        value("shoulder_line", 0.75),
        value("hip_line", 0.75),
        value("neck_head", 0.5),
        value("upper_arm", 2.0), value("forearm", 1.0),
        value("upper_arm", 2.0), value("forearm", 1.0),
        value("thigh", 5.0), value("shin", 2.0),
        value("thigh", 5.0), value("shin", 2.0),
        value("foot", 0.5), value("foot", 0.5),
    ], dtype=np.float64)


# ---------- Config file (auto-reloaded by mtime for live tuning) ----------

_cfg_lock = threading.Lock()
_cfg_state: dict = {"mtime": None, "cfg": None}


def config() -> dict:
    return util.load_yaml_config(
        CONFIG_PATH,
        DEFAULT_CONFIG,
        nested_keys=("strictness",),
        state=_cfg_state,
        lock=_cfg_lock,
    )


def strictness_params(name: str | None) -> dict:
    levels = config()["strictness"]
    return levels.get(name) or levels.get(DEFAULT_STRICTNESS) or next(iter(levels.values()))


def strictness_params_2d(name: str | None) -> dict:
    """Deprecated alias. There is only one descriptor space now; kept so
    callers written against the old 2D/3D split keep working."""
    return strictness_params(name)


# ---------- Descriptor ("visually similar": normalizes camera distance and
# translation while preserving viewpoint so standing/sitting/front/side stay
# distinct; half-body shots remain comparable whenever shoulders show) ----------

# Discrete quality discounts for degraded anchor fallbacks (intentionally not
# exposed in config/pose_config.yaml like tunable thresholds).
_HALF_BODY_CENTER_FACTOR = 0.7   # neck used instead of hip center (hips hidden)
_HALF_BODY_SCALE_FACTOR = 0.7    # shoulder width used instead of torso length
_CORE_MEAN_CENTER_FACTOR = 0.4   # fallback to centroid of visible core joints


def _core_center_2d(pts: np.ndarray, vis: np.ndarray, vis_th: float):
    """Return ``(center, quality_factor)``, or None if no core joint is visible.

    Prefers hip center, then neck (key path for half-body shots), then centroid
    of visible core joints. Hip center and neck are real Halpe-26 joints."""
    if vis[HIP_C] > vis_th:
        return pts[HIP_C], 1.0
    if vis[L_HIP] > vis_th and vis[R_HIP] > vis_th:
        return (pts[L_HIP] + pts[R_HIP]) / 2.0, 1.0
    if vis[NECK] > vis_th:
        return pts[NECK], _HALF_BODY_CENTER_FACTOR
    if vis[L_SH] > vis_th and vis[R_SH] > vis_th:
        return (pts[L_SH] + pts[R_SH]) / 2.0, _HALF_BODY_CENTER_FACTOR
    visible = [j for j in CORE_JOINTS if vis[j] > vis_th]
    if not visible:
        return None
    return pts[visible].mean(axis=0), _CORE_MEAN_CENTER_FACTOR


def build_descriptor_2d(kp2d: np.ndarray, vis: np.ndarray, aspect: float) -> tuple | None:
    """Build a 2D pose descriptor from normalized Halpe-26 keypoints.

    ``kp2d``: (26, 2) normalized image coordinates; ``vis``: (26,) keypoint
    confidences; ``aspect``: image width / height. Returns ``(desc (14, 2),
    bone_conf (14,), quality)`` or None when degenerate.

    Deliberately preserves viewpoint (front vs. side stays distinct), removing
    only translation (center) and scale (torso length). Multiplies ``x`` by
    ``aspect`` first so non-square images do not distort bone angles."""
    if aspect is None or aspect <= 0:
        aspect = 1.0
    cfg = config()
    vis_th = float(cfg["visibility_threshold"])
    pts = np.array(kp2d, dtype=np.float64)[:, :2].copy()
    pts[:, 0] *= aspect

    center = _core_center_2d(pts, vis, vis_th)
    if center is None:
        return None
    c, center_factor = center
    pts = pts - c

    scale_factor = 1.0
    if vis[HIP_C] > vis_th and vis[NECK] > vis_th:
        torso = float(np.linalg.norm(pts[NECK] - pts[HIP_C]))
    elif vis[L_SH] > vis_th and vis[R_SH] > vis_th:
        torso = float(np.linalg.norm(pts[L_SH] - pts[R_SH]))   # shoulder width fallback
        scale_factor = _HALF_BODY_SCALE_FACTOR
    else:
        return None   # no usable scale anchor
    if torso < _TORSO_EPS:
        return None
    pts = pts / torso

    desc = np.zeros((N_BONES, 2), dtype=np.float32)
    conf = np.zeros(N_BONES, dtype=np.float32)
    for i, (a, b) in enumerate(BONES):
        v = pts[b] - pts[a]
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            desc[i] = (v / n).astype(np.float32)
            conf[i] = min(float(vis[a]), float(vis[b]))
        # else: degenerate bone length -> leave conf 0 so matching masks it out
    quality = float(np.mean(vis[CORE_JOINTS])) * center_factor * scale_factor
    return desc, conf, quality


def _mirror_keypoints_2d(kp2d: np.ndarray) -> np.ndarray:
    """Mirror keypoints by swapping left/right indices AND reflecting x around
    the image midline. In normalized image coordinates (x in [0, 1]), reflection
    is ``x' = 1 - x``, not ``x' = -x``."""
    m = np.array(kp2d, dtype=np.float64)[SYM].copy()
    m[:, 0] = 1.0 - m[:, 0]
    return m


def build_instance_2d(kp2d: np.ndarray, vis: np.ndarray, aspect: float) -> dict | None:
    built = build_descriptor_2d(kp2d, vis, aspect)
    if built is None:
        return None
    desc, conf, quality = built
    m_kp2d = _mirror_keypoints_2d(kp2d)
    m_vis = vis[SYM]
    built_m = build_descriptor_2d(m_kp2d, m_vis, aspect)
    if built_m is None:
        return None
    desc_m, _, _ = built_m   # mirrored conf is conf[MIRROR_BONE_PERM]; no need to store separately
    return {"desc2d": desc, "desc2d_mirror": desc_m, "conf2d": conf, "quality2d": quality}


# ---------- Distance (region-weighted + occlusion uncertainty) ----------

def _joint_angle_components(D: np.ndarray, C: np.ndarray,
                            q: np.ndarray, qc: np.ndarray,
                            vis_th: float) -> dict:
    """Relative-angle error, requiring BOTH bones in BOTH people.

    A common rotation cancels here; the bone direction term still separates
    upright from lying down. Circular differences wrap at +/-180 degrees.
    """
    first = [r[1] for r in POSE_RELATIONS]
    second = [r[2] for r in POSE_RELATIONS]
    weights = np.array([r[3] for r in POSE_RELATIONS])

    def angles(vectors):
        a, b = vectors[..., first, :], vectors[..., second, :]
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        dot = np.sum(a * b, axis=-1)
        return np.arctan2(cross, dot)

    confidence = np.minimum(
        np.minimum(C[:, first], C[:, second]),
        np.minimum(qc[first], qc[second])[None, :])
    valid = confidence > vis_th
    delta = angles(D) - angles(q)[None, :]
    errors = np.abs(np.arctan2(np.sin(delta), np.cos(delta))) / np.pi
    effective_weights = np.where(valid, confidence * weights, 0.0)
    distance = np.sqrt(
        np.sum(effective_weights * errors ** 2, axis=1)
        / np.maximum(effective_weights.sum(axis=1), 1e-9))
    return {"distance": distance, "errors": errors, "valid": valid,
            "confidence": confidence, "matched": valid.sum(axis=1)}


def _masked_distance_components(D: np.ndarray, C: np.ndarray,
                                q: np.ndarray, qc: np.ndarray,
                                vis_th: float, min_bones: int) -> dict:
    """Bone directions + relative joint angles + occlusion uncertainty."""
    valid = (C > vis_th) & (qc[None, :] > vis_th)
    matched_bones = valid.sum(axis=1)
    weights = _bone_weights()

    dots = np.clip(np.einsum("nbk,bk->nb", D, q), -1.0, 1.0)
    bone_error = np.clip((1.0 - dots) / 2.0, 0.0, 1.0)
    confidence = np.minimum(C, qc[None, :])
    matched_weights = np.where(valid, confidence * weights[None, :], 0.0)
    weight_sum = matched_weights.sum(axis=1)
    raw_distance = np.sqrt(
        (matched_weights * np.square(bone_error)).sum(axis=1)
        / np.maximum(weight_sum, 1e-9))

    # Coverage is asymmetric on purpose. An occluded query may match a full
    # target without penalty; a full query against an occluded target is kept
    # but ranked with less confidence.
    query_weights = np.where(qc > vis_th, qc * weights, 0.0)
    query_weight_sum = float(query_weights.sum())
    if query_weight_sum > 1e-9:
        coverage = (valid * query_weights[None, :]).sum(axis=1) / query_weight_sum
    else:
        coverage = np.zeros(len(D), dtype=np.float64)

    missing_penalty = float(config().get("missing_bone_penalty", 0.20))
    occlusion_penalty = missing_penalty * (1.0 - coverage)
    joints = _joint_angle_components(D, C, q, qc, vis_th)
    joint_penalty = float(config().get("joint_angle_weight", 0.25)) * joints["distance"]
    distance = np.clip(
        raw_distance + joint_penalty + occlusion_penalty, 0.0, 1.0)
    invalid = matched_bones < min_bones
    distance[invalid] = np.inf
    raw_distance[invalid] = np.inf
    return {
        "distance": distance,
        "raw_distance": raw_distance,
        "coverage": coverage,
        "matched_bones": matched_bones,
        "joint_distance": joints["distance"],
        "joint_penalty": joint_penalty,
        "matched_relations": joints["matched"],
        "occlusion_penalty": occlusion_penalty,
    }


def masked_distance(D: np.ndarray, C: np.ndarray, q: np.ndarray, qc: np.ndarray,
                    vis_th: float, min_bones: int) -> np.ndarray:
    """Return the occlusion-aware, anatomy-weighted pose distance."""
    return _masked_distance_components(
        D, C, q, qc, vis_th, min_bones)["distance"]


def distance_to_all_details(q_desc: np.ndarray, q_desc_m: np.ndarray,
                            q_conf: np.ndarray, D: np.ndarray, C: np.ndarray,
                            vis_th: float, min_bones: int) -> dict:
    """Return best normal/mirrored distance and compact decision diagnostics."""
    normal = _masked_distance_components(
        D, C, q_desc, q_conf, vis_th, min_bones)
    mirrored = _masked_distance_components(
        D, C, q_desc_m, q_conf[MIRROR_BONE_PERM], vis_th, min_bones)
    use_mirror = mirrored["distance"] < normal["distance"]
    return {**{key: np.where(use_mirror, mirrored[key], normal[key])
               for key in normal}, "mirrored": use_mirror}


def distance_to_all(q_desc: np.ndarray, q_desc_m: np.ndarray, q_conf: np.ndarray,
                    D: np.ndarray, C: np.ndarray,
                    vis_th: float, min_bones: int) -> np.ndarray:
    """Return the smaller normal/mirrored pose distance."""
    return distance_to_all_details(
        q_desc, q_desc_m, q_conf, D, C, vis_th, min_bones)["distance"]


# ---------- In-memory cache ----------

_mat_lock = threading.Lock()
_mat_cache: dict | None = None
_video_mat_cache: dict | None = None


def invalidate_cache() -> None:
    global _mat_cache, _video_mat_cache
    with _mat_lock:
        _mat_cache = None
        _video_mat_cache = None
    # Clothing vectors are keyed on pose_instances.id, which re-detection
    # reissues, so the neighborhood matrices go stale with the pose matrix.
    from . import search
    search.invalidate_region_cache()


def _load_pose_matrix(sql: str, *, is_video: bool) -> dict:
    rows = db.query(sql)
    n = len(rows)
    orientation_fields = [_stored_orientation_fields(r) for r in rows]
    cache: dict = {
        "inst_ids": [int(r["id"]) for r in rows],
        "bboxes": [r["bbox"] for r in rows],
        "orientations": [item[0] for item in orientation_fields],
        "orientation_confidences": np.array(
            [item[1] for item in orientation_fields], dtype=np.float32),
        "orientation_reasons": [item[2] for item in orientation_fields],
        "head_facings": [r["head_facing"] or FACING_UNKNOWN for r in rows],
        "head_facing_confidences": np.array(
            [float(r["head_facing_confidence"] or 0.0) for r in rows],
            dtype=np.float32),
        "D": np.zeros((n, N_BONES, 2), dtype=np.float32),
        "Dm": np.zeros((n, N_BONES, 2), dtype=np.float32),
        "C": np.zeros((n, N_BONES), dtype=np.float32),
        "Q": np.array([r["quality2d"] for r in rows], dtype=np.float32),
    }
    if is_video:
        cache["frames"] = [(int(r["video_id"]), float(r["ts"])) for r in rows]
    else:
        cache["image_ids"] = np.array([r["image_id"] for r in rows], dtype=np.int64)
    for i, r in enumerate(rows):
        cache["D"][i] = util.from_f32_blob(r["desc2d"], (N_BONES, 2))
        cache["Dm"][i] = util.from_f32_blob(r["desc2d_mirror"], (N_BONES, 2))
        cache["C"][i] = util.from_f32_blob(r["conf2d"])
    return cache


def pose_matrix() -> dict:
    """All photo pose instances: ``{inst_ids, image_ids, D (N,14,2), Dm,
    C (N,14), Q (N,), orientations/confidences, head_facings/confidences}``.
    Brute-force matching is millisecond-scale for thousands of instances."""
    global _mat_cache
    with _mat_lock:
        if _mat_cache is None:
            _mat_cache = _load_pose_matrix(
                """SELECT p.id, p.image_id, p.desc2d, p.desc2d_mirror,
                          p.conf2d, p.quality2d, p.bbox,
                          p.orientation, p.orientation_confidence, p.orientation_reason,
                          p.head_facing, p.head_facing_confidence
                   FROM pose_instances p JOIN images i ON i.id = p.image_id
                   WHERE i.missing = 0 ORDER BY p.id""",
                is_video=False,
            )
        return _mat_cache


def video_pose_matrix() -> dict:
    """Same as ``pose_matrix()``, for pose instances on sampled video frames."""
    global _video_mat_cache
    with _mat_lock:
        if _video_mat_cache is None:
            _video_mat_cache = _load_pose_matrix(
                """SELECT p.id, p.video_id, p.ts, p.desc2d, p.desc2d_mirror,
                          p.conf2d, p.quality2d, p.bbox,
                          p.orientation, p.orientation_confidence, p.orientation_reason,
                          p.head_facing, p.head_facing_confidence
                   FROM video_pose_instances p JOIN videos v ON v.id = p.video_id
                   WHERE v.missing = 0 AND """ + db.not_reference_frame("p") + """
                   ORDER BY p.video_id, p.ts, p.person_idx""",
                is_video=True,
            )
        return _video_mat_cache


# ---------- Similar pose search ----------

def _stored_orientation_fields(row) -> tuple[str, float, str]:
    """Read the persisted view direction.

    Every indexed row now carries one: orientation is computed during
    detection from image-plane geometry alone, so there is no longer a
    "recompute it from the stored 3D landmarks" fallback path.
    """
    label = row["orientation"] or ORIENTATION_UNKNOWN
    confidence = float(row["orientation_confidence"] or 0.0)
    reason = row["orientation_reason"] or ""
    if label != ORIENTATION_UNKNOWN and confidence > 0.0:
        return label, confidence, reason
    return ORIENTATION_UNKNOWN, 0.0, reason or "direction not indexed"


def _query_pose_instances(table: str, where_sql: str, params: tuple,
                          strictness: str | None, empty_msg: str,
                          low_q_msg: str, *, check_any_msg: str | None = None
                          ) -> tuple[list | None, str | None]:
    min_q = float(strictness_params(strictness)["min_quality"])
    if check_any_msg is not None:
        any_rows = db.query(f"SELECT 1 FROM {table} WHERE {where_sql}", params)
        if not any_rows:
            return None, check_any_msg
    q_rows = db.query(
        "SELECT id, desc2d d, desc2d_mirror dm, conf2d c, quality2d q, "
        "orientation, orientation_confidence, orientation_reason "
        f"FROM {table} WHERE {where_sql} ORDER BY quality2d DESC",
        params)
    if not q_rows:
        return None, empty_msg
    # Use only query instances above the quality threshold to avoid spreading
    # detection noise; looser strictness presets lower min_quality.
    q_use = [r for r in q_rows if r["q"] >= min_q]
    if not q_use:
        return None, low_q_msg
    return q_use, None


def _query_instances(image_id: int, strictness: str | None
                     ) -> tuple[list | None, str | None]:
    """Usable (above-threshold) pose instances for a query image, or ``(None, reason)``.

    Shared by photo and video-frame matching so query usability never diverges."""
    return _query_pose_instances(
        "pose_instances", "image_id=?", (image_id,), strictness,
        tr("這張圖沒有可用的姿態資料"),
        tr("這張圖的人物姿態信心太低,請改用較清楚的圖片或較寬模式"),
        check_any_msg=tr("這張圖沒有偵測到人物姿態"))


def _query_frame_instances(video_id: int, ts: float, strictness: str | None
                           ) -> tuple[list | None, str | None]:
    """Usable (above-threshold) pose instances for a video timestamp, or ``(None, reason)``.

    Frame counterpart of ``_query_instances``, reading ``video_pose_instances``
    and sharing all thresholds and distance logic (frames are keyed by
    ``(video_id, ts)``, not row ID)."""
    return _query_pose_instances(
        "video_pose_instances", "video_id=? AND ts=?",
        (int(video_id), float(ts)), strictness,
        tr("這一幀沒有偵測到人物姿態"),
        tr("這一幀的人物姿態信心太低,請改用較寬模式"))


def _accumulate_pose_distances(q_use: list, mat: dict, strictness: str | None,
                               *, with_diagnostics: bool = False,
                               skip_invalid: bool = False
                               ) -> tuple[np.ndarray, dict | None]:
    """Shared distance & orientation-penalty accumulator across image/frame queries."""
    cfg = config()
    sp = strictness_params(strictness)
    vis_th = float(cfg["visibility_threshold"])
    min_bones = int(sp["min_bones"])
    min_q = float(sp["min_quality"])
    D, C, Q = mat["D"], mat["C"], mat["Q"]

    n = D.shape[0]
    best = np.full(n, np.inf)
    diagnostics = None
    if with_diagnostics:
        diagnostics = {
            "raw_distance": np.full(n, np.inf),
            "joint_distance": np.zeros(n),
            "joint_penalty": np.zeros(n),
            "matched_relations": np.zeros(n, dtype=np.int16),
            "occlusion_penalty": np.zeros(n),
            "coverage": np.zeros(n, dtype=np.float64),
            "matched_bones": np.zeros(n, dtype=np.int16),
            "mirrored": np.zeros(n, dtype=bool),
            "query_quality": np.zeros(n, dtype=np.float64),
            "orientation_penalty": np.zeros(n, dtype=np.float64),
            "orientation_conflict": np.zeros(n, dtype=bool),
            "query_orientation": np.full(n, ORIENTATION_UNKNOWN, dtype=object),
            "query_orientation_confidence": np.zeros(n, dtype=np.float64),
            "query_instance_id": np.zeros(n, dtype=np.int64),
            "query_index": np.full(n, -1, dtype=np.int16),
        }

    for qi, r in enumerate(q_use):
        try:
            qd = util.from_f32_blob(r["d"]).reshape(N_BONES, 2)
            qm = util.from_f32_blob(r["dm"]).reshape(N_BONES, 2)
            qc = util.from_f32_blob(r["c"])
        except (TypeError, ValueError):
            if skip_invalid:
                continue
            raise
        q_orientation, q_orientation_confidence, _ = _stored_orientation_fields(r)
        current = distance_to_all_details(qd, qm, qc, D, C, vis_th, min_bones)
        penalties, conflicts = orientation_penalties(
            q_orientation, q_orientation_confidence,
            mat["orientations"], mat["orientation_confidences"])
        distance = np.where(
            np.isfinite(current["distance"]),
            np.minimum(current["distance"] + penalties, 1.0),
            np.inf)
        if not with_diagnostics:
            best = np.minimum(best, distance)
            continue
        better = distance < best
        best = np.where(better, distance, best)
        for key in ("raw_distance", "coverage", "matched_bones", "mirrored",
                    "joint_distance", "joint_penalty", "matched_relations",
                    "occlusion_penalty"):
            diagnostics[key] = np.where(
                better, current[key], diagnostics[key])
        q_val = r["q"] if "q" in r.keys() else r["quality"]
        diagnostics["query_quality"] = np.where(
            better, float(q_val), diagnostics["query_quality"])
        diagnostics["orientation_penalty"] = np.where(
            better, penalties, diagnostics["orientation_penalty"])
        diagnostics["orientation_conflict"] = np.where(
            better, conflicts, diagnostics["orientation_conflict"])
        diagnostics["query_orientation"] = np.where(
            better, q_orientation, diagnostics["query_orientation"])
        diagnostics["query_orientation_confidence"] = np.where(
            better, q_orientation_confidence,
            diagnostics["query_orientation_confidence"])
        diagnostics["query_instance_id"] = np.where(
            better, int(r["id"]), diagnostics["query_instance_id"])
        diagnostics["query_index"] = np.where(
            better, qi, diagnostics["query_index"])

    # Exclude candidates below the quality threshold (same rule for photos and videos).
    best[Q < min_q] = np.inf
    return best, diagnostics


def _best_distances(q_use: list, mat: dict, strictness: str | None) -> np.ndarray:
    """Minimum distance ``(N,)`` from query instances to a pose matrix.

    Shared across all four photo/video query-candidate combinations so
    orientation penalties, ``min_bones``, and ``min_quality`` live in one place.
    ``max_distance`` is applied by callers according to entry strictness."""
    best, _ = _accumulate_pose_distances(
        q_use, mat, strictness, with_diagnostics=False)
    return best


def _pose_best_distances(image_id: int, strictness: str | None, space: str
                         ) -> tuple[np.ndarray | None, dict | None, str | None]:
    """Shared core for ``similar_by_pose`` and ``similarity_scores``: returns
    minimum distance ``(N,)`` against ``pose_matrix()`` for ``image_id``.

    Applies ``min_quality`` consistently to exclude unreliable detections;
    callers apply ``max_distance`` per strictness. Returns ``(None, None, message)``
    when nothing is searchable."""
    q_use, message = _query_instances(image_id, strictness)
    if not q_use:
        return None, None, message

    mat = pose_matrix()
    if not mat["inst_ids"]:
        return None, None, tr("尚未建立姿態索引")

    best, diagnostics = _accumulate_pose_distances(
        q_use, mat, strictness, with_diagnostics=True)
    return best, mat, None, diagnostics


def _dino_pair_metrics(pairs: list[dict]) -> tuple[list[dict], dict]:
    model = visual_model.active_key()
    meta = {
        "enabled": model is not None,
        "available": False,
        "model": model,
        "dino_weight": DINO_CLS_WEIGHT,
        "pose_weight": 1.0 - DINO_CLS_WEIGHT,
        "coverage": 0.0,
    }
    if model is None:
        meta["message"] = tr("DINOv2 已關閉；純骨架結果仍可使用")
        return [], meta
    if not pairs:
        meta["message"] = tr("沒有可比較的骨架候選")
        return [], meta

    instance_ids = sorted({
        int(instance_id)
        for pair in pairs
        for instance_id in (pair["query_instance_id"],
                            pair["candidate_instance_id"])
        if int(instance_id) > 0
    })
    vectors = {}
    if instance_ids:
        rows = util.query_in_chunks(
            "SELECT pose_instance_id, vector FROM pose_dino_embeddings "
            "WHERE model=? AND pose_instance_id IN ({holes})",
            instance_ids, prefix_args=(model,))
        for row in rows:
            vector = util.l2_normalize(util.from_f32_blob(row["vector"]))
            if vector.size:
                vectors[int(row["pose_instance_id"])] = vector

    out = []
    available = 0
    for pair in pairs:
        pose_score = float(pair["pose_score"])
        q = vectors.get(int(pair["query_instance_id"]))
        c = vectors.get(int(pair["candidate_instance_id"]))
        dino_similarity = None
        hybrid_score = pose_score
        if q is not None and c is not None and q.shape == c.shape:
            dino_similarity = float(np.clip(np.dot(q, c), -1.0, 1.0))
            dino_score = (dino_similarity + 1.0) / 2.0
            hybrid_score = ((1.0 - DINO_CLS_WEIGHT) * pose_score
                            + DINO_CLS_WEIGHT * dino_score)
            available += 1
        out.append({
            "dino_available": dino_similarity is not None,
            "dino_similarity": (round(dino_similarity, 4)
                                if dino_similarity is not None else None),
            "hybrid_score": round(hybrid_score, 4),
        })

    meta["available"] = available > 0
    meta["coverage"] = round(available / len(pairs), 3)
    if available == 0:
        meta["message"] = tr("人物裁切 DINO 尚未建立；請重新執行姿態索引")
    elif available < len(pairs):
        meta["message"] = tr("人物裁切 DINO 覆蓋 {available}/{total} 個候選",
                             available=available, total=len(pairs))
    else:
        meta["message"] = tr("相同骨架候選集，以人物裁切 DINO CLS 輔助重新排序")
    return out, meta


def similar_by_pose(image_id: int, strictness: str | None, limit: int = 60,
                    space: str = POSE_SPACE) -> dict:
    """Multi-person matching: tests every query instance and keeps the closest
    match per target image, returning ``hit_bbox`` so the UI can highlight it.

    Both ``"pose"`` and ``"pose2d"`` map to the same descriptor space (legacy
    alias kept for old calls and bookmarks)."""
    match = _pose_best_distances(image_id, strictness, space)
    best, mat, message = match[:3]
    diagnostics = match[3] if len(match) > 3 else None
    if best is None:
        _metrics, dino_comparison = _dino_pair_metrics([])
        return {"total": 0, "items": [], "hybrid_items": [],
                "dino_comparison": dino_comparison, "message": message}
    sp = strictness_params(strictness)
    max_d = float(sp["max_distance"])
    Q = mat["Q"]

    # Show each multi-person image once using the closest matching instance.
    per_image: dict[int, tuple[float, int]] = {}
    for i, img_id in enumerate(mat["image_ids"]):
        img_id = int(img_id)
        if img_id == image_id or not np.isfinite(best[i]) or best[i] > max_d:
            continue
        if img_id not in per_image or best[i] < per_image[img_id][0]:
            per_image[img_id] = (float(best[i]), i)

    ranked = sorted(per_image.items(), key=lambda kv: kv[1][0])[:limit]
    ids = [img_id for img_id, _ in ranked]
    meta = util.hydrate_image_meta(ids, "id, path, width, height", where="")
    items, pairs = [], []
    for skeleton_rank, (img_id, (dist, i)) in enumerate(ranked, 1):
        m = meta.get(img_id)
        if m is None:
            continue
        items.append({
            "id": img_id, "path": m["path"],
            "name": util.basename(m["path"]),
            "width": m["width"], "height": m["height"],
            "score": round(1.0 - dist, 4),
            "explain": {"pose_distance": round(dist, 4), "space": space,
                        "skeleton_rank": skeleton_rank,
                        "hit_instance_id": int(mat["inst_ids"][i]),
                        "ranking": "skeleton",
                        "strictness": strictness or DEFAULT_STRICTNESS,
                        "hit_bbox": json.loads(mat["bboxes"][i]) if mat["bboxes"][i] else None,
                        "hit_quality": round(float(Q[i]), 3),
                        "raw_pose_distance": round(
                            float(diagnostics["raw_distance"][i]), 4),
                        "occlusion_penalty": round(
                            float(diagnostics["occlusion_penalty"][i]), 4),
                        "joint_distance": round(float(diagnostics["joint_distance"][i]), 4),
                        "joint_penalty": round(float(diagnostics["joint_penalty"][i]), 4),
                        "matched_relations": int(diagnostics["matched_relations"][i]),
                        "query_coverage": round(
                            float(diagnostics["coverage"][i]), 3),
                        "matched_bones": int(diagnostics["matched_bones"][i]),
                        "mirrored": bool(diagnostics["mirrored"][i]),
                        "query_quality": round(
                            float(diagnostics["query_quality"][i]), 3),
                        "query_orientation": diagnostics["query_orientation"][i],
                        "query_orientation_confidence": round(
                            float(diagnostics["query_orientation_confidence"][i]), 3),
                        "candidate_orientation": mat["orientations"][i],
                        "candidate_orientation_confidence": round(
                            float(mat["orientation_confidences"][i]), 3),
                        "orientation_penalty": round(
                            float(diagnostics["orientation_penalty"][i]), 3),
                        "orientation_conflict": bool(
                            diagnostics["orientation_conflict"][i])},
        })
        pairs.append({
            "query_instance_id": int(diagnostics["query_instance_id"][i]),
            "candidate_instance_id": int(mat["inst_ids"][i]),
            "pose_score": 1.0 - dist,
        })

    dino_metrics, dino_comparison = _dino_pair_metrics(pairs)
    hybrid_items = []
    if dino_comparison["available"]:
        for item, metric in zip(items, dino_metrics):
            hybrid = {
                **item,
                **metric,
                "score": metric["hybrid_score"],
                "explain": {**item["explain"], **metric, "ranking": "hybrid"},
            }
            hybrid_items.append(hybrid)
        hybrid_items.sort(key=lambda item: item["score"], reverse=True)
        for hybrid_rank, item in enumerate(hybrid_items, 1):
            item["hybrid_rank"] = hybrid_rank
            item["explain"]["hybrid_rank"] = hybrid_rank
    return {
        "total": len(items),
        "items": items,
        "hybrid_items": hybrid_items,
        "dino_comparison": dino_comparison,
    }


def _debug_image_row(image_id: int) -> dict | None:
    rows = db.query(
        "SELECT id, path, width, height, size, mtime FROM images WHERE id=?",
        (image_id,))
    return dict(rows[0]) if rows else None


def _debug_keypoints(blob, shape: tuple[int, ...]) -> list | None:
    if not blob:
        return None
    try:
        return util.from_f32_blob(blob).reshape(shape).round(5).tolist()
    except (TypeError, ValueError):
        return None


def _debug_instance_row(instance_id: int) -> dict | None:
    rows = db.query(
        "SELECT id, image_id, person_idx, bbox, quality2d, kp2d, "
        "orientation, orientation_confidence, orientation_reason, "
        "head_facing, head_facing_confidence "
        "FROM pose_instances WHERE id=?", (instance_id,))
    if not rows:
        return None
    r = rows[0]
    orientation, orientation_confidence, orientation_reason = _stored_orientation_fields(r)
    return {
        "instance_id": int(r["id"]), "image_id": int(r["image_id"]),
        "person_idx": int(r["person_idx"]),
        "bbox": json.loads(r["bbox"]) if r["bbox"] else None,
        "quality": round(float(r["quality2d"]), 3),
        "kp2d": _debug_keypoints(r["kp2d"], (N_KEYPOINTS, 3)),
        "orientation": orientation,
        "orientation_confidence": round(orientation_confidence, 3),
        "orientation_reason": orientation_reason,
        "head_facing": r["head_facing"] or FACING_UNKNOWN,
        "head_facing_confidence": round(float(r["head_facing_confidence"] or 0.0), 3),
        "hip_facing": hip_facing(orientation),
    }


def _debug_bone_rows(D: np.ndarray, C: np.ndarray, q: np.ndarray,
                     qc: np.ndarray, candidate_index: int,
                     vis_th: float) -> list[dict]:
    weights = _bone_weights()
    row = D[candidate_index]
    conf = C[candidate_index]
    valid = (conf > vis_th) & (qc > vis_th)
    dots = np.clip(np.einsum("bk,bk->b", row, q), -1.0, 1.0)
    errors = np.clip((1.0 - dots) / 2.0, 0.0, 1.0)
    out = []
    for i, ((name, group), weight) in enumerate(zip(BONE_DEBUG_LABELS, weights)):
        confidence = float(min(conf[i], qc[i]))
        out.append({
            "index": i, "name": name, "group": group,
            "weight": round(float(weight), 3),
            "query_confidence": round(float(qc[i]), 3),
            "candidate_confidence": round(float(conf[i]), 3),
            "confidence": round(confidence, 3),
            "error": round(float(errors[i]), 4) if valid[i] else None,
            "matched": bool(valid[i]),
        })
    return out


def debug_by_pose(image_id: int, strictness: str | None = None,
                  space: str = POSE_SPACE, limit: int = 24) -> dict:
    """Return inspectable pair data for the pose comparison UI.

    Unlike similar_by_pose, this keeps the nearest rejected candidates too;
    seeing why a pose missed the selected cutoff is the point of this endpoint.
    """
    if space not in POSE_SPACE_ALIASES:
        raise ValueError("space must be 'pose' or 'pose2d'")
    query_image = _debug_image_row(image_id)
    if query_image is None:
        raise ValueError("image not found")
    cfg = config()
    sp = strictness_params(strictness)
    vis_th = float(cfg["visibility_threshold"])
    min_q = float(sp["min_quality"])
    min_bones = int(sp["min_bones"])
    q_rows = db.query(
        "SELECT id, person_idx, bbox, desc2d d, desc2d_mirror dm, "
        "conf2d c, quality2d quality, kp2d, orientation, "
        "orientation_confidence, orientation_reason, "
        "head_facing, head_facing_confidence FROM pose_instances "
        "WHERE image_id=? ORDER BY person_idx", (image_id,))
    if not q_rows:
        return {"total": 0, "candidates": [],
                "message": "這張圖沒有可用的姿態資料"}
    q_rows = [r for r in q_rows if float(r["quality"]) >= min_q]
    if not q_rows:
        return {"total": 0, "candidates": [], "message":
                "這張圖的人物姿態信心太低,請改用較清楚的圖片或較寬模式"}

    mat = pose_matrix()
    if not mat["inst_ids"]:
        return {"total": 0, "candidates": [], "message": "尚未建立姿態索引"}
    D, C = mat["D"], mat["C"]
    best, diagnostics = _accumulate_pose_distances(
        q_rows, mat, strictness, with_diagnostics=True, skip_invalid=True)
    best_raw = diagnostics["raw_distance"]
    best_coverage = diagnostics["coverage"]
    best_matched = diagnostics["matched_bones"]
    best_mirror = diagnostics["mirrored"]
    best_query = diagnostics["query_index"]
    best_orientation_penalty = diagnostics["orientation_penalty"]
    best_orientation_conflict = diagnostics["orientation_conflict"]
    finite = [(float(best[i]), i) for i in range(len(best))
              if np.isfinite(best[i]) and int(mat["image_ids"][i]) != image_id]
    finite.sort(key=lambda x: x[0])
    candidates = []
    seen_images = set()
    max_candidates = max(1, min(int(limit), 60))
    for distance, i in finite:
        hit_id = int(mat["image_ids"][i])
        if hit_id in seen_images or len(candidates) >= max_candidates:
            continue
        seen_images.add(hit_id)
        q_idx = int(best_query[i])
        if q_idx < 0:
            continue
        qr = q_rows[q_idx]
        qd = util.from_f32_blob(qr["d"]).reshape(N_BONES, 2)
        qm = util.from_f32_blob(qr["dm"]).reshape(N_BONES, 2)
        qc = util.from_f32_blob(qr["c"])
        mirrored = bool(best_mirror[i])
        compare_q = qm if mirrored else qd
        compare_qc = qc[MIRROR_BONE_PERM] if mirrored else qc
        bones = _debug_bone_rows(D, C, compare_q, compare_qc, i, vis_th)
        # Recompute only the selected pair for the inspection rows. Search
        # keeps compact arrays instead of retaining an N x relations payload.
        components = _masked_distance_components(
            D[i:i + 1], C[i:i + 1], compare_q, compare_qc, vis_th, min_bones)
        joints = _joint_angle_components(
            D[i:i + 1], C[i:i + 1], compare_q, compare_qc, vis_th)
        relations = [{
            "index": ri, "name": name, "weight": weight,
            "matched": bool(joints["valid"][0, ri]),
            "confidence": round(float(joints["confidence"][0, ri]), 3),
            "error_degrees": round(float(joints["errors"][0, ri]) * 180, 1)
            if joints["valid"][0, ri] else None,
        } for ri, (name, _a, _b, weight) in enumerate(POSE_RELATIONS)]
        image = _debug_image_row(hit_id)
        instance = _debug_instance_row(int(mat["inst_ids"][i]))
        if image is None or instance is None:
            continue
        instance.update({
            "distance": round(distance, 4),
            "skeleton_rank": len(candidates) + 1,
            "query_instance_id": int(qr["id"]),
            "ranking": "skeleton",
            "raw_distance": round(float(best_raw[i]), 4),
            "joint_distance": round(float(components["joint_distance"][0]), 4),
            "joint_penalty": round(float(components["joint_penalty"][0]), 4),
            "matched_relations": int(components["matched_relations"][0]),
            "occlusion_penalty": round(float(components["occlusion_penalty"][0]), 4),
            "relations": relations,
            "coverage": round(float(best_coverage[i]), 3),
            "matched_bones": int(best_matched[i]),
            "mirrored": mirrored,
            "accepted": distance <= float(sp["max_distance"]),
            "query_person_idx": int(qr["person_idx"]),
            "query_quality": round(float(qr["quality"]), 3),
            "query_orientation": _stored_orientation_fields(qr)[0],
            "query_orientation_confidence": round(
                _stored_orientation_fields(qr)[1], 3),
            "orientation_penalty": round(float(best_orientation_penalty[i]), 3),
            "orientation_conflict": bool(best_orientation_conflict[i]),
            "bones": bones,
        })
        candidates.append({**image, **instance})
    pairs = [{
        "query_instance_id": candidate["query_instance_id"],
        "candidate_instance_id": candidate["instance_id"],
        "pose_score": 1.0 - candidate["distance"],
    } for candidate in candidates]
    dino_metrics, dino_comparison = _dino_pair_metrics(pairs)
    hybrid_candidates = []
    if dino_comparison["available"]:
        for candidate, metric in zip(candidates, dino_metrics):
            hybrid_candidates.append({
                **candidate,
                **metric,
                "ranking": "hybrid",
            })
        hybrid_candidates.sort(
            key=lambda candidate: candidate["hybrid_score"], reverse=True)
        for hybrid_rank, candidate in enumerate(hybrid_candidates, 1):
            candidate["hybrid_rank"] = hybrid_rank
    query_instances = []
    for r in q_rows:
        orientation, orientation_confidence, orientation_reason = (
            _stored_orientation_fields(r))
        query_instances.append({
            "id": int(r["id"]), "person_idx": int(r["person_idx"]),
            "bbox": json.loads(r["bbox"]) if r["bbox"] else None,
            "quality": round(float(r["quality"]), 3),
            "kp2d": _debug_keypoints(r["kp2d"], (N_KEYPOINTS, 3)),
            "orientation": orientation,
            "orientation_confidence": round(orientation_confidence, 3),
            "orientation_reason": orientation_reason,
            "head_facing": r["head_facing"] or FACING_UNKNOWN,
            "head_facing_confidence": round(
                float(r["head_facing_confidence"] or 0.0), 3),
            "hip_facing": hip_facing(orientation),
        })
    return {
        "query": {**query_image, "instances": query_instances},
        "space": space, "strictness": strictness or DEFAULT_STRICTNESS,
        "threshold": {"max_distance": float(sp["max_distance"]),
                       "min_bones": min_bones, "min_quality": min_q,
                       "visibility": vis_th,
                       "joint_angle_weight": float(cfg.get("joint_angle_weight", 0.25)),
                       "orientation_conflict_penalty": float(
                           _orientation_cfg("conflict_penalty", 0.15))},
        "bones": [{"index": i, "name": name, "group": group,
                   "weight": round(float(weight), 3)}
                  for i, ((name, group), weight) in enumerate(
                      zip(BONE_DEBUG_LABELS, _bone_weights()))],
        "total": len(candidates), "candidates": candidates,
        "hybrid_candidates": hybrid_candidates,
        "dino_comparison": dino_comparison,
    }



def _score_pose_targets(q_use: list, strictness: str | None,
                        *, is_frame: bool, exclude=None) -> dict:
    """Shared scorer for image or video-frame candidate targets."""
    mat = video_pose_matrix() if is_frame else pose_matrix()
    keys = mat["frames"] if is_frame else mat["inst_ids"]
    if not keys:
        return {}
    max_d = float(strictness_params(strictness)["max_distance"])
    best = _best_distances(q_use, mat, strictness)
    out: dict = {}
    targets = mat["frames"] if is_frame else mat["image_ids"]
    for i, target in enumerate(targets):
        key = target if is_frame else int(target)
        if key == exclude or not np.isfinite(best[i]) or best[i] > max_d:
            continue
        s = 1.0 - float(best[i])
        if s > out.get(key, -1.0):
            out[key] = s
    return out


def _frame_scores(q_use: list, strictness: str | None, exclude: tuple | None = None
                  ) -> dict[tuple[int, float], float]:
    """Query instances -> ``{(video_id, ts): 1 - distance}`` (best match per frame)."""
    return _score_pose_targets(q_use, strictness, is_frame=True, exclude=exclude)


def _image_scores(q_use: list, strictness: str | None, exclude: int | None = None
                  ) -> dict[int, float]:
    """Query instances -> ``{image_id: 1 - distance}`` (best match per image)."""
    return _score_pose_targets(q_use, strictness, is_frame=False, exclude=exclude)


def similarity_scores(image_id: int, space: str = POSE_SPACE,
                      strictness: str | None = None) -> dict[int, float]:
    """Library-wide image-level pose similarity scores for ``search.py``."""
    q_use, _message = _query_instances(image_id, strictness)
    if not q_use:
        return {}
    return _image_scores(q_use, strictness, exclude=image_id)


def video_frame_similarity_scores(image_id: int, strictness: str | None = None
                                  ) -> dict[tuple[int, float], float]:
    """Same as ``similarity_scores``, targeting video frames: ``{(video_id, ts): 1 - distance}``."""
    q_use, _message = _query_instances(image_id, strictness)
    if not q_use:
        return {}
    return _frame_scores(q_use, strictness)


def similarity_scores_from_frame(video_id: int, ts: float,
                                 strictness: str | None = None) -> dict[int, float]:
    """Pose similarity scores from a video frame against all library photos."""
    q_use, _message = _query_frame_instances(video_id, ts, strictness)
    if not q_use:
        return {}
    return _image_scores(q_use, strictness)


def video_frame_similarity_scores_from_frame(
        video_id: int, ts: float, strictness: str | None = None
) -> dict[tuple[int, float], float]:
    """Same as above, targeting other video frames (excluding the query frame)."""
    q_use, _message = _query_frame_instances(video_id, ts, strictness)
    if not q_use:
        return {}
    return _frame_scores(q_use, strictness,
                         exclude=(int(video_id), float(ts)))


# ---------- Person-level, untruncated entry points (composite search) ----------
#
# ``similarity_scores`` / ``video_frame_similarity_scores`` drop candidates
# beyond ``max_distance`` and collapse multiple people to one score per media
# item. Composite search needs every candidate person's own score without
# truncation so clothing, pose, and exposure can align on the same individual.
# Only ``max_distance`` is removed here; ``min_bones``, ``min_quality``, and
# orientation penalties remain unchanged.
#
# Keys are ``(scope, instance_id)`` because photo and video-frame instance IDs
# come from separate sequences; scope names match ``regions.SCOPE_*``.
SCOPE_POSE_INSTANCE = "pose_instance"
SCOPE_VIDEO_POSE_INSTANCE = "video_pose_instance"


def _instance_row(scope: str, instance_id: int):
    """Fetch one pose instance row (aliased like ``_query_instances``), or None."""
    table = ("pose_instances" if scope == SCOPE_POSE_INSTANCE
             else "video_pose_instances")
    rows = db.query(
        f"SELECT id, desc2d d, desc2d_mirror dm, conf2d c, quality2d q, "
        f"orientation, orientation_confidence, orientation_reason "
        f"FROM {table} WHERE id=?", (int(instance_id),))
    return rows[0] if rows else None


def instance_similarity_scores(instance_id: int, scope: str = SCOPE_POSE_INSTANCE,
                               strictness: str | None = None,
                               include_images: bool = True,
                               include_frames: bool = False
                               ) -> tuple[dict[tuple[str, int], float], str | None]:
    """Per-candidate-person pose scores for one query person, **without ``max_distance``**.

    Returns ``({(scope, candidate_instance_id): 1 - distance}, message)``.
    Incomparable candidates (insufficient shared bones or quality below
    threshold) are omitted as unknown rather than scored low; the query person
    is excluded. Non-None ``message`` means the query instance cannot be used
    as a pose reference (missing or low quality)."""
    if scope not in (SCOPE_POSE_INSTANCE, SCOPE_VIDEO_POSE_INSTANCE):
        raise ValueError(f"unknown pose instance scope: {scope!r}")
    row = _instance_row(scope, instance_id)
    if row is None:
        return {}, tr("找不到這個人物的姿態資料(可能已重新偵測)")
    min_q = float(strictness_params(strictness)["min_quality"])
    if float(row["q"]) < min_q:
        return {}, tr("這個人物的姿態信心太低,無法當作姿勢參考")
    out: dict[tuple[str, int], float] = {}
    sides = []
    if include_images:
        sides.append((SCOPE_POSE_INSTANCE, pose_matrix()))
    if include_frames:
        sides.append((SCOPE_VIDEO_POSE_INSTANCE, video_pose_matrix()))
    for side_scope, mat in sides:
        if not mat["inst_ids"]:
            continue
        best = _best_distances([row], mat, strictness)
        for i, cand_id in enumerate(mat["inst_ids"]):
            if side_scope == scope and int(cand_id) == int(instance_id):
                continue
            if not np.isfinite(best[i]):
                continue
            out[(side_scope, int(cand_id))] = 1.0 - float(best[i])
    return out, None


# ---------- Pose detection (RTMPose) ----------

_det_lock = threading.Lock()
_detect_run_lock = threading.Lock()
_det_state: dict = {}


def _model_path(name: str) -> Path:
    return RTM_MODEL_DIR / f"{name}.onnx"


def _ensure_model(name: str, progress_cb=None) -> Path:
    """Download an mmdeploy SDK zip and extract its ``end2end.onnx`` (first run only).

    Follows ``face.py``: write to ``.part``, validate every zip member stays
    inside the extraction root (zip-slip guard), verify SHA-256 digests, and
    move into place atomically so interruptions never leave partial files."""
    path = _model_path(name)
    if path.is_file() and path.stat().st_size > 0:
        # Also verify files already on disk (e.g. copied from an offline model pack).
        downloads.verify_installed(path, ONNX_SHA256[name], f"{name}.onnx")
        return path
    RTM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    archive = RTM_MODEL_DIR / f"{name}.zip.part"
    extract_root = RTM_MODEL_DIR / f"_{name}_extract"
    request = urllib.request.Request(
        MODEL_URLS[name], headers={"User-Agent": "OwnLens/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, \
                archive.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1 << 18)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress_cb and total:
                    progress_cb({"downloading": name,
                                 "pct": int(done / total * 100)})
        downloads.verify_sha256(archive, MODEL_SHA256[name], f"{name}.zip")
        if extract_root.exists():
            shutil.rmtree(extract_root)
        extract_root.mkdir(parents=True)
        with zipfile.ZipFile(archive) as zf:
            root = extract_root.resolve()
            for member in zf.infolist():
                target = (extract_root / member.filename).resolve()
                if root != target and root not in target.parents:
                    raise RuntimeError(f"unsafe path in {name} archive")
            zf.extractall(extract_root)
        found = next(extract_root.rglob("end2end.onnx"), None)
        if found is None:
            raise RuntimeError(f"{name} archive does not contain end2end.onnx")
        downloads.verify_sha256(found, ONNX_SHA256[name], f"{name}.onnx")
        shutil.move(str(found), str(path))
    finally:
        archive.unlink(missing_ok=True)
        if extract_root.exists():
            shutil.rmtree(extract_root, ignore_errors=True)
    return path


def model_ready(variant: str | None = None) -> bool:
    """True when both detector and pose model weights are present on disk."""
    variant = variant or str(config()["model_variant"])
    if variant not in POSE_VARIANTS:
        return False
    return all(_model_path(name).is_file()
               for name in (DETECTOR_MODEL, variant))


def _detector(progress_cb=None):
    """Singleton loader (YOLOX + RTMPose); rebuilds when config changes.

    Uses ``rtmlib`` rather than custom SimCC decoding so affine transforms and
    normalization match upstream exactly and never silently corrupt the index."""
    cfg = config()
    variant = str(cfg["model_variant"])
    if variant not in POSE_VARIANTS:
        raise RuntimeError(tr(
            "未知的姿態模型 {variant};config/pose_config.yaml 的 model_variant 必須是 {allowed}",
            variant=repr(variant), allowed=tr(" 或 ").join(POSE_VARIANTS)))
    try:
        from rtmlib import RTMPose, YOLOX
    except ImportError as exc:
        raise RuntimeError(
            tr("姿態偵測需要 rtmlib 套件,請執行 pip install -r requirements.txt")
        ) from exc
    util.prepare_ort_gpu()
    import onnxruntime as ort

    device = ("cuda" if "CUDAExecutionProvider" in ort.get_available_providers()
              else "cpu")
    key = (variant, device)
    with _det_lock:
        if _det_state.get("key") != key:
            det_path = _ensure_model(DETECTOR_MODEL, progress_cb)
            pose_path = _ensure_model(variant, progress_cb)
            _det_state["yolox"] = YOLOX(
                onnx_model=str(det_path), model_input_size=(416, 416),
                backend="onnxruntime", device=device)
            _det_state["rtmpose"] = RTMPose(
                onnx_model=str(pose_path), model_input_size=(192, 256),
                to_openpose=False, backend="onnxruntime", device=device)
            _det_state["key"] = key
        return _det_state["yolox"], _det_state["rtmpose"]


def person_boxes(detector, bgr: np.ndarray, min_confidence: float,
                 limit: int) -> np.ndarray:
    """YOLOX person boxes (pixel xyxy), sorted by descending confidence, up to ``limit``.

    Reads raw detection scores directly instead of calling ``detector(bgr)``
    because ``rtmlib`` hardcodes a 0.3 threshold for built-in-NMS ONNX models,
    which would ignore ``min_detection_confidence``."""
    img, ratio = detector.preprocess(bgr)
    outputs = np.asarray(detector.inference(img)[0])
    if outputs.ndim != 3 or outputs.shape[-1] != 5:
        raise RuntimeError(tr(
            "人框模型輸出格式非預期 {shape};應是內建 NMS 的 [1,N,5]",
            shape=outputs.shape))
    dets = outputs[0]
    scores = dets[:, 4]
    order = [i for i in np.argsort(-scores, kind="stable")
             if scores[i] >= min_confidence][:max(0, int(limit))]
    return (dets[order, :4] / ratio).astype(np.float32).reshape(-1, 4)


def detect_image(rgb: Image.Image, progress_cb=None) -> list[dict]:
    """Detect pose instances in an EXIF-oriented RGB image.

    Each instance includes descriptors (``desc2d``/``desc2d_mirror``/``conf2d``/
    ``quality2d``) and raw keypoints (``kp2d``). Instances without usable scale
    anchors are skipped."""
    detector, estimator = _detector(progress_cb)
    small = rgb.copy()
    small.thumbnail((DETECT_MAX_SIDE, DETECT_MAX_SIDE))  # speed only; keypoints are normalized
    # rtmlib follows cv2's BGR convention; only place needing channel swap.
    bgr = np.ascontiguousarray(np.asarray(small, dtype=np.uint8)[:, :, ::-1])
    height, width = bgr.shape[:2]
    if not width or not height:
        return []
    cfg = config()
    aspect = (rgb.width / rgb.height) if rgb.height else 1.0

    with _detect_run_lock:
        boxes = person_boxes(detector, bgr, float(cfg["min_detection_confidence"]),
                             int(cfg["num_poses"]))
        if len(boxes) == 0:
            return []
        keypoints, scores = estimator(bgr, bboxes=boxes)

    out = []
    for person_idx, (person_kp, person_sc) in enumerate(zip(keypoints, scores)):
        kp2d_xy = np.asarray(person_kp, dtype=np.float64)[:, :2].copy()
        kp2d_xy[:, 0] /= width      # normalize to 0..1 to match bbox/kp2d storage
        kp2d_xy[:, 1] /= height
        vis = np.asarray(person_sc, dtype=np.float64).reshape(-1)
        if len(vis) < N_KEYPOINTS or len(kp2d_xy) < N_KEYPOINTS:
            continue

        inst = build_instance_2d(kp2d_xy, vis, aspect)
        if inst is None:
            continue
        box = boxes[person_idx]
        inst["bbox"] = [max(0.0, float(box[0]) / width),
                        max(0.0, float(box[1]) / height),
                        min(1.0, float(box[2]) / width),
                        min(1.0, float(box[3]) / height)]
        inst["kp2d"] = np.concatenate(
            [kp2d_xy, vis[:, None]], axis=1).astype(np.float32)
        inst["person_idx"] = person_idx
        inst.update(classify_orientation(vis, kp2d=kp2d_xy, aspect=aspect))
        out.append(inst)
    return out


def _person_crop(rgb: Image.Image, bbox: list[float] | None) -> Image.Image | None:
    if not bbox or len(bbox) != 4 or rgb.width < 1 or rgb.height < 1:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        return None
    margin = max(x1 - x0, y1 - y0) * PERSON_CROP_MARGIN
    left = max(0, int((x0 - margin) * rgb.width))
    top = max(0, int((y0 - margin) * rgb.height))
    right = min(rgb.width, int(np.ceil((x1 + margin) * rgb.width)))
    bottom = min(rgb.height, int(np.ceil((y1 + margin) * rgb.height)))
    if right <= left or bottom <= top:
        return None
    return rgb.crop((left, top, right, bottom))


def _embed_person_crops(rgb: Image.Image, instances: list[dict],
                        model: str | None) -> None:
    if not model:
        return
    crops, selected = [], []
    for inst in instances:
        crop = _person_crop(rgb, inst.get("bbox"))
        if crop is not None:
            crops.append(crop)
            selected.append(inst)
    if not crops:
        return
    vectors = visual_model.embed_images(crops, key=model)
    for inst, vector in zip(selected, vectors):
        inst["dino_cls"] = np.asarray(vector, dtype=np.float32)


def _store_person_dino(conn, image_id: int, instances: list[dict],
                       model: str | None) -> None:
    if not model:
        return
    ids = {int(r["person_idx"]): int(r["id"]) for r in conn.execute(
        "SELECT id, person_idx FROM pose_instances WHERE image_id=?", (image_id,))}
    conn.executemany(
        "INSERT OR REPLACE INTO pose_dino_embeddings "
        "(pose_instance_id, model, vector) VALUES (?,?,?)",
        [(ids[inst["person_idx"]], model, inst["dino_cls"].tobytes())
         for inst in instances
         if "dino_cls" in inst and inst["person_idx"] in ids])


def index_video_frame(video_id: int, ts: float, rgb: Image.Image,
                      progress_cb=None) -> int:
    """Detect and persist one sampled frame; the caller owns its video lease.

    This helper intentionally does not acquire another artifact lease.  Video
    samplers call it while holding the surrounding ``video_artifacts.write``
    lease, so adding a second acquisition here would self-deadlock an owner
    that has already entered the same protected scope.
    """
    from . import regions
    instances = detect_image(rgb, progress_cb)
    with db.transaction() as conn:
        # Pose rows for this frame are about to be replaced with new IDs, and
        # region_embeddings.ref_id has no FK cascade; clear them first.
        regions.forget_video_frame_instances(video_id, ts)
        conn.execute("DELETE FROM video_pose_instances WHERE video_id=? AND ts=?",
                     (video_id, ts))
        conn.executemany(
            """INSERT INTO video_pose_instances
               (video_id, ts, person_idx, bbox, orientation,
                orientation_confidence, orientation_reason, head_facing,
                head_facing_confidence, kp2d, desc2d, desc2d_mirror,
                conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(video_id, ts, inst["person_idx"],
              json.dumps(inst["bbox"]) if inst["bbox"] else None,
              inst.get("orientation", ORIENTATION_UNKNOWN),
              inst.get("orientation_confidence", 0.0),
              inst.get("orientation_reason", ""),
              inst.get("head_facing", FACING_UNKNOWN),
              inst.get("head_facing_confidence", 0.0),
              inst["kp2d"].tobytes(),
              inst["desc2d"].tobytes(), inst["desc2d_mirror"].tobytes(),
              inst["conf2d"].tobytes(),
              inst["quality2d"]) for inst in instances])
        conn.execute(
            "INSERT OR REPLACE INTO video_pose_scans(video_id, ts, scanned_at) "
            "VALUES (?,?,?)", (video_id, ts, db.now()))
    return len(instances)


# ---------- Background indexing job ----------

# What the pose job still has to do; the job and status() share these so the
# nightly top-up counts exactly what a run would process.
_PENDING_IMAGES_SQL = """FROM images
    WHERE missing=0 AND indexed_at IS NOT NULL
      AND (pose_indexed_at IS NULL OR pose_indexed_at < indexed_at
           OR (? IS NOT NULL AND EXISTS (
               SELECT 1 FROM pose_instances p
               WHERE p.image_id=images.id AND NOT EXISTS (
                   SELECT 1 FROM pose_dino_embeddings d
                   WHERE d.pose_instance_id=p.id AND d.model=?))))"""
_PENDING_FRAMES_SQL = """FROM video_frames f JOIN videos v ON v.id=f.video_id
    WHERE v.missing=0 AND f.thumb=1
      AND NOT EXISTS (SELECT 1 FROM video_pose_scans s
                      WHERE s.video_id=f.video_id AND s.ts=f.ts)"""


def status() -> dict:
    """{images, frames: {done, pending}} for the pose index."""
    dino_model = visual_model.active_key()
    img_pending = db.query(f"SELECT COUNT(*) AS n {_PENDING_IMAGES_SQL}",
                           (dino_model, dino_model))[0]["n"]
    img_done = db.query("SELECT COUNT(*) AS n FROM images "
                        "WHERE missing=0 AND pose_indexed_at IS NOT NULL")[0]["n"]
    frame_pending = db.query(
        f"SELECT COUNT(DISTINCT f.video_id || ':' || f.ts) AS n {_PENDING_FRAMES_SQL}")[0]["n"]
    frame_done = db.query("SELECT COUNT(*) AS n FROM video_pose_scans")[0]["n"]
    return {"images": {"done": int(img_done), "pending": int(img_pending)},
            "frames": {"done": int(frame_done), "pending": int(frame_pending)}}


def run_pose_index_job(context: jobs.JobContext) -> None:
    """Index stale photos and unscanned sampled video frames idempotently."""
    context.checkpoint()
    progress_cb = context.report_progress
    dino_model = visual_model.active_key()
    rows = db.query(f"SELECT id, path {_PENDING_IMAGES_SQL} ORDER BY id",
                    (dino_model, dino_model))
    frame_rows = db.query(
        f"SELECT DISTINCT f.video_id, f.ts, v.path {_PENDING_FRAMES_SQL} "
        "ORDER BY f.video_id, f.ts")
    progress = {"phase": "pose", "total": len(rows) + len(frame_rows), "done": 0,
                "image_total": len(rows), "frame_total": len(frame_rows),
                "people_found": 0, "current": "", "errors": []}
    progress_cb(progress)
    if not rows and not frame_rows:
        return

    def dl_progress(info):
        context.checkpoint()
        progress["download"] = info
        progress_cb(progress)

    for r in rows:
        context.checkpoint()
        progress["current"] = util.basename(r["path"])
        try:
            with Image.open(r["path"]) as img:
                rgb = oriented_rgb(img)
            instances = detect_image(rgb, dl_progress)
            dino_error = None
            try:
                _embed_person_crops(rgb, instances, dino_model)
            except Exception as exc:
                dino_error = str(exc)
            progress.pop("download", None)
            # Clothing vectors are keyed on pose_instances.id, which is about to
            # be reissued; region_embeddings has no FK to cascade for us.
            from . import regions
            with db.transaction() as conn:
                regions.forget_instances(r["id"])
                conn.execute("DELETE FROM pose_instances WHERE image_id=?", (r["id"],))
                conn.executemany(
                    """INSERT INTO pose_instances
                       (image_id, person_idx, bbox, orientation,
                        orientation_confidence, orientation_reason, head_facing,
                        head_facing_confidence, kp2d, desc2d, desc2d_mirror,
                        conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [(r["id"], inst["person_idx"],
                      json.dumps(inst["bbox"]) if inst["bbox"] else None,
                      inst.get("orientation", ORIENTATION_UNKNOWN),
                      inst.get("orientation_confidence", 0.0),
                      inst.get("orientation_reason", ""),
                      inst.get("head_facing", FACING_UNKNOWN),
                      inst.get("head_facing_confidence", 0.0),
                      inst["kp2d"].tobytes(),
                      inst["desc2d"].tobytes(), inst["desc2d_mirror"].tobytes(),
                      inst["conf2d"].tobytes(),
                      inst["quality2d"]) for inst in instances])
                _store_person_dino(conn, r["id"], instances, dino_model)
                conn.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                             (db.now(), r["id"]))
            progress["people_found"] += len(instances)
            if dino_error:
                progress["errors"].append(f"{util.basename(r['path'])} DINO crop: {dino_error}")
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            invalidate_cache()
            raise
        except Exception as exc:
            progress["errors"].append(f"{util.basename(r['path'])}: {exc}")
        progress["done"] += 1
        progress_cb(progress)   # every image: small libraries must still show motion

    progress["phase"] = "pose_video_frames"
    for r in frame_rows:
        context.checkpoint()
        video_id = int(r["video_id"])
        snapshot_ts = float(r["ts"])
        progress["current"] = f"{util.basename(r['path'])} @ {snapshot_ts:.1f}s"
        try:
            from . import video
            from .infrastructure.resources import artifact_leases
            # Decode, inference, and the derived-row transaction are all
            # inside one video lease.  Re-read both the frame row and source
            # path after waiting: the initial query is only a candidate list.
            with artifact_leases.write(video_id, checkpoint=context.checkpoint):
                context.checkpoint()
                fresh = db.query(
                    "SELECT f.ts, v.path FROM video_frames f "
                    "JOIN videos v ON v.id=f.video_id "
                    "WHERE f.video_id=? AND f.ts=? AND f.thumb=1 AND v.missing=0",
                    (video_id, snapshot_ts),
                )
                if fresh:
                    ts = float(fresh[0]["ts"])
                    path = fresh[0]["path"]
                    ms = round(ts * 1000)
                    thumb = db.VIDEO_THUMB_DIR / f"{video_id}_{ms}.jpg"
                    context.checkpoint()
                    if thumb.is_file():
                        with Image.open(thumb) as img:
                            rgb = oriented_rgb(img)
                    else:
                        rgb = video.extract_frame_at(path, ts, DETECT_MAX_SIDE)
                    progress["people_found"] += index_video_frame(
                        video_id, ts, rgb, dl_progress)
                else:
                    progress["stale_frames"] = progress.get("stale_frames", 0) + 1
            progress.pop("download", None)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            invalidate_cache()
            raise
        except Exception as exc:
            progress["errors"].append(
                f"{util.basename(r['path'])} @ {snapshot_ts:.1f}s: {exc}")
        progress["done"] += 1
        progress_cb(progress)

    progress["current"] = ""
    progress["phase"] = "done"
    progress_cb(progress)
    invalidate_cache()
    context.checkpoint()


def start_index() -> int | None:
    if jobs.has_active("pose_index"):
        return None
    return jobs.enqueue("pose_index")


def image_pose_summary(image_id: int) -> dict:
    """Detail-page summary of pose instances and quality badges for one image."""
    rows = db.query(
        "SELECT person_idx, bbox, quality2d, orientation, orientation_confidence, "
        "orientation_reason, head_facing, head_facing_confidence "
        "FROM pose_instances WHERE image_id=? ORDER BY person_idx", (image_id,))
    min_q = float(strictness_params(DEFAULT_STRICTNESS)["min_quality"])
    insts = []
    for r in rows:
        orientation, orientation_confidence, orientation_reason = _stored_orientation_fields(r)
        quality = float(r["quality2d"])
        insts.append({"person_idx": r["person_idx"],
                      "bbox": json.loads(r["bbox"]) if r["bbox"] else None,
                      "quality": round(quality, 3),
                      "low_quality": quality < min_q,
                      "orientation": orientation,
                      "orientation_confidence": round(orientation_confidence, 3),
                      "orientation_reason": orientation_reason,
                      "head_facing": r["head_facing"] or FACING_UNKNOWN,
                      "head_facing_confidence": round(
                          float(r["head_facing_confidence"] or 0.0), 3),
                      "hip_facing": hip_facing(orientation)})
    return {"instances": insts,
            "low_quality": bool(insts) and all(i["low_quality"] for i in insts)}
