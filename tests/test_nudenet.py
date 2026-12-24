"""NudeNet: decoding conventions, tier-C scoring and the model registry —
without the weights.

What cannot be tested here is whether the detector is right on real photos.
What is pinned down: (1) the YOLO decode maps boxes back through the square pad
correctly and NMS is class-agnostic, (2) grades come from the user's table and
"none" never carries a "most sensitive box", and (3) the model registry declares
its pin and its license.
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import app.licenses as licenses
import app.nudenet as nn
import app.nudenet_index as ni
from tests.conftest import synth_kp2d


def _crop_meta() -> dict:
    kp2d, score = synth_kp2d()
    kp = np.column_stack((kp2d, score)).astype(np.float32)
    return {"bbox": [0.25, 0.2, 0.75, 0.98], "crop_box": [0.2, 0.12, 0.8, 1.0], "size": [800, 1200],
            "kp": kp.tolist(), "orientation": "front", "fit": "stretch", "content": [0, 0, 768, 1024]}


# ---------- decode conventions ----------

def test_preprocess_pads_to_a_square_and_scales_to_unit_range():
    image = Image.new("RGB", (200, 800), (255, 128, 0))
    tensor, side = nn.preprocess(image)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32 and side == 800
    # Content occupies the left 160 columns (200/800 × 640); the pad is black, not grey.
    assert np.allclose(tensor[0, :, 320, 100], [1.0, 128 / 255, 0.0], atol=1e-6)
    assert np.all(tensor[0, :, :, 200:] == 0.0)


def _prediction(boxes: list[tuple[str, float, tuple[float, float, float, float]]], n: int = 40) -> np.ndarray:
    """A (22, n) output: every column is background noise except the given
    (label, score, cx, cy, w, h) candidates in model-input pixels."""
    pred = np.zeros((4 + len(nn.LABELS), n), dtype=np.float32)
    pred[4:] = 0.01
    for i, (label, score, (cx, cy, w, h)) in enumerate(boxes):
        pred[:4, i] = (cx, cy, w, h)
        pred[4 + nn.LABELS.index(label), i] = score
    return pred


def test_decode_maps_through_the_square_pad_and_nms_is_class_agnostic():
    # A 500×1000 crop is padded to a 1000 square, so 640 model pixels = 1000 source pixels.
    pred = _prediction([
        ("FEMALE_BREAST_EXPOSED", 0.8, (160, 256, 64, 64)),     # source (250, 400) ±50
        ("FEMALE_BREAST_COVERED", 0.5, (166, 260, 64, 64)),     # same breast, less sure → suppressed
        ("FEET_EXPOSED", 0.3, (160, 600, 40, 40)),              # elsewhere → kept
        ("BELLY_EXPOSED", 0.22, (160, 400, 40, 40)),            # candidate but below the NMS score
        ("ANUS_EXPOSED", 0.1, (160, 500, 40, 40)),              # below the candidate score
    ])
    out = nn.decode(pred, side=1000, width=500, height=1000)
    assert [d["label"] for d in out] == ["FEMALE_BREAST_EXPOSED", "FEET_EXPOSED"]
    x0, y0, x1, y1 = out[0]["box"]
    assert (x0, y0, x1, y1) == pytest.approx((200 / 500, 350 / 1000, 300 / 500, 450 / 1000), abs=1e-3)
    assert out[0]["score"] == pytest.approx(0.8)
    # Boxes are clipped to the image, never to the padded square.
    wide = nn.decode(_prediction([("BUTTOCKS_EXPOSED", 0.9, (300, 100, 100, 100))]), side=1000, width=500, height=1000)
    assert wide[0]["box"][2] == 1.0 and wide[0]["box"][0] == pytest.approx(0.78125, abs=1e-3)
    # A box entirely inside the pad has no image pixels and is dropped rather than returned empty.
    assert nn.decode(_prediction([("BUTTOCKS_EXPOSED", 0.9, (600, 100, 100, 100))]), side=1000, width=500, height=1000) == []
    assert nn.decode(pred[:, :0], side=1000, width=500, height=1000) == []
    with pytest.raises(ValueError):
        nn.decode(np.zeros((5, 10), dtype=np.float32), side=1000, width=500, height=1000)


def test_nms_returns_kept_indices_in_score_order():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    assert nn.nms(boxes, np.array([0.5, 0.9, 0.3])) == [1, 2]
    assert nn.nms(boxes, np.array([0.5, 0.9, 0.3]), score_threshold=0.6) == [1]


def test_model_registry_is_pinned_and_flagged():
    assert len(nn.MODEL["sha256"]) == 64 and nn.MODEL["url"].startswith("https://api.github.com/")
    assert nn.MODEL["license"] is licenses.AGPL_3_WEIGHTS and nn.MODEL["license"]["attention"] is True
    assert set(nn.LABELS) == set(ni.NUDENET_GRADE_DEFAULTS) and len(nn.LABELS) == 18
    assert set(ni.NUDENET_REGION.values()) <= set(ni.REGION_PARTS)


# ---------- tier C over stored boxes ----------

def _boxes():
    return [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.81, "box": [0.4, 0.3, 0.6, 0.45]},
            {"label": "BELLY_EXPOSED", "score": 0.7, "box": [0.4, 0.5, 0.6, 0.6]},
            {"label": "FEMALE_GENITALIA_COVERED", "score": 0.6, "box": [0.45, 0.7, 0.55, 0.78]},
            {"label": "FACE_FEMALE", "score": 0.9, "box": [0.45, 0.05, 0.55, 0.15]},
            {"label": "BUTTOCKS_EXPOSED", "score": 0.3, "box": [0.95, 0.7, 1.0, 0.8]},   # a neighbour, outside the pose box
            {"label": "ANUS_EXPOSED", "score": 0.2, "box": [0.5, 0.7, 0.55, 0.75]}]      # below the score floor


def test_score_nudenet_takes_the_highest_grade_and_reports_regions():
    crop = _crop_meta()
    out = ni.score_nudenet(_boxes(), crop, ni.NudeNetSettings())
    assert out["grade"] == "high" and out["top"] == {"label": "FEMALE_BREAST_EXPOSED", "score": 0.81}
    assert out["score"] == pytest.approx((3 + 0.81) / 4)
    assert [d["label"] for d in out["detections"]] == ["FEMALE_BREAST_EXPOSED", "BELLY_EXPOSED", "FEMALE_GENITALIA_COVERED", "FACE_FEMALE"]
    assert out["regions"]["chest"]["grade"] == "high" and out["regions"]["waist"]["grade"] == "low"
    assert out["regions"]["hips"] == {"grade": "medium", "labels": ["FEMALE_GENITALIA_COVERED"]}
    assert out["regions"]["legs"]["grade"] is None
    # The neighbour's buttocks count once the pose-box filter is off.
    loose = ni.score_nudenet(_boxes(), crop, ni.NudeNetSettings(inside_bbox=False))
    assert "BUTTOCKS_EXPOSED" in [d["label"] for d in loose["detections"]]
    # Re-grading is instant: breasts as "medium" drops the person to medium.
    regraded = ni.score_nudenet(_boxes(), crop, ni.NudeNetSettings(grades={"FEMALE_BREAST_EXPOSED": "medium"}))
    assert regraded["grade"] == "medium" and regraded["score"] == pytest.approx((2 + 0.81) / 4)


def test_score_nudenet_none_and_not_run_are_different_answers():
    crop = _crop_meta()
    nothing = ni.score_nudenet([{"label": "FACE_FEMALE", "score": 0.9, "box": [0.45, 0.05, 0.55, 0.15]}], crop, ni.NudeNetSettings())
    assert nothing["grade"] == "none" and nothing["score"] == 0.0 and nothing["top"] is None
    assert ni.score_nudenet([], crop, ni.NudeNetSettings())["grade"] == "none"
    not_run = ni.score_nudenet(None, crop, ni.NudeNetSettings())
    assert not_run["grade"] is None and not_run["score"] is None and not_run["reason"] == "not_run"


def test_nudenet_settings_reject_unknown_labels_and_fill_missing_ones():
    with pytest.raises(ValueError):
        ni.NudeNetSettings(grades={"NIPPLE": "high"})
    partial = ni.NudeNetSettings(grades={"BUTTOCKS_EXPOSED": "high"})
    assert partial.grades["BUTTOCKS_EXPOSED"] == "high" and partial.grades["FEMALE_BREAST_EXPOSED"] == "high"
    assert ni.NudeNetSettings().min_score == 0.25
