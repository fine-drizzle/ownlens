"""Person silhouettes: the acceptance rules, not the model.

SAM2 itself is never loaded here — a fake segmenter returns whatever mask a
case needs, so every gate in ``app/person_masks.py`` can be aimed at directly.
What these tests protect is the part that fails *silently* in production: a
coordinate convention, a mask that is really just the prompt box, and the
difference between "unverifiable" and "wrong".
"""
import numpy as np
import pytest

from app import person_masks


class FakeImage:
    """Only ``.size`` is read before the segmenter is called."""

    def __init__(self, width=200, height=100):
        self.size = (width, height)
        self.width, self.height = width, height


def fake_segmenter(masks, scores=None, *, record=None):
    """A segmenter returning fixed masks, optionally recording its prompts."""
    def segment(image, *, boxes=None, points=None, point_labels=None, **_):
        if record is not None:
            record.append({"boxes": boxes, "points": points, "labels": point_labels})
        return {"masks": masks,
                "scores": scores if scores is not None else [0.95] * len(masks),
                "device": "cpu", "seconds": 0.0, "version": "fake"}
    return segment


def mask_rect(width, height, x0, y0, x1, y1):
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def person(bbox, keypoints=(), instance_id=1):
    """``keypoints`` are ``(x, y, conf)`` triples in normalized coordinates."""
    kp = (np.asarray(keypoints, dtype=np.float32).reshape(-1, 3)
          if len(keypoints) else None)
    return {"id": instance_id, "bbox": list(bbox), "kp2d": kp}


# ---------- coordinate contract ----------

def test_keypoints_outside_the_frame_do_not_flip_the_coordinate_unit():
    """A joint at y=1.11 must not be read as "these are already pixels".

    RTMPose extrapolates joints slightly past the edge, so a normalized
    instance routinely contains a value above 1. Inferring the unit from the
    magnitude collapsed every coordinate onto pixel 0/1 and rejected 77% of a
    real library's silhouettes as "keypoints outside mask" — with no error.
    """
    kp = person_masks._keypoints_px(
        [(0.5, 1.11, 0.9), (0.25, -0.02, 0.8)], width=200, height=100)

    assert kp[0][0] == pytest.approx(100.0)
    assert kp[0][1] == pytest.approx(111.0)
    assert kp[1][0] == pytest.approx(50.0)


def test_box_conversion_clamps_to_the_image_and_stays_non_empty():
    box = person_masks._box_to_pixels([-0.1, 0.0, 1.4, 1.2], width=200, height=100)

    assert box == (0, 0, 200, 100)


# ---------- gates ----------

def test_a_clean_silhouette_is_ready_and_owns_its_pixels():
    image = FakeImage()
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    result = person_masks.segment_people(
        image, [person((0.05, 0.15, 0.35, 0.85),
                       [(0.2, 0.5, 0.9), (0.2, 0.3, 0.8)])],
        segmenter=fake_segmenter([silhouette]))

    entry = result["people"][0]
    assert entry.status == person_masks.STATUS_READY
    assert entry.reason is None
    assert entry.usable_for_garments
    assert np.array_equal(entry.owned, silhouette)
    assert np.array_equal(result["union"], silhouette)
    assert result["union_sources"] == ["mask"]


def test_a_mask_that_is_just_the_box_is_rejected_and_falls_back_to_the_box():
    """SAM returning the filled prompt box means it found no boundary.

    Keypoint coverage cannot catch this on its own — every joint is inside a
    filled box, so coverage scores a perfect 1.0.
    """
    image = FakeImage()
    box_px = (10, 10, 70, 90)
    filled = mask_rect(200, 100, *box_px)
    result = person_masks.segment_people(
        image, [person((0.05, 0.10, 0.35, 0.90), [(0.2, 0.5, 0.9)])],
        segmenter=fake_segmenter([filled]))

    entry = result["people"][0]
    assert entry.scores["kp_coverage"] == 1.0
    assert entry.status == person_masks.STATUS_NO_EVIDENCE
    assert entry.reason == "mask_is_the_box"
    assert entry.mask is None and not entry.usable_for_garments
    # The background axis still gets an exclusion — just an honest, recorded one.
    assert result["union_sources"] == ["box"]
    assert result["union"][10:90, 10:70].all()


def test_a_mask_missing_the_joints_is_rejected():
    image = FakeImage()
    elsewhere = mask_rect(200, 100, 120, 10, 160, 90)
    result = person_masks.segment_people(
        image, [person((0.05, 0.10, 0.35, 0.90),
                       [(0.2, 0.5, 0.9), (0.15, 0.3, 0.9)])],
        segmenter=fake_segmenter([elsewhere]))

    entry = result["people"][0]
    assert entry.status == person_masks.STATUS_NO_EVIDENCE
    assert entry.reason == "keypoints_outside_mask"


def test_no_confident_keypoints_is_unverifiable_not_wrong():
    """Nothing to check against is a different answer from failing the check.

    The silhouette is still good enough to subtract from the background; it is
    not good enough to call a garment, and the two uses read different fields.
    """
    image = FakeImage()
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    result = person_masks.segment_people(
        image, [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.05)])],
        segmenter=fake_segmenter([silhouette]))

    entry = result["people"][0]
    assert entry.status == person_masks.STATUS_AMBIGUOUS
    assert entry.reason == "no_confident_keypoints"
    assert entry.scores["kp_coverage"] is None
    assert not entry.usable_for_garments
    assert result["union_sources"] == ["mask"]


def test_a_low_scoring_mask_is_rejected():
    image = FakeImage()
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    result = person_masks.segment_people(
        image, [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.9)])],
        segmenter=fake_segmenter([silhouette], scores=[0.10]))

    assert result["people"][0].reason == "low_sam_score"


def test_a_mask_spilling_outside_its_box_is_ambiguous_not_ready():
    image = FakeImage()
    spilling = mask_rect(200, 100, 20, 20, 160, 80)
    result = person_masks.segment_people(
        image, [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.9)])],
        segmenter=fake_segmenter([spilling]))

    entry = result["people"][0]
    assert entry.status == person_masks.STATUS_AMBIGUOUS
    assert entry.reason == "mask_leaves_box"
    assert not entry.usable_for_garments
    # Ambiguous still beats a box for the background axis.
    assert result["union_sources"] == ["mask"]


# ---------- multiple people ----------

def test_overlapping_people_lose_the_contested_pixels_for_garments_only():
    image = FakeImage()
    left = mask_rect(200, 100, 20, 20, 80, 80)
    right = mask_rect(200, 100, 60, 20, 120, 80)
    # Boxes sit a little outside their masks, as a detector box does; a mask
    # that exactly fills its box would trip the "mask is the box" gate first.
    result = person_masks.segment_people(
        image,
        [person((0.075, 0.15, 0.425, 0.85), [(0.2, 0.5, 0.9)], instance_id=1),
         person((0.275, 0.15, 0.625, 0.85), [(0.45, 0.5, 0.9)], instance_id=2)],
        segmenter=fake_segmenter([left, right]))

    contested = left & right
    assert result["contested"][20:80, 60:80].all()
    for entry, mask in zip(result["people"], (left, right)):
        assert entry.status == person_masks.STATUS_READY
        assert np.array_equal(entry.owned, mask & ~contested)
        assert not (entry.owned & contested).any()
    # The background wants both people gone, contested or not.
    assert np.array_equal(result["union"], left | right)


def test_a_fully_contested_person_cannot_claim_garment_pixels():
    image = FakeImage()
    shared = mask_rect(200, 100, 20, 20, 80, 80)
    result = person_masks.segment_people(
        image,
        [person((0.075, 0.15, 0.425, 0.85), [(0.2, 0.5, 0.9)], instance_id=1),
         person((0.075, 0.15, 0.425, 0.85), [(0.2, 0.5, 0.9)], instance_id=2)],
        segmenter=fake_segmenter([shared, shared.copy()]))

    for entry in result["people"]:
        assert entry.status == person_masks.STATUS_AMBIGUOUS
        assert entry.reason == "fully_contested"
        assert not entry.usable_for_garments


def test_other_peoples_joints_become_negative_prompts_outside_this_box():
    image = FakeImage()
    record: list[dict] = []
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    person_masks.segment_people(
        image,
        [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.9)], instance_id=1),
         person((0.55, 0.15, 0.85, 0.85), [(0.7, 0.5, 0.9)], instance_id=2)],
        segmenter=fake_segmenter([silhouette, silhouette.copy()], record=record))

    first_labels = record[0]["labels"][0]
    assert 1 in first_labels and 0 in first_labels
    negative = [pt for pt, label in zip(record[0]["points"][0], first_labels)
                if label == 0]
    # The neighbour's joint sits at x=0.7*200=140, outside this person's box.
    assert negative and all(x >= 70 for x, _ in negative)


def test_joints_inside_this_persons_box_are_never_used_against_it():
    image = FakeImage()
    record: list[dict] = []
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    # Two heavily overlapping boxes: the neighbour's joint lands inside the
    # first person's box, where it may genuinely be the first person's pixel.
    person_masks.segment_people(
        image,
        [person((0.05, 0.15, 0.55, 0.85), [(0.2, 0.5, 0.9)], instance_id=1),
         person((0.10, 0.15, 0.60, 0.85), [(0.3, 0.5, 0.9)], instance_id=2)],
        segmenter=fake_segmenter([silhouette, silhouette.copy()], record=record))

    assert all(label == 1 for label in record[0]["labels"][0])


# ---------- absence and failure ----------

def test_no_detections_says_no_people_rather_than_clean_background():
    result = person_masks.segment_people(FakeImage(), [])

    assert result["status"] == "no_people"
    assert not result["union"].any()
    assert result["people"] == [] and result["union_sources"] == []


def test_a_failing_segmenter_reports_error_without_inventing_masks():
    def broken(*_args, **_kwargs):
        raise RuntimeError("cuda out of memory")

    result = person_masks.segment_people(
        FakeImage(), [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.9)])],
        segmenter=broken)

    assert result["status"] == person_masks.STATUS_ERROR
    assert "cuda out of memory" in result["reason"]
    entry = result["people"][0]
    assert entry.status == person_masks.STATUS_ERROR
    assert entry.mask is None and not entry.usable_for_garments
    # An error is not a finding: nothing is excluded from the background on
    # the strength of a run that did not happen.
    assert not result["union"].any()


def test_a_person_without_keypoints_still_gets_a_box_prompt():
    image = FakeImage()
    record: list[dict] = []
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    person_masks.segment_people(
        image, [{"id": 7, "bbox": [0.05, 0.15, 0.35, 0.85], "kp2d": None}],
        segmenter=fake_segmenter([silhouette], record=record))

    assert record[0]["boxes"] == [(10.0, 15.0, 70.0, 85.0)]
    assert len(record[0]["points"][0]) == 1     # the box centre stand-in


# ---------- regressions found in review ----------

def test_a_person_without_confident_joints_still_gets_a_positive_prompt():
    """The box-centre fallback must beat the negative loop to the list.

    When it ran afterwards, a person whose own joints were all below KP_CONF
    ended up with nothing but their neighbour's joints as *negative* points:
    SAM2 was asked to segment them using only "not you" evidence, and the
    `if not points[i]` guard never fired because the negatives had filled it.
    """
    image = FakeImage()
    record: list[dict] = []
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    person_masks.segment_people(
        image,
        [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.05)], instance_id=1),
         person((0.55, 0.15, 0.85, 0.85), [(0.7, 0.5, 0.90)], instance_id=2)],
        segmenter=fake_segmenter([silhouette, silhouette.copy()], record=record))

    labels = record[0]["labels"][0]
    assert 1 in labels, "the low-confidence person got only negative prompts"
    # ...and the positive is their own box centre, not the neighbour's joint.
    positive = next(pt for pt, label in zip(record[0]["points"][0], labels) if label == 1)
    assert positive == (40.0, 50.0)


def test_out_of_frame_joints_are_dropped_from_coverage_not_clamped():
    """An extrapolated joint is unobservable, so it leaves the denominator.

    Clamping tested the border pixel instead, which is almost always
    background, so an arm leaving the frame dragged a good silhouette under
    MIN_KP_COVERAGE.
    """
    mask = mask_rect(200, 100, 20, 20, 60, 80)
    inside = np.array([[40, 50, 0.9]], dtype=np.float32)
    with_outside = np.array([[40, 50, 0.9], [-80, 50, 0.9], [400, 50, 0.9]],
                            dtype=np.float32)

    assert person_masks._coverage(mask, inside) == 1.0
    assert person_masks._coverage(mask, with_outside) == 1.0
    # Every confident joint outside the frame means nothing can be verified.
    assert person_masks._coverage(
        mask, np.array([[-80, 50, 0.9]], dtype=np.float32)) is None


def test_a_joint_just_left_of_the_frame_is_not_rounded_inside():
    """int() truncates toward zero, so x = -0.5 would land on column 0."""
    mask = np.ones((100, 200), dtype=bool)
    mask[:, 0] = False

    assert person_masks._coverage(
        mask, np.array([[-0.5, 50, 0.9]], dtype=np.float32)) is None


def test_padding_never_turns_a_filler_into_a_negative_prompt():
    """sam2_seg._pad_points must repeat a positive, whatever order they arrive in."""
    from app import sam2_seg

    points, labels = sam2_seg._pad_points(
        [[(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)], [(9.0, 9.0), (4.0, 4.0)]],
        [[0, 1, 0], [0, 1]])

    assert len(points[1]) == len(points[0]) == 3
    assert labels[1] == [0, 1, 1]
    assert points[1][2] == (4.0, 4.0)        # the positive, not points[1][0]


def test_padding_refuses_an_object_with_no_positive_point():
    from app import sam2_seg

    with pytest.raises(ValueError, match="positive"):
        sam2_seg._pad_points([[(1.0, 1.0)], [(2.0, 2.0), (3.0, 3.0)]],
                             [[0], [1, 1]])


# ---------- joints+torso alternate (sam2 recipe r2) ----------

def _body_keypoints(neck=(0.2, 0.25), hip_c=(0.2, 0.75)):
    """26 joints, only neck and hip centre confident."""
    from app import pose
    kp = [(0.0, 0.0, 0.0)] * pose.N_KEYPOINTS
    kp[pose.NECK] = (*neck, 0.9)
    kp[pose.HIP_C] = (*hip_c, 0.9)
    return kp


def test_the_torso_variant_rides_in_the_same_call_with_sternum_and_belly_points():
    """One image encode: the alternate is an extra object with the same box and
    the person's own prompts plus two points on the neck -> hip-centre line."""
    record = []
    small = mask_rect(200, 100, 30, 20, 50, 80)
    person_masks.segment_people(
        FakeImage(), [person((0.05, 0.15, 0.35, 0.85), _body_keypoints())],
        segmenter=fake_segmenter([small, small], record=record))

    call = record[0]
    assert len(call["boxes"]) == 2 and call["boxes"][0] == call["boxes"][1]
    base, alt = call["points"]
    assert alt[:len(base)] == base
    extra = alt[len(base):]
    # neck (40, 25) -> hip centre (40, 75) in pixels, at 0.3 and 0.7
    assert extra == [pytest.approx((40.0, 40.0)), pytest.approx((40.0, 60.0))]
    assert call["labels"][1][len(base):] == [1, 1]


def test_the_larger_ready_mask_wins_and_says_which_prompt_made_it():
    """The repaired failure: joints-only prompts cut a skin-toned garment out,
    the torso variant keeps it. Larger + ready wins."""
    skin_only = mask_rect(200, 100, 30, 20, 50, 50)      # lost the lower half
    whole = mask_rect(200, 100, 25, 20, 55, 80)
    result = person_masks.segment_people(
        FakeImage(), [person((0.05, 0.15, 0.35, 0.85), _body_keypoints())],
        segmenter=fake_segmenter([skin_only, whole]))

    entry = result["people"][0]
    assert entry.status == person_masks.STATUS_READY
    assert np.array_equal(entry.mask, whole)
    assert entry.scores["prompt"] == "joints+torso"


def test_a_larger_alternate_that_fails_the_gates_never_wins():
    """Growing by swallowing the prompt box is exactly what the gates refuse;
    size alone must not smuggle that mask in."""
    good = mask_rect(200, 100, 25, 20, 55, 80)
    the_box = mask_rect(200, 100, 10, 15, 70, 85)
    result = person_masks.segment_people(
        FakeImage(), [person((0.05, 0.15, 0.35, 0.85), _body_keypoints())],
        segmenter=fake_segmenter([good, the_box]))

    entry = result["people"][0]
    assert np.array_equal(entry.mask, good)
    assert entry.scores["prompt"] == "joints"


def test_no_torso_variant_without_a_located_neck_and_hip_centre():
    record = []
    silhouette = mask_rect(200, 100, 20, 20, 60, 80)
    person_masks.segment_people(
        FakeImage(), [person((0.05, 0.15, 0.35, 0.85), [(0.2, 0.5, 0.9)])],
        segmenter=fake_segmenter([silhouette], record=record))

    assert len(record[0]["boxes"]) == 1


def test_every_multimask_granularity_competes_and_the_largest_ready_one_wins():
    """r3: SAM2's top-scored answer can be the skin part while its third
    granularity is the whole person. All candidates of both prompt sets are
    judged; ready first, then the largest — and a larger one that fails the
    gates (the whole box) still loses."""
    part = mask_rect(200, 100, 30, 20, 50, 50)
    whole = mask_rect(200, 100, 25, 20, 55, 80)
    the_box = mask_rect(200, 100, 10, 15, 70, 85)
    calls = []

    def segment(image, *, boxes=None, points=None, point_labels=None, multimask=False, **_):
        calls.append(multimask)
        return {"masks": [part, part], "scores": [0.95, 0.95],
                "candidates": [[part, whole, the_box], [part, part, part]],
                "candidate_scores": [[0.95, 0.9, 0.8], [0.95, 0.9, 0.8]],
                "device": "cpu", "seconds": 0.0, "version": "fake"}

    result = person_masks.segment_people(
        FakeImage(), [person((0.05, 0.15, 0.35, 0.85), _body_keypoints())],
        segmenter=segment)

    entry = result["people"][0]
    assert calls == [True]
    assert np.array_equal(entry.mask, whole)
    assert entry.scores["prompt"] == "joints" and entry.scores["granularity"] == 1
