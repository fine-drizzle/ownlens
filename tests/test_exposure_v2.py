"""Exposure v2 (2026-10-04): NudeNet's covered share from box *scores*, the
region weighting, and rewriting stored exposure vectors from the boxes
(nudenet_index.part_coverage, regions.nudenet_ratio / nudenet_coverage /
rescore_coverage_from_nudenet)."""
from __future__ import annotations

import numpy as np
import pytest

import app.nudenet_index as ni
from app import regions, search

# person box inside the padded crop, as stored by nudenet_index (see test_nudenet_index.CROP)
CROP = {"bbox": [0.25, 0.2, 0.75, 0.98], "crop_box": [0.2, 0.12, 0.8, 1.0], "size": [800, 1200]}
INSIDE = [0.4, 0.4, 0.6, 0.6]          # centre (0.5, 0.5): inside the person box
OUTSIDE = [0.0, 0.4, 0.04, 0.6]        # centre x 0.02: left of the person box

PP = regions.SCOPE_POSE_INSTANCE
VPP = regions.SCOPE_VIDEO_POSE_INSTANCE


def box(label: str, score: float, where: list[float] = INSIDE) -> dict:
    return {"label": label, "score": score, "box": list(where)}


# ---------------------------------------------------------------------------
# nudenet_index.part_coverage
# ---------------------------------------------------------------------------

def test_part_coverage_only_covered_boxes_lean_covered():
    cov = ni.part_coverage([box("FEMALE_BREAST_COVERED", 0.9)])
    assert cov["breast"] == pytest.approx((0.9 + 0.15) / (0.9 + 0.3))
    assert cov["breast"] > 0.5


def test_part_coverage_covered_share_rises_towards_one_with_score():
    values = [ni.part_coverage([box("BELLY_COVERED", s)])["belly"] for s in (0.5, 2.0, 10.0, 100.0)]
    assert values == sorted(values)
    assert all(v > 0.5 for v in values) and values[-1] > 0.99


def test_part_coverage_only_exposed_boxes_lean_bare():
    cov = ni.part_coverage([box("BUTTOCKS_EXPOSED", 0.9)])
    assert cov["buttocks"] == pytest.approx(0.15 / 1.2)
    assert cov["buttocks"] < 0.5


def test_part_coverage_one_covered_and_one_exposed_of_equal_score_is_half():
    cov = ni.part_coverage([box("FEMALE_BREAST_COVERED", 0.8), box("FEMALE_BREAST_EXPOSED", 0.8)])
    assert cov["breast"] == pytest.approx(0.5)


def test_part_coverage_covered_and_exposed_mix_by_score():
    cov = ni.part_coverage([box("FEMALE_BREAST_COVERED", 0.9), box("FEMALE_BREAST_EXPOSED", 0.3)])
    assert cov["breast"] == pytest.approx((0.9 + 0.15) / (1.2 + 0.3))


def test_part_coverage_scores_of_the_same_kind_add_up():
    two = ni.part_coverage([box("FEMALE_BREAST_COVERED", 0.7), box("FEMALE_BREAST_COVERED", 0.7)])
    one = ni.part_coverage([box("FEMALE_BREAST_COVERED", 0.7)])
    assert two["breast"] == pytest.approx((1.4 + 0.15) / (1.4 + 0.3))
    assert two["breast"] > one["breast"]


@pytest.mark.parametrize("label,covered", [("FEMALE_BREAST_COVERED", True),
                                           ("FEMALE_BREAST_EXPOSED", False)])
def test_part_coverage_a_weak_box_is_closer_to_half_than_a_strong_one(label, covered):
    weak = ni.part_coverage([box(label, 0.3)])["breast"]
    strong = ni.part_coverage([box(label, 0.9)])["breast"]
    assert abs(weak - 0.5) < abs(strong - 0.5)
    assert (weak > 0.5) is covered and (strong > 0.5) is covered


def test_part_coverage_parts_without_a_box_are_absent():
    cov = ni.part_coverage([box("FEMALE_BREAST_COVERED", 0.7), box("ANUS_EXPOSED", 0.4),
                            box("FACE_FEMALE", 0.9), box("FEET_EXPOSED", 0.9)])
    assert set(cov) == {"breast", "anus"}
    assert ni.part_coverage([]) == {}


def test_part_coverage_zero_prior_gives_exact_extremes():
    assert ni.part_coverage([box("BELLY_COVERED", 0.2)], prior=0.0) == {"belly": 1.0}
    assert ni.part_coverage([box("BELLY_EXPOSED", 0.2)], prior=0.0) == {"belly": 0.0}


_LABEL_CASES = [(part, kind, label) for part, groups in ni.PART_LABELS.items()
                for kind, labels in groups.items() for label in labels]


@pytest.mark.parametrize("part,kind,label", _LABEL_CASES)
def test_part_coverage_every_nudenet_class_feeds_its_own_part(part, kind, label):
    cov = ni.part_coverage([box(label, 0.8)])
    assert set(cov) == {part}
    assert (cov[part] > 0.5) == (kind == "covered")


# ---------------------------------------------------------------------------
# regions.nudenet_ratio
# ---------------------------------------------------------------------------

def test_nudenet_ratio_is_the_weighted_mean_of_the_boxed_parts():
    assert regions.nudenet_ratio({"breast": 0.8, "belly": 0.2}, "upper") == \
        pytest.approx((0.8 * 1.0 + 0.2 * 0.4) / 1.4)


def test_nudenet_ratio_single_part_is_that_part():
    assert regions.nudenet_ratio({"belly": 0.2}, "upper") == pytest.approx(0.2)
    assert regions.nudenet_ratio({"buttocks": 0.6}, "lower") == pytest.approx(0.6)


def test_nudenet_ratio_lower_uses_all_three_parts():
    assert regions.nudenet_ratio({"genitalia": 1.0, "buttocks": 0.5, "anus": 0.0}, "lower") == \
        pytest.approx((1.0 * 1.0 + 0.5 * 0.8 + 0.0 * 1.0) / 2.8)


def test_nudenet_ratio_a_zero_share_is_an_answer_not_a_missing_one():
    assert regions.nudenet_ratio({"breast": 0.0}, "upper") == 0.0


def test_nudenet_ratio_has_no_opinion_without_a_boxed_part_of_the_region():
    assert regions.nudenet_ratio({"breast": 0.5}, "lower") is None
    assert regions.nudenet_ratio({"face": 0.9}, "upper") is None
    assert regions.nudenet_ratio({}, "upper") is None
    assert regions.nudenet_ratio(None, "upper") is None


@pytest.mark.parametrize("part", ["arms", "legs"])
def test_nudenet_ratio_never_answers_for_arms_or_legs(part):
    assert regions.nudenet_ratio({"breast": 0.1, "belly": 0.1, "genitalia": 0.1}, part) is None


# ---------------------------------------------------------------------------
# regions.nudenet_coverage (reads the stored boxes through the rule table)
# ---------------------------------------------------------------------------

def _person(app_db, scope, ref_id, boxes, *, error=None, settings=None):
    ni.store_person(scope, ref_id, 1, None if scope == PP else 1.0, CROP, boxes, error,
                    settings or ni.NudeNetSettings())


def test_nudenet_coverage_returns_the_part_shares_per_person(app_db):
    _person(app_db, PP, 7, [box("FEMALE_BREAST_COVERED", 0.8), box("FEMALE_BREAST_EXPOSED", 0.8)])
    _person(app_db, PP, 8, [box("BUTTOCKS_EXPOSED", 0.6)])
    out = regions.nudenet_coverage(PP, [7, 8])
    assert out[7] == {"breast": pytest.approx(0.5)}
    assert out[8] == {"buttocks": pytest.approx(0.15 / 0.9)}


def test_nudenet_coverage_drops_boxes_below_the_score_threshold(app_db):
    _person(app_db, PP, 7, [box("FEMALE_BREAST_COVERED", 0.2), box("BELLY_EXPOSED", 0.6)])
    assert set(regions.nudenet_coverage(PP, [7])[7]) == {"belly"}       # default min_score 0.25


def test_nudenet_coverage_drops_boxes_outside_the_person(app_db):
    _person(app_db, PP, 7, [box("FEMALE_BREAST_EXPOSED", 0.9, OUTSIDE), box("BELLY_COVERED", 0.6)])
    assert set(regions.nudenet_coverage(PP, [7])[7]) == {"belly"}


def test_nudenet_coverage_follows_the_saved_rule_table(app_db):
    _person(app_db, PP, 7, [box("FEMALE_BREAST_COVERED", 0.5)])
    ni.save_settings(ni.IndexSettings(rules=ni.NudeNetSettings(min_score=0.6)))
    assert regions.nudenet_coverage(PP, [7]) == {7: {}}


def test_nudenet_coverage_skips_failed_and_not_run_people(app_db):
    _person(app_db, PP, 7, None, error="boom")
    _person(app_db, PP, 8, None)
    _person(app_db, PP, 9, [box("BELLY_COVERED", 0.6)])
    assert set(regions.nudenet_coverage(PP, [7, 8, 9])) == {9}


def test_nudenet_coverage_person_with_only_other_classes_has_no_parts(app_db):
    _person(app_db, PP, 7, [box("FACE_FEMALE", 0.9)])
    assert regions.nudenet_coverage(PP, [7]) == {7: {}}


def test_nudenet_coverage_empty_id_list_reads_nothing(app_db):
    _person(app_db, PP, 7, [box("BELLY_COVERED", 0.6)])
    assert regions.nudenet_coverage(PP, []) == {}


def test_nudenet_coverage_without_ids_reads_the_whole_scope_only(app_db):
    _person(app_db, PP, 7, [box("BELLY_COVERED", 0.6)])
    _person(app_db, PP, 8, [box("BELLY_EXPOSED", 0.6)])
    _person(app_db, VPP, 7, [box("ANUS_EXPOSED", 0.6)])
    assert set(regions.nudenet_coverage(PP)) == {7, 8}
    assert regions.nudenet_coverage(VPP) == {7: {"anus": pytest.approx(0.15 / 0.9)}}


# ---------------------------------------------------------------------------
# regions.rescore_coverage_from_nudenet
# ---------------------------------------------------------------------------

BOX_SPACE = (regions.COVER_SPACE, regions.COVER_MODEL)
SAM2_SPACE = (regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2)


def _vector(scope, ref_id, space):
    v = regions.get_vector(scope, ref_id, *space)
    return None if v is None else [float(x) for x in v]


def test_rescore_rewrites_nudenet_regions_and_keeps_arms_and_legs(app_db):
    # box version: upper, arms, lower, legs, then their four present flags
    regions.store(PP, 7, *BOX_SPACE, np.array([1.0, 0.3, 0.0, 0.6, 1, 1, 1, 1], dtype=np.float32))
    _person(app_db, PP, 7, [box("FEMALE_BREAST_COVERED", 0.8), box("FEMALE_BREAST_EXPOSED", 0.8),
                            box("BUTTOCKS_EXPOSED", 0.6)])
    assert regions.rescore_coverage_from_nudenet() == 1
    assert _vector(PP, 7, BOX_SPACE) == pytest.approx(
        [0.5, 0.3, 0.15 / 0.9, 0.6, 1, 1, 1, 1], abs=1e-6)


def test_rescore_leaves_a_region_nudenet_did_not_box(app_db):
    regions.store(PP, 7, *SAM2_SPACE, np.array([0.9, 0.0, 1, 0], dtype=np.float32))
    _person(app_db, PP, 7, [box("FEMALE_BREAST_EXPOSED", 0.9)])
    assert regions.rescore_coverage_from_nudenet() == 1
    upper = 0.15 / 1.2
    assert _vector(PP, 7, SAM2_SPACE) == pytest.approx([upper, 0.0, 1, 0], abs=1e-6)


def test_rescore_marks_a_newly_boxed_region_present(app_db):
    regions.store(PP, 7, *SAM2_SPACE, np.array([0.9, 0.0, 1, 0], dtype=np.float32))
    _person(app_db, PP, 7, [box("BUTTOCKS_COVERED", 0.6)])
    regions.rescore_coverage_from_nudenet()
    assert _vector(PP, 7, SAM2_SPACE) == pytest.approx([0.9, 0.75 / 0.9, 1, 1], abs=1e-6)


def test_rescore_covers_both_spaces_and_video_people(app_db):
    regions.store(PP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))
    regions.store(VPP, 7, *BOX_SPACE, np.array([1, 0.5, 1, 0.5, 1, 1, 1, 1], dtype=np.float32))
    regions.store(VPP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))
    _person(app_db, PP, 7, [box("BELLY_EXPOSED", 0.6)])
    _person(app_db, VPP, 7, [box("ANUS_EXPOSED", 0.6)])
    assert regions.rescore_coverage_from_nudenet() == 3
    bare = 0.15 / 0.9
    assert _vector(PP, 7, SAM2_SPACE) == pytest.approx([bare, 1, 1, 1], abs=1e-6)
    assert _vector(VPP, 7, BOX_SPACE) == pytest.approx([1, 0.5, bare, 0.5, 1, 1, 1, 1], abs=1e-6)
    assert _vector(VPP, 7, SAM2_SPACE) == pytest.approx([1, bare, 1, 1], abs=1e-6)


def test_rescore_does_not_mix_scopes_with_the_same_ref_id(app_db):
    regions.store(VPP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))
    _person(app_db, PP, 7, [box("BELLY_EXPOSED", 0.6)])        # a photo person, not this frame person
    assert regions.rescore_coverage_from_nudenet() == 0
    assert _vector(VPP, 7, SAM2_SPACE) == [1, 1, 1, 1]


def test_rescore_skips_people_without_boxes_and_wrong_size_vectors(app_db):
    regions.store(PP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))     # no NudeNet row
    regions.store(PP, 8, *SAM2_SPACE, np.array([1, 1, 1, 1, 1, 1], dtype=np.float32))  # wrong size
    _person(app_db, PP, 8, [box("BELLY_EXPOSED", 0.6)])
    assert regions.rescore_coverage_from_nudenet() == 0
    assert _vector(PP, 7, SAM2_SPACE) == [1, 1, 1, 1]
    assert _vector(PP, 8, SAM2_SPACE) == [1, 1, 1, 1, 1, 1]


def test_rescore_is_idempotent(app_db):
    regions.store(PP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))
    _person(app_db, PP, 7, [box("BELLY_EXPOSED", 0.6)])
    assert regions.rescore_coverage_from_nudenet() == 1
    after = _vector(PP, 7, SAM2_SPACE)
    assert regions.rescore_coverage_from_nudenet() == 0
    assert _vector(PP, 7, SAM2_SPACE) == after


def test_rescore_invalidates_the_region_cache_only_when_it_wrote(app_db, monkeypatch):
    calls = []
    monkeypatch.setattr(search, "invalidate_region_cache", lambda: calls.append(1))
    regions.store(PP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))
    _person(app_db, PP, 7, [box("BELLY_EXPOSED", 0.6)])
    regions.rescore_coverage_from_nudenet()
    assert calls == [1]
    regions.rescore_coverage_from_nudenet()
    assert calls == [1]


def test_rescore_with_nothing_stored_writes_nothing(app_db):
    assert regions.rescore_coverage_from_nudenet() == 0


def test_a_rule_change_reaches_the_stored_exposure_vectors(app_db):
    regions.store(PP, 7, *SAM2_SPACE, np.array([1, 1, 1, 1], dtype=np.float32))
    _person(app_db, PP, 7, [box("FEMALE_BREAST_EXPOSED", 0.5), box("FEMALE_BREAST_COVERED", 0.9)])
    regions.rescore_coverage_from_nudenet()
    half = (0.9 + 0.15) / (1.4 + 0.3)
    assert _vector(PP, 7, SAM2_SPACE)[0] == pytest.approx(half, abs=1e-6)

    # raising the score threshold drops the 0.5 exposed box: rederive must carry it over
    rules = ni.NudeNetSettings(min_score=0.6)
    ni.save_settings(ni.IndexSettings(rules=rules))
    assert ni.rederive(rules) == 1
    assert _vector(PP, 7, SAM2_SPACE)[0] == pytest.approx(1.05 / 1.2, abs=1e-6)
