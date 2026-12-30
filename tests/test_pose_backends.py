"""Static contracts for the pose-model comparison backend (app/pose_backends.py).

Real model inference is intentionally skipped here — it needs hundreds of MB of weights
and produces output meant for visual inspection rather than exact assertions. What we
can verify automatically are the invariants that keep the frontend from breaking: edge
indices stay within the Halpe-26 keypoint count, each backend maps to an existing
variant in pose.py, and list_backends() has the expected shape.

Out-of-bounds edges are the easiest bug to miss visually: rendering silently drops a
bone or connects the wrong joints without throwing.
"""
import app.pose as pose
import app.pose_backends as pb


def test_halpe26_edges_within_the_keypoint_count():
    flat = [i for edge in pb.EDGES_HALPE26 for i in edge]
    assert min(flat) >= 0
    assert max(flat) < pose.N_KEYPOINTS


def test_no_self_loop_or_duplicate_edges():
    assert all(a != b for a, b in pb.EDGES_HALPE26), "halpe26 has a self-loop"
    canon = {tuple(sorted(e)) for e in pb.EDGES_HALPE26}
    assert len(canon) == len(pb.EDGES_HALPE26), "halpe26 has a duplicate edge"


def test_halpe26_covers_every_keypoint():
    """All 26 points must be connected to the skeleton so the frontend draws no isolated points."""
    used = {i for edge in pb.EDGES_HALPE26 for i in edge}
    assert used == set(range(pose.N_KEYPOINTS))


def test_backends_reference_real_model_urls():
    for spec in pb.BACKENDS.values():
        assert spec["variant"] in pose.MODEL_URLS
        assert spec["variant"] in pose.POSE_VARIANTS
    # The person-box detector is the shared first stage; without it _detect raises KeyError.
    assert pose.DETECTOR_MODEL in pose.MODEL_URLS


def test_the_indexing_variant_is_offered_for_comparison():
    """The indexing model must also appear in the comparison panel so users can compare
    stored skeletons against live panel output."""
    variants = {spec["variant"] for spec in pb.BACKENDS.values()}
    assert str(pose.DEFAULT_CONFIG["model_variant"]) in variants


def test_list_backends_shape():
    listed = pb.list_backends()
    assert [b["id"] for b in listed] == list(pb.BACKENDS)
    for b in listed:
        # license/detector feed the UI license chip: clicking a backend downloads its
        # weights on first use, so the license must accompany the button (see tests/test_model_licenses.py).
        assert set(b) == {"id", "label", "installed", "license", "detector"}
        assert isinstance(b["installed"], bool)
        assert b["label"]
        assert b["license"]["label"]
        assert b["detector"]["id"] and b["detector"]["license"]["label"]
