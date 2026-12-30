"""Scalar precision-gate contract tests."""
import json

import numpy as np
import pytest

from conftest import make_image, make_tag, unit_vec
from app import auto_organize, classifiers, precision_gate, search


def test_scalar_features_use_top_three_and_neutral_missing_dino():
    clip = np.vstack([unit_vec(6, 0), unit_vec(6, 1)])
    prompt = [unit_vec(6, 0)]
    positive = np.vstack([unit_vec(6, 0), unit_vec(6, 1), unit_vec(6, 2), unit_vec(6, 3)])
    negative = np.vstack([unit_vec(6, 4), unit_vec(6, 5)])
    dino = [unit_vec(4, 0), None]
    features = precision_gate.build_scalar_features(
        clip, prompt, positive, negative, dino,
        [unit_vec(4, 0), unit_vec(4, 1)], [unit_vec(4, 2)], [1, 0])

    assert features.shape == (2, 8)
    # For clip row e0, top-3 positive mapped cosines are 1,.5,.5.
    assert np.isclose(features[0, 1], 2 / 3)
    assert np.isclose(features[0, 2], 0.5)
    assert np.isclose(features[0, 3], 1 / 6)
    assert features[0, 7] == 1.0
    assert np.allclose(features[1, 4:7], [0.5, 0.5, 0.0])
    assert features[1, 7] == 0.0


def test_threshold_requires_precision_and_several_predictions():
    good = precision_gate.choose_calibration_threshold(
        [1, 1, 1, 0, 0], [0.95, 0.94, 0.93, 0.2, 0.1])
    assert not good["allowed"] and good["threshold"] == 0.93
    assert good["reason"] == "insufficient_independent_evidence"
    bad = precision_gate.choose_calibration_threshold(
        [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6])
    assert not bad["allowed"]


def test_auto_precision_needs_independent_groups_and_confidence():
    y = [1] * 25 + [0] * 5
    scores = [0.95] * 25 + [0.1] * 5
    enough = precision_gate.choose_calibration_threshold(y, scores)
    assert enough["allowed"] and enough["evidence"]["lower_bound"] >= 0.90
    repeated = precision_gate.choose_calibration_threshold(
        y, scores, group_keys=["same-video"] * 25 + [f"negative:{i}" for i in range(5)])
    assert not repeated["allowed"] and repeated["evidence"]["n_groups"] == 1
    assert not precision_gate.precision_evidence([1] * 90 + [0] * 10, [0.99] * 100, 0.9)["allowed"]


def test_correlated_training_weights_cap_video_and_duplicate_groups():
    def sample(key, source, group, kind):
        return precision_gate.GateSample(key, kind, 1, None, 1, source,
                                         unit_vec(4, 0), None, group)
    frames = [sample(f"frame:{i}", "player" if i == 0 else "video_all", "video:1", "frame")
              for i in range(100)]
    weights = precision_gate.training_weights(frames)
    assert np.isclose(weights.sum(), 8.0)
    assert np.isclose(weights[0], weights[1] * 2)
    copies = [sample(f"image:{i}", "detail", "duplicate:1", "image") for i in range(20)]
    assert np.isclose(precision_gate.training_weights(copies).sum(), 1.0)


def test_train_features_exclude_same_video_and_duplicate_group():
    def sample(key, value, vector, group):
        return precision_gate.GateSample(key, "image", 1, None, value, "detail",
                                         vector, vector, group)
    rows = [sample("a", 1, unit_vec(4, 0), "copies"),
            sample("b", 1, unit_vec(4, 0), "copies"),
            sample("c", 1, unit_vec(4, 1), "other"),
            sample("d", 0, unit_vec(4, 2), "negative")]
    held_out = sample("test", 1, unit_vec(4, 0), "test")
    features = classifiers._features_for_samples([*rows, held_out], rows, [])
    assert features[0, 1] == features[0, 4] == 0.5
    assert features[-1, 1] > features[0, 1]


def test_weak_labels_cannot_supply_calibration_or_test_truth(app_db, monkeypatch):
    from app import labels
    tag_id = make_tag(app_db, "human-truth")
    assignments = {}
    for source, split in (("detail", "train"), ("auto", "calibration"), ("exclusive", "test")):
        for value, axis in ((1, 0), (-1, 1)):
            for i in range(3):
                image_id = make_image(app_db, f"{source}-{value}-{i}.jpg", unit_vec(4, axis))
                labels.record(image_id, tag_id, value, source=source)
                assignments[f"image:{image_id}"] = split
    monkeypatch.setattr(classifiers, "_assign_splits", lambda *args: assignments)
    result = classifiers.train(tag_id)
    assert result["ok"] and not result["auto_label_allowed"]
    assert result["n_calibration"] == result["n_test"] == 0
    row = app_db.query("SELECT metadata_json FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    metadata = json.loads(row["metadata_json"])
    assert not metadata["calibration_keys"] and not metadata["test_keys"]


def test_human_seed_and_suggestion_decisions_remain_validation_evidence(app_db, monkeypatch):
    from app import labels
    tag_id = make_tag(app_db, "human-sources")
    assignments = {}
    for source, split in (("detail", "train"), ("seed", "calibration"), ("suggestion", "test")):
        for value, axis in ((1, 0), (-1, 1)):
            for i in range(3):
                image_id = make_image(app_db, f"human-{source}-{value}-{i}.jpg", unit_vec(4, axis))
                labels.record(image_id, tag_id, value, source=source)
                assignments[f"image:{image_id}"] = split
    monkeypatch.setattr(classifiers, "_assign_splits", lambda *args: assignments)
    result = classifiers.train(tag_id)
    assert result["n_calibration"] == result["n_test"] == 6
    assert result["gate_status"] == "review_only"


@pytest.mark.parametrize("test_passes", [False, True])
def test_auto_write_requires_both_calibration_and_test_evidence(app_db, monkeypatch, test_passes):
    tag_id = make_tag(app_db, "test-failure")
    assignments, scores = {}, []
    for split, n_positive, n_negative in (("train", 3, 3), ("calibration", 25, 5), ("test", 25, 5)):
        for value, count, axis in ((1, n_positive, 0), (-1, n_negative, 1)):
            for i in range(count):
                image_id = make_image(app_db, f"{split}-{value}-{i}.jpg", unit_vec(4, axis))
                app_db.execute("INSERT INTO labels(image_id,tag_id,value,labeled_at) VALUES (?,?,?,?)",
                               (image_id, tag_id, value, app_db.now()))
                assignments[f"image:{image_id}"] = split
                scores.append((0.1 if value == 1 else 0.95) if split == "test" and not test_passes
                              else (0.95 if value == 1 else 0.1))
    monkeypatch.setattr(classifiers, "_assign_splits", lambda *args: assignments)
    monkeypatch.setattr(precision_gate, "sigmoid", lambda decision: np.asarray(scores))
    monkeypatch.setattr(classifiers, "rescore", lambda tag_id: 0)
    result = classifiers.train(tag_id)
    assert result["validation_precision"] == 1.0
    assert result["test_precision"] == (1.0 if test_passes else 0.0)
    assert result["gate_status"] == ("ready" if test_passes else "review_only")
    assert result["auto_label_allowed"] == test_passes


def test_legacy_gates_are_stale_and_upgrade_retrain_is_idempotent(app_db):
    tag_id = make_tag(app_db, "upgrade")
    for axis, value in ((0, 1), (1, -1)):
        for i in range(3):
            image_id = make_image(app_db, f"upgrade-{axis}-{i}.jpg", unit_vec(4, axis))
            app_db.execute("INSERT INTO labels(image_id,tag_id,value,labeled_at) VALUES (?,?,?,?)",
                           (image_id, tag_id, value, app_db.now()))
    assert classifiers.train(tag_id)["ok"]
    app_db.execute("UPDATE classifiers SET feature_schema='scalar-gate-v1' WHERE tag_id=?", (tag_id,))
    assert classifiers.gate_info(tag_id)["gate_status"] == "stale"
    classifiers.reconcile_gate_versions()
    classifiers.reconcile_gate_versions()
    assert len(app_db.query("SELECT 1 FROM jobs WHERE kind='retrain'")) == 1


def test_gate_training_uses_train_only_prototypes_and_excludes_uncertain(
        app_db, no_network_model, monkeypatch):
    monkeypatch.setattr(classifiers.visual_model, "active_key", lambda: None)
    tag_id = make_tag(app_db, "gate")
    for i in range(30):
        value = 1 if i < 15 else -1
        image_id = make_image(app_db, f"g{i}.jpg", unit_vec(8, i % 8))
        app_db.execute(
            "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
            (image_id, tag_id, value, app_db.now()))
    uncertain = make_image(app_db, "uncertain.jpg", unit_vec(8, 0))
    app_db.execute(
        "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,0,?)",
        (uncertain, tag_id, app_db.now()))

    result = classifiers.train(tag_id)
    assert result["ok"]
    row = app_db.query("SELECT * FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    assert row["feature_schema"] == precision_gate.FEATURE_SCHEMA
    assert json.loads(row["feature_names"]) == list(precision_gate.FEATURE_NAMES)
    assert np.frombuffer(row["coef"], dtype=np.float32).shape == (8,)
    assignment = json.loads(row["split_assignment"])
    metadata = json.loads(row["metadata_json"])
    assert f"image:{uncertain}" not in assignment
    assert set(metadata["clip_positive_keys"]).issubset(
        {key for key, split in assignment.items() if split == "train"})
    assert result["gate_status"] in ("ready", "review_only")


def test_source_weights_and_low_data_never_auto_write(app_db, no_network_model):
    assert precision_gate.source_weight("detail") == 1.0
    assert precision_gate.source_weight("review") == 1.0
    assert precision_gate.source_weight("exclusive") == 0.5
    assert precision_gate.source_weight("auto") == 0.25

    tag_id = make_tag(app_db, "low-data")
    for i in range(2):
        p = make_image(app_db, f"p{i}.jpg", unit_vec(4, 0))
        n = make_image(app_db, f"n{i}.jpg", unit_vec(4, 1))
        app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,1,?)",
                        (p, tag_id, app_db.now()))
        app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,-1,?)",
                        (n, tag_id, app_db.now()))
    result = classifiers.train(tag_id)
    assert result["ok"] and result["gate_status"] == "review_only"

    app_db.execute("UPDATE tags SET auto_hi=0.8, auto_lo=0.2 WHERE id=?", (tag_id,))
    candidate = make_image(app_db, "candidate.jpg", unit_vec(4, 0))
    app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,0.99)",
                    (candidate, tag_id))
    assert auto_organize.scan_tag(tag_id)["auto"] == 0


def test_per_tag_threshold_is_used_by_strict_and_explore():
    ids = [1, 2]
    tag_id = 99
    values = {tag_id: np.asarray([0.85, 0.75])}
    hard, soft = search.apply_tag_filters(
        ids, [tag_id], [], [], 0.35, values, match_mode="strict",
        tag_thresholds={tag_id: 0.8})
    assert hard == {1} and soft == set()
    hard, soft = search.apply_tag_filters(
        ids, [tag_id], [], [], 0.35, values, match_mode="explore",
        tag_thresholds={tag_id: 0.8})
    assert hard == {1} and soft == {2}


def test_dino_on_and_off_keep_the_same_gate_dimension(app_db, no_network_model, monkeypatch):
    tag_id = make_tag(app_db, "dino-switch")
    for i in range(2):
        for value, axis in ((1, 0), (-1, 1)):
            image_id = make_image(app_db, f"d{i}_{value}.jpg", unit_vec(4, axis))
            app_db.execute(
                "INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                (image_id, "dinov2-small", unit_vec(3, axis).tobytes()))
            app_db.execute(
                "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
                (image_id, tag_id, value, app_db.now()))

    monkeypatch.setattr(classifiers.visual_model, "active_key", lambda: "dinov2-small")
    assert classifiers.train(tag_id)["ok"]
    row = app_db.query("SELECT coef, dino_model_key FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    assert row["dino_model_key"] == "dinov2-small"
    assert np.frombuffer(row["coef"], dtype=np.float32).shape == (8,)

    monkeypatch.setattr(classifiers.visual_model, "active_key", lambda: None)
    assert classifiers.train(tag_id)["ok"]
    row = app_db.query("SELECT coef, dino_model_key FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    assert row["dino_model_key"] is None
    assert np.frombuffer(row["coef"], dtype=np.float32).shape == (8,)


def _reference_build_scalar_features(
    clip_vectors,
    prompt_embeddings=None,
    clip_positive_prototypes=None,
    clip_negative_prototypes=None,
    dino_vectors=None,
    dino_positive_prototypes=None,
    dino_negative_prototypes=None,
    dino_available=None,
):
    clip = np.asarray(clip_vectors, dtype=np.float32)
    if clip.ndim == 1:
        clip = clip.reshape(1, -1)
    n = clip.shape[0]
    prompt_rows = [precision_gate._unit(r) for r in precision_gate._prototype_rows(prompt_embeddings)]
    prompt_rows = [r for r in prompt_rows if r is not None]
    dino_rows = precision_gate._vector_rows(dino_vectors, n)
    if dino_available is None:
        available = np.asarray([precision_gate._unit(r) is not None for r in dino_rows], dtype=np.float64)
    else:
        available = np.where(np.asarray(dino_available, dtype=np.float64).reshape(-1) > 0, 1.0, 0.0)
    out = np.empty((n, len(precision_gate.FEATURE_NAMES)), dtype=np.float64)
    for i, clip_row in enumerate(clip):
        clip_unit = precision_gate._unit(clip_row)
        if prompt_rows and clip_unit is not None:
            compatible = [p for p in prompt_rows if p.shape == clip_unit.shape]
            prompt_score = (float(np.max(precision_gate.cosine_to_unit_interval(
                np.asarray(compatible) @ clip_unit))) if compatible else 0.5)
        else:
            prompt_score = 0.5
        clip_pos = precision_gate._topk_similarity(clip_row, clip_positive_prototypes)
        clip_neg = precision_gate._topk_similarity(clip_row, clip_negative_prototypes)
        dino_row = dino_rows[i] if available[i] else None
        dino_pos = precision_gate._topk_similarity(dino_row, dino_positive_prototypes)
        dino_neg = precision_gate._topk_similarity(dino_row, dino_negative_prototypes)
        if not available[i]:
            dino_pos = dino_neg = 0.5
        out[i] = (
            prompt_score, clip_pos, clip_neg, clip_pos - clip_neg,
            dino_pos, dino_neg, dino_pos - dino_neg if available[i] else 0.0, available[i],
        )
    return out


def test_vectorized_build_scalar_features_matches_reference_across_edge_cases():
    rng = np.random.default_rng(42)
    clip = rng.standard_normal((12, 8)).astype(np.float32)
    clip[3] = 0.0
    prompts = [rng.standard_normal(8).astype(np.float32), rng.standard_normal(4).astype(np.float32)]
    clip_pos = [rng.standard_normal(8).astype(np.float32) for _ in range(5)]
    clip_neg = [rng.standard_normal(8).astype(np.float32) for _ in range(2)]  # < TOP_K

    # 2D ndarray dino_vectors with explicit dino_available
    dino_arr = rng.standard_normal((12, 6)).astype(np.float32)
    dino_arr[4] = 0.0
    dino_pos = [rng.standard_normal(6).astype(np.float32) for _ in range(4)]
    dino_neg = []
    avail = np.array([1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1], dtype=np.float64)

    got = precision_gate.build_scalar_features(
        clip, prompts, clip_pos, clip_neg, dino_arr, dino_pos, dino_neg, avail)
    ref = _reference_build_scalar_features(
        clip, prompts, clip_pos, clip_neg, dino_arr, dino_pos, dino_neg, avail)
    np.testing.assert_allclose(got, ref, atol=1e-6)

    # List dino_vectors with None, zero-norm, mismatched dim, and implicit dino_available=None
    dino_list = [
        rng.standard_normal(6).astype(np.float32),
        None,
        np.zeros(6, dtype=np.float32),
        rng.standard_normal(4).astype(np.float32),  # incompatible with 6-dim prototypes
        *(rng.standard_normal(6).astype(np.float32) for _ in range(8)),
    ]
    got_list = precision_gate.build_scalar_features(
        clip, None, [], clip_neg, dino_list, dino_pos, dino_pos[:1], None)
    ref_list = _reference_build_scalar_features(
        clip, None, [], clip_neg, dino_list, dino_pos, dino_pos[:1], None)
    np.testing.assert_allclose(got_list, ref_list, atol=1e-6)


def test_gate_scoring_skips_duplicate_grouping_and_uses_cached_dino_matrices(
        app_db, no_network_model, monkeypatch):
    from app import hashing, models

    monkeypatch.setattr(classifiers.visual_model, "active_key", lambda: "dinov2-small")
    monkeypatch.setattr(models, "embed_text", lambda k, t: unit_vec(4, 0))
    tag_id = make_tag(app_db, "cached-dino")
    img_ids = []
    for i in range(4):
        axis = 0 if i < 2 else 1
        img_id = make_image(app_db, f"cd{i}.jpg", unit_vec(4, axis))
        app_db.execute(
            "INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
            (img_id, "dinov2-small", unit_vec(3, axis).tobytes()))
        app_db.execute(
            "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
            (img_id, tag_id, 1 if i < 2 else -1, app_db.now()))
        img_ids.append(img_id)

    assert classifiers.train(tag_id)["ok"]

    def no_dups(*args, **kwargs):
        raise AssertionError("_gate_prototypes must not run find_duplicate_groups")

    monkeypatch.setattr(hashing, "find_duplicate_groups", no_dups)

    emb_calls = []
    real_emb = search.embedding_matrix

    def spy_emb(key=None):
        emb_calls.append(key)
        return real_emb(key)

    monkeypatch.setattr(search, "embedding_matrix", spy_emb)

    # Warm / aligned image query
    _, clip_mat = real_emb("SigLIP2-B16")
    scores_aligned = classifiers.score_semantic_vectors(
        tag_id, "SigLIP2-B16", clip_mat, entity_ids=img_ids)
    assert scores_aligned is not None and len(scores_aligned) == 4
    assert emb_calls == ["dinov2-small"]

    # Partial/reordered image query
    scores_partial = classifiers.score_semantic_vectors(
        tag_id, "SigLIP2-B16", clip_mat[[2, 0]], entity_ids=[img_ids[2], img_ids[0]])
    np.testing.assert_allclose(scores_partial, [scores_aligned[2], scores_aligned[0]], atol=1e-6)

    # Video frame query (aligned and partial)
    vid = app_db.execute("INSERT INTO videos(path, missing) VALUES (?,0)", ("v.mp4",))
    for ts, axis in ((1.0, 0), (2.5, 1)):
        app_db.execute(
            "INSERT INTO video_frames(video_id, ts, model, vector) VALUES (?,?,?,?)",
            (vid, ts, "SigLIP2-B16", unit_vec(4, axis).tobytes()))
        app_db.execute(
            "INSERT INTO video_frames(video_id, ts, model, vector) VALUES (?,?,?,?)",
            (vid, ts, "dinov2-small", unit_vec(3, axis).tobytes()))
    search.invalidate_video_cache()

    vf_calls = []
    real_vf = search.video_frame_matrix

    def spy_vf(key=None):
        vf_calls.append(key)
        return real_vf(key)

    monkeypatch.setattr(search, "video_frame_matrix", spy_vf)
    vids, ts_arr, vclip = real_vf("SigLIP2-B16")
    vscores = classifiers.score_semantic_vectors(
        tag_id, "SigLIP2-B16", vclip, entity_ids=vids, frame_ts=ts_arr)
    assert vscores is not None and len(vscores) == 2
    assert vf_calls == ["dinov2-small"]
    vscores_rev = classifiers.score_semantic_vectors(
        tag_id, "SigLIP2-B16", vclip[[1, 0]], entity_ids=vids[[1, 0]], frame_ts=ts_arr[[1, 0]])
    np.testing.assert_allclose(vscores_rev, [vscores[1], vscores[0]], atol=1e-6)
