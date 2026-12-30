"""Skeleton-vs-DINO comparison for person-level pose retrieval.

These tests deliberately use synthetic vectors in ``pose_dino_embeddings``.
They protect the comparison contract without loading a DINO checkpoint or
opening image files: similar search keeps skeleton distance as its admission
gate, while debug retains rejected candidates for inspection.
"""

import json

import numpy as np
from PIL import Image

from conftest import make_image

import app.pose as pose
from app.visual_model import DEFAULT_VISUAL_MODEL


N = pose.N_BONES
DINO_MODEL = DEFAULT_VISUAL_MODEL


def _bones2(direction) -> np.ndarray:
    value = np.asarray(direction, dtype=np.float64)
    value /= np.linalg.norm(value)
    return np.tile(value.astype(np.float32), (N, 1))


def _insert_instance(db_mod, image_id: int, d2: np.ndarray) -> int:
    conf2 = np.ones(N, dtype=np.float32)
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    return db_mod.execute(
        "INSERT INTO pose_instances "
        "(image_id, person_idx, bbox, kp2d, desc2d, desc2d_mirror, conf2d, quality2d) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (image_id, 0, json.dumps([0.1, 0.1, 0.9, 0.9]), kp.tobytes(),
         d2.tobytes(), d2.tobytes(), conf2.tobytes(), 0.8),
    )


def _insert_dino(db_mod, instance_id: int, vector) -> None:
    db_mod.execute(
        "INSERT INTO pose_dino_embeddings(pose_instance_id, model, vector) VALUES (?,?,?)",
        (instance_id, DINO_MODEL,
         np.asarray(vector, dtype=np.float32).tobytes()),
    )


def _set_dino_active(db_mod) -> None:
    # The comparison path reads the selected visual model, but this does not
    # load it.  The vectors above are already persisted in the test database.
    db_mod.set_setting("visual_model", DINO_MODEL)


def test_similar_pose_exposes_skeleton_and_dino_rankings_without_admitting_far_pose(
        app_db):
    query = make_image(app_db, "dino-q.jpg", np.zeros(4, dtype=np.float32))
    skeleton_first = make_image(
        app_db, "skeleton-first.jpg", np.zeros(4, dtype=np.float32))
    dino_first = make_image(
        app_db, "dino-first.jpg", np.zeros(4, dtype=np.float32))
    skeleton_rejected = make_image(
        app_db, "skeleton-rejected.jpg", np.zeros(4, dtype=np.float32))

    q_inst = _insert_instance(app_db, query, _bones2([1.0, 0.0]))
    a_inst = _insert_instance(
        app_db, skeleton_first, _bones2([1.0, 0.0]))
    # Still inside the medium 2D pose cutoff, but below the exact skeleton
    # match so DINO has a meaningful chance to change the order.
    b_inst = _insert_instance(
        app_db, dino_first, _bones2([0.98, 0.20]))
    c_inst = _insert_instance(
        app_db, skeleton_rejected, _bones2([0.0, 1.0]))

    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _insert_dino(app_db, q_inst, q_vec)
    _insert_dino(app_db, a_inst, -q_vec)
    _insert_dino(app_db, b_inst, q_vec)
    _insert_dino(app_db, c_inst, q_vec)
    _set_dino_active(app_db)
    pose.invalidate_cache()

    result = pose.similar_by_pose(
        query, strictness="中", limit=10, space="pose2d")

    # Existing pure-skeleton output remains available and keeps its original
    # order: exact pose before the slightly different accepted pose.
    assert [item["id"] for item in result["items"]] == [skeleton_first, dino_first]
    # DINO can rerank only this accepted set; the orthogonal pose is never
    # admitted just because its DINO vector is identical to the query's.
    assert [item["id"] for item in result["hybrid_items"]] == [dino_first, skeleton_first]
    assert skeleton_rejected not in [item["id"] for item in result["hybrid_items"]]
    assert result["dino_comparison"]["available"] is True

    for item in result["hybrid_items"]:
        explain = item["explain"]
        assert isinstance(explain["dino_similarity"], float)
        assert isinstance(explain["hybrid_score"], float)
        assert isinstance(explain["skeleton_rank"], int)
        assert explain["dino_available"] is True


def test_pose_debug_keeps_rejected_skeleton_candidates_and_adds_dino_metrics(app_db):
    query = make_image(app_db, "debug-dino-q.jpg", np.zeros(4, dtype=np.float32))
    accepted = make_image(app_db, "debug-dino-hit.jpg", np.zeros(4, dtype=np.float32))
    rejected = make_image(app_db, "debug-dino-far.jpg", np.zeros(4, dtype=np.float32))

    q_inst = _insert_instance(app_db, query, _bones2([1.0, 0.0]))
    a_inst = _insert_instance(app_db, accepted, _bones2([1.0, 0.0]))
    c_inst = _insert_instance(app_db, rejected, _bones2([0.0, 1.0]))
    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _insert_dino(app_db, q_inst, q_vec)
    _insert_dino(app_db, a_inst, q_vec)
    _insert_dino(app_db, c_inst, q_vec)
    _set_dino_active(app_db)
    pose.invalidate_cache()

    result = pose.debug_by_pose(
        query, strictness="中", space="pose2d", limit=10)

    assert any(item["id"] == accepted for item in result["candidates"])
    assert any(item["id"] == rejected and not item["accepted"]
               for item in result["candidates"])
    hybrid_ids = [item["id"] for item in result["hybrid_candidates"]]
    assert hybrid_ids == [accepted, rejected]
    hybrid_by_id = {item["id"]: item for item in result["hybrid_candidates"]}
    assert hybrid_by_id[accepted]["accepted"] is True
    assert hybrid_by_id[rejected]["accepted"] is False
    for hybrid in result["hybrid_candidates"]:
        assert isinstance(hybrid["dino_similarity"], float)
        assert isinstance(hybrid["hybrid_score"], float)
        assert isinstance(hybrid["skeleton_rank"], int)
        assert hybrid["dino_available"] is True


def test_person_crop_bounds_and_dino_persistence_without_loading_model(app_db):
    rgb = Image.new("RGB", (100, 80), (0, 0, 0))
    crop = pose._person_crop(rgb, [0.20, 0.25, 0.60, 0.75])
    assert crop is not None
    assert crop.size == (50, 48)  # 10% max-axis margin, clamped to image bounds
    assert pose._person_crop(rgb, None) is None

    image_id = make_image(app_db, "store-dino.jpg", np.zeros(4, dtype=np.float32))
    instance_id = _insert_instance(app_db, image_id, _bones2([1.0, 0.0]))
    vector = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    pose._store_person_dino(
        app_db.get_conn(), image_id,
        [{"person_idx": 0, "dino_cls": vector}], DINO_MODEL)

    rows = app_db.query(
        "SELECT pose_instance_id, model, vector FROM pose_dino_embeddings "
        "WHERE pose_instance_id=? AND model=?", (instance_id, DINO_MODEL))
    assert len(rows) == 1
    assert rows[0]["pose_instance_id"] == instance_id
    np.testing.assert_array_equal(
        np.frombuffer(rows[0]["vector"], dtype=np.float32), vector)
