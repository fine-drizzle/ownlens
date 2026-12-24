"""Retrieval behavior for body articulation; no models or private media."""
import numpy as np
import pytest

from app import pose
from conftest import insert_pose_instance, make_image, make_video, synth_kp2d


def _rotate(desc, degrees):
    angles = np.deg2rad(degrees)
    c, s = np.cos(angles), np.sin(angles)
    return np.stack((desc[:, 0] * c - desc[:, 1] * s,
                     desc[:, 0] * s + desc[:, 1] * c), axis=1).astype(np.float32)


def _cases():
    kp, vis = synth_kp2d()
    inst = pose.build_instance_2d(kp, vis, 1.0)
    query = inst["desc2d"]
    # Equal per-bone errors: one body leans coherently, the other changes
    # hip flexion, leg spread and knee bend by rotating adjacent bones apart.
    coherent = _rotate(query, 30)
    angles = np.full(pose.N_BONES, 30.0)
    angles[[0, 9, 10]] = -30
    articulated = _rotate(query, angles)
    return query, coherent, articulated


def test_joint_structure_breaks_equal_bone_direction_tie():
    q, coherent, articulated = _cases()
    conf = np.ones(pose.N_BONES)
    out = pose._masked_distance_components(
        np.stack([coherent, articulated]), np.stack([conf, conf]), q, conf, .45, 3)
    assert out["raw_distance"][0] == pytest.approx(out["raw_distance"][1], abs=1e-7)
    assert out["joint_penalty"][0] < 1e-7
    assert out["joint_penalty"][1] > .05
    assert out["distance"][1] > out["distance"][0] + .05


@pytest.mark.parametrize("relation,bone", [(0, 8), (2, 10), (3, 9), (4, 11), (7, 5)])
def test_bending_to_opposite_sides_is_distinct(relation, bone):
    q = np.tile([1., 0.], (pose.N_BONES, 1))
    candidate = q.copy()
    q[bone] = [np.cos(np.pi / 6), np.sin(np.pi / 6)]
    candidate[bone] = [np.cos(np.pi / 6), -np.sin(np.pi / 6)]
    conf = np.ones(pose.N_BONES)
    out = pose._joint_angle_components(candidate[None], conf[None], q, conf, .45)
    assert out["errors"][0, relation] * 180 == pytest.approx(60)


def test_joint_angles_wrap_at_180_degrees():
    q = np.tile([1., 0.], (pose.N_BONES, 1))
    candidate = q.copy()
    q[8] = [np.cos(np.deg2rad(179)), np.sin(np.deg2rad(179))]
    candidate[8] = [q[8, 0], -q[8, 1]]
    conf = np.ones(pose.N_BONES)
    out = pose._joint_angle_components(candidate[None], conf[None], q, conf, .45)
    assert out["errors"][0, 0] * 180 == pytest.approx(2)


def test_occluded_knee_is_not_invented_and_half_body_still_matches():
    q, _, changed = _cases()
    conf = np.ones(pose.N_BONES)
    half = conf.copy()
    half[8:] = 0
    out = pose._joint_angle_components(changed[None], half[None], q, conf, .45)
    assert not out["valid"][0, :5].any()
    distance = pose.masked_distance(q[None], conf[None], q, half, .45, 3)[0]
    assert distance == pytest.approx(0, abs=1e-7)


def test_asymmetric_pose_with_occlusion_matches_its_real_mirror():
    kp, vis = synth_kp2d()
    kp[pose.L_KN] = [.8, .6]
    kp[pose.L_AN] = [.7, .8]
    vis[pose.R_WR] = .1
    inst = pose.build_instance_2d(kp, vis, 1.0)
    mirror = pose.build_instance_2d(pose._mirror_keypoints_2d(kp), vis[pose.SYM], 1.0)
    out = pose.distance_to_all_details(
        inst["desc2d"], inst["desc2d_mirror"], inst["conf2d"],
        mirror["desc2d"][None], mirror["conf2d"][None], .45, 3)
    assert out["mirrored"][0]
    assert out["distance"][0] < 1e-7
    assert out["joint_penalty"][0] < 1e-7


def test_zero_weight_restores_direction_only_score(monkeypatch):
    q, _, changed = _cases()
    monkeypatch.setattr(pose, "config", lambda: {**pose.DEFAULT_CONFIG, "joint_angle_weight": 0})
    conf = np.ones(pose.N_BONES)
    out = pose._masked_distance_components(changed[None], conf[None], q, conf, .45, 3)
    assert out["distance"][0] == out["raw_distance"][0]


def test_no_visible_relations_and_empty_library_are_safe():
    q, _, _ = _cases()
    conf = np.zeros(pose.N_BONES)
    conf[[3, 12, 13]] = 1  # independent detail bones, no claimed joint evidence
    out = pose._masked_distance_components(q[None], conf[None], q, conf, .45, 3)
    assert out["matched_relations"][0] == 0
    assert np.isfinite(out["distance"][0])
    empty = pose.distance_to_all_details(q, q, conf, np.empty((0, 14, 2)),
                                         np.empty((0, 14)), .45, 3)
    assert empty["distance"].size == 0


def test_photo_frame_instance_and_debug_use_the_same_joint_score(app_db, api_client):
    q, coherent, articulated = _cases()
    image_ids, instance_ids = [], []
    for name, desc in [("query", q), ("coherent", coherent), ("articulated", articulated)]:
        image_id = make_image(app_db, name + ".jpg", np.zeros(4, dtype=np.float32))
        image_ids.append(image_id)
        instance_ids.append(insert_pose_instance(app_db, image_id, desc=desc))
    video = make_video(app_db, "poses.mp4")
    conf = np.ones(pose.N_BONES, dtype=np.float32).tobytes()
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32).tobytes()
    for ts, desc in [(0., q), (1., coherent), (2., articulated)]:
        app_db.execute(
            "INSERT INTO video_pose_instances(video_id,ts,person_idx,kp2d,desc2d,"
            "desc2d_mirror,conf2d,quality2d) VALUES (?,?,?,?,?,?,?,?)",
            (video, ts, 0, kp, desc.tobytes(), desc.tobytes(), conf, .8))
    pose.invalidate_cache()
    try:
        photo_scores = pose.similarity_scores(image_ids[0], strictness="寬")
        frame_scores = pose.video_frame_similarity_scores(image_ids[0], "寬")
        from_frame = pose.similarity_scores_from_frame(video, 0., "寬")
        frames_from_frame = pose.video_frame_similarity_scores_from_frame(video, 0., "寬")
        assert photo_scores[image_ids[1]] > photo_scores[image_ids[2]]
        for i in (1, 2):
            assert photo_scores[image_ids[i]] == pytest.approx(frame_scores[(video, float(i))])
            assert photo_scores[image_ids[i]] == pytest.approx(from_frame[image_ids[i]])
            assert photo_scores[image_ids[i]] == pytest.approx(frames_from_frame[(video, float(i))])
        debug = api_client.get(f"/api/pose/debug/{image_ids[0]}?strictness=寬").json()
        result = api_client.get(f"/api/similar/{image_ids[0]}?space=pose2d&strictness=寬").json()
        assert [c["id"] for c in debug["candidates"]] == image_ids[1:]
        assert [c["id"] for c in result["items"]] == image_ids[1:]
        explain = result["items"][1]["explain"]
        inspected = debug["candidates"][1]
        assert explain["joint_penalty"] == inspected["joint_penalty"] > .05
        assert explain["occlusion_penalty"] == inspected["occlusion_penalty"] == 0
        assert len(inspected["relations"]) == 10
        assert any(r["error_degrees"] > 50 for r in inspected["relations"])
        instance_scores, message = pose.instance_similarity_scores(instance_ids[0], strictness="寬")
        assert message is None
        for i in (1, 2):
            assert instance_scores[(pose.SCOPE_POSE_INSTANCE, instance_ids[i])] == pytest.approx(
                photo_scores[image_ids[i]])
        strict = pose.similar_by_pose(image_ids[0], "嚴")
        assert [c["id"] for c in strict["items"]] == [image_ids[1]]
    finally:
        pose.invalidate_cache()


def test_orientation_penalty_is_not_reported_as_occlusion(app_db):
    q, _, _ = _cases()
    ids = [make_image(app_db, name, np.zeros(4, dtype=np.float32))
           for name in ("front.jpg", "side.jpg")]
    for image_id, direction in zip(ids, ("front", "side")):
        insert_pose_instance(app_db, image_id, desc=q, orientation=direction, confidence=.9)
    pose.invalidate_cache()
    try:
        out = pose.similar_by_pose(ids[0], "寬")
        explain = out["items"][0]["explain"]
        assert explain["orientation_penalty"] > 0
        assert explain["occlusion_penalty"] == 0
        assert explain["joint_penalty"] == 0
    finally:
        pose.invalidate_cache()
