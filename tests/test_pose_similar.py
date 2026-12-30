"""similar_by_pose / similarity_scores / debug_by_pose over the single
image-plane descriptor space."""
import numpy as np
from conftest import bone_directions as _bones2
from conftest import insert_pose_instance, make_image

import app.pose as pose

N = pose.N_BONES


def _insert_instance(db_mod, image_id, *, d2=None, q2=0.8):
    insert_pose_instance(db_mod, image_id, desc=d2, quality=q2)


def test_legacy_space_alias_still_works(app_db):
    """"pose" was the old 3D space's name. It has to keep resolving rather
    than 400, because old bookmarks and saved filters still carry it."""
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))
    hit_img = make_image(app_db, "h.jpg", np.zeros(4, dtype="float32"))
    _insert_instance(app_db, q_img, d2=_bones2([1, 0]))
    _insert_instance(app_db, hit_img, d2=_bones2([1, 0]))
    pose.invalidate_cache()

    legacy = pose.similar_by_pose(q_img, strictness=None, limit=10, space="pose")
    current = pose.similar_by_pose(q_img, strictness=None, limit=10, space="pose2d")

    assert legacy["total"] == current["total"] == 1
    assert legacy["items"][0]["id"] == hit_img


def test_no_detection_at_all_gives_generic_message(app_db):
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))

    result = pose.similar_by_pose(q_img, strictness=None, limit=10, space="pose2d")

    assert result["total"] == 0
    assert result["message"] == "這張圖沒有偵測到人物姿態"


def test_only_similar_descriptors_are_returned(app_db):
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))
    hit_img = make_image(app_db, "h.jpg", np.zeros(4, dtype="float32"))
    decoy_img = make_image(app_db, "d.jpg", np.zeros(4, dtype="float32"))

    q2d = _bones2([1, 0])
    _insert_instance(app_db, hit_img, d2=q2d)                 # identical
    _insert_instance(app_db, decoy_img, d2=_bones2([0, 1]))   # orthogonal -> 0.5
    _insert_instance(app_db, q_img, d2=q2d)
    pose.invalidate_cache()

    result = pose.similar_by_pose(q_img, strictness="寬", limit=10, space="pose2d")

    ids = [it["id"] for it in result["items"]]
    assert hit_img in ids
    assert decoy_img not in ids


def test_strictness_group_is_read_from_config(app_db, monkeypatch):
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))
    hit_img = make_image(app_db, "h.jpg", np.zeros(4, dtype="float32"))
    _insert_instance(app_db, q_img, d2=_bones2([1, 0]))
    _insert_instance(app_db, hit_img, d2=_bones2([0, 1]))   # orthogonal -> distance 0.5
    pose.invalidate_cache()

    custom = dict(pose.config())
    custom["strictness"] = {"中": {"max_distance": 0.9, "min_bones": 1, "min_quality": 0.1}}
    monkeypatch.setattr(pose, "config", lambda: custom)

    result = pose.similar_by_pose(q_img, strictness="中", limit=10, space="pose2d")

    assert any(it["id"] == hit_img for it in result["items"])


# ---------- POSE-P3: similarity_scores() ----------

def test_similarity_scores_excludes_incomparable_and_self(app_db):
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))
    close_img = make_image(app_db, "close.jpg", np.zeros(4, dtype="float32"))
    _insert_instance(app_db, q_img, d2=_bones2([1, 0]))
    _insert_instance(app_db, close_img, d2=_bones2([1, 0]))   # identical -> distance 0
    pose.invalidate_cache()

    scores = pose.similarity_scores(q_img, space="pose2d", strictness="中")

    assert q_img not in scores            # never includes itself
    assert scores[close_img] > 0.99       # near-identical -> score near 1


def test_similarity_scores_applies_selected_max_distance(app_db):
    """Combined pose filters must not re-admit poses rejected by strictness."""
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))
    far_img = make_image(app_db, "far.jpg", np.zeros(4, dtype="float32"))
    _insert_instance(app_db, q_img, d2=_bones2([1, 0]))
    _insert_instance(app_db, far_img, d2=_bones2([0, 1]))   # orthogonal -> distance 0.5
    pose.invalidate_cache()

    scores = pose.similarity_scores(q_img, space="pose2d", strictness="嚴")

    assert far_img not in scores


def test_similarity_scores_empty_when_query_has_no_pose(app_db):
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))

    assert pose.similarity_scores(q_img, space="pose2d") == {}


def test_api_similar_endpoint_accepts_pose2d(app_db, api_client):
    q_img = make_image(app_db, "q.jpg", np.zeros(4, dtype="float32"))
    _insert_instance(app_db, q_img, d2=_bones2([1, 0]))
    pose.invalidate_cache()

    r = api_client.get(f"/api/similar/{q_img}?space=pose2d")

    assert r.status_code == 200
    assert r.json()["total"] == 0   # only instance is itself -- excluded from its own results


def test_api_rejects_unknown_pose_strictness(api_client):
    response = api_client.get("/api/similar/999?space=pose2d&strictness=typo")

    assert response.status_code == 400
    assert "strictness must be one of" in response.json()["detail"]



def test_low_quality_query_is_rejected_instead_of_forced(app_db):
    q_img = make_image(app_db, "q-low.jpg", np.zeros(4, dtype="float32"))
    hit_img = make_image(app_db, "hit.jpg", np.zeros(4, dtype="float32"))
    _insert_instance(app_db, q_img, d2=_bones2([1, 0]), q2=0.2)
    _insert_instance(app_db, hit_img, d2=_bones2([1, 0]), q2=0.8)
    pose.invalidate_cache()

    result = pose.similar_by_pose(
        q_img, strictness="中", limit=10, space="pose2d")

    assert result["total"] == 0
    assert "信心太低" in result["message"]


def test_pose_result_explains_occlusion_and_mirror_decision(app_db):
    q_img = make_image(app_db, "q-explain.jpg", np.zeros(4, dtype="float32"))
    hit_img = make_image(app_db, "hit-explain.jpg", np.zeros(4, dtype="float32"))
    query = _bones2([1, 0])
    _insert_instance(app_db, q_img, d2=query, q2=0.8)
    _insert_instance(app_db, hit_img, d2=query, q2=0.8)
    pose.invalidate_cache()

    result = pose.similar_by_pose(
        q_img, strictness="中", limit=10, space="pose2d")

    explain = result["items"][0]["explain"]
    assert explain["raw_pose_distance"] == 0.0
    assert explain["occlusion_penalty"] == 0.0
    assert explain["query_coverage"] == 1.0
    assert explain["matched_bones"] == pose.N_BONES
    assert explain["mirrored"] is False
    assert explain["query_quality"] == 0.8
def test_pose_debug_exposes_pair_metrics_and_rejected_neighbors(app_db):
    q_img = make_image(app_db, "debug-q.jpg", np.zeros(4, dtype="float32"))
    close_img = make_image(app_db, "debug-close.jpg", np.zeros(4, dtype="float32"))
    far_img = make_image(app_db, "debug-far.jpg", np.zeros(4, dtype="float32"))
    query = _bones2([1, 0])
    _insert_instance(app_db, q_img, d2=query)
    _insert_instance(app_db, close_img, d2=query)
    _insert_instance(app_db, far_img, d2=_bones2([0, 1]))
    pose.invalidate_cache()

    debug = pose.debug_by_pose(q_img, strictness="中", space="pose2d", limit=10)

    assert debug["query"]["id"] == q_img
    assert debug["threshold"]["max_distance"] == 0.14
    assert debug["bones"][0]["name"] == "脊柱"
    assert debug["bones"][0]["weight"] == 5.0
    assert debug["candidates"][0]["id"] == close_img
    assert debug["candidates"][0]["instance_id"] > 0
    assert len(debug["candidates"][0]["bones"]) == pose.N_BONES
    assert debug["candidates"][0]["accepted"] is True
    assert any(c["id"] == far_img and not c["accepted"] for c in debug["candidates"])


def test_api_pose_debug_route_returns_inspection_payload(app_db, api_client):
    q_img = make_image(app_db, "debug-api-q.jpg", np.zeros(4, dtype="float32"))
    hit_img = make_image(app_db, "debug-api-hit.jpg", np.zeros(4, dtype="float32"))
    query = _bones2([1, 0])
    _insert_instance(app_db, q_img, d2=query)
    _insert_instance(app_db, hit_img, d2=query)
    pose.invalidate_cache()

    response = api_client.get(
        f"/api/pose/debug/{q_img}?space=pose2d&strictness=中")

    assert response.status_code == 200
    payload = response.json()
    assert payload["query"]["id"] == q_img
    assert payload["candidates"][0]["id"] == hit_img

