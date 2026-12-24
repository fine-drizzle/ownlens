"""POSE-P3 — search.py's pose_like condition and apply_tag_filters'
extra_confidence extension. legacy/docs/PLAN-POSE-V2.md §P3."""
import numpy as np
from conftest import make_image, make_tag

import app.pose as pose
import app.search as search

DIM = 8
N = pose.N_BONES


def _bones2(direction) -> np.ndarray:
    v = np.array(direction, dtype=np.float64)
    v = v / np.linalg.norm(v)
    return np.tile(v.astype(np.float32), (N, 1))


def _insert_pose(db_mod, image_id, d2):
    from conftest import insert_pose_instance
    insert_pose_instance(db_mod, image_id, desc=d2, quality=0.8)


# ---------- apply_tag_filters(extra_confidence=) ----------

def unit_vec(dim, axis):
    v = np.zeros(dim, dtype=np.float32)
    v[axis] = 1.0
    return v


def test_extra_confidence_none_matches_original_behavior(app_db):
    a = make_tag(app_db, "a")
    ids = [make_image(app_db, f"i{i}.jpg", unit_vec(DIM, i)) for i in range(4)]
    for iid, s in zip(ids, [0.9, 0.5, 0.3, 0.1]):
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)", (iid, a, s))

    hard, soft = search.apply_tag_filters(ids, [a], [], [], threshold=0.5)

    assert hard == {ids[0], ids[1]}   # >= 0.5
    assert soft == {ids[2]}           # [0.20, 0.5)


def test_extra_confidence_folds_in_via_min_with_require(app_db):
    a = make_tag(app_db, "a")
    ids = [make_image(app_db, f"i{i}.jpg", unit_vec(DIM, i)) for i in range(2)]
    for iid in ids:
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)", (iid, a, 0.9))
    extra = np.array([0.9, 0.1])   # second image fails the extra condition

    hard, soft = search.apply_tag_filters(ids, [a], [], [], threshold=0.5, extra_confidence=extra)

    assert hard == {ids[0]}
    assert ids[1] not in hard and ids[1] not in soft   # 0.1 < SOFT_MATCH_FLOOR (0.20)


def test_extra_confidence_alone_with_any_of_still_intersects(app_db):
    """Regression case for the has_require_like fix: extra_confidence with
    an EMPTY require list must still intersect with any_of, not be silently
    dropped because `if require` was false."""
    a = make_tag(app_db, "a")
    ids = [make_image(app_db, f"i{i}.jpg", unit_vec(DIM, i)) for i in range(2)]
    for iid in ids:
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)", (iid, a, 0.9))
    extra = np.array([0.9, 0.1])

    hard, soft = search.apply_tag_filters(ids, [], [a], [], threshold=0.5, extra_confidence=extra)

    assert hard == {ids[0]}   # ids[1] would wrongly pass if extra_confidence were ignored


# ---------- search(pose_like=) ----------

def test_search_without_pose_like_is_unaffected(app_db):
    make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    r1 = search.search(media="photo")
    r2 = search.search(media="photo", pose_like=None)
    assert r1 == r2


def test_pose_like_intersects_with_require_tag(app_db):
    tag_id = make_tag(app_db, "旗袍")
    q_img = make_image(app_db, "q.jpg", unit_vec(DIM, 0))
    both_img = make_image(app_db, "both.jpg", unit_vec(DIM, 1))    # tag + matching pose
    only_tag_img = make_image(app_db, "onlytag.jpg", unit_vec(DIM, 2))   # tag, no pose
    only_pose_img = make_image(app_db, "onlypose.jpg", unit_vec(DIM, 3))  # pose, no tag

    for iid in (both_img, only_tag_img):
        app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,1,?)",
                        (iid, tag_id, app_db.now()))
    _insert_pose(app_db, q_img, _bones2([1, 0]))
    _insert_pose(app_db, both_img, _bones2([1, 0]))       # identical pose
    _insert_pose(app_db, only_pose_img, _bones2([1, 0]))  # identical pose, no tag
    pose.invalidate_cache()

    r = search.search(media="photo", require=[tag_id],
                      pose_like={"image_id": q_img, "space": "pose2d", "strictness": "寬"})

    ids = {it["id"] for it in r["items"]}
    assert ids == {both_img}   # only the one satisfying BOTH conditions


def test_pose_like_excludes_the_query_image_itself(app_db):
    q_img = make_image(app_db, "q.jpg", unit_vec(DIM, 0))
    _insert_pose(app_db, q_img, _bones2([1, 0]))
    pose.invalidate_cache()

    r = search.search(media="photo",
                      pose_like={"image_id": q_img, "space": "pose2d", "strictness": "寬"})

    assert all(it["id"] != q_img for it in r["items"])


def test_api_search_accepts_pose_like_param(app_db, api_client):
    tag_id = make_tag(app_db, "a")
    q_img = make_image(app_db, "q.jpg", unit_vec(DIM, 0))
    hit_img = make_image(app_db, "h.jpg", unit_vec(DIM, 1))
    _insert_pose(app_db, q_img, _bones2([1, 0]))
    _insert_pose(app_db, hit_img, _bones2([1, 0]))
    pose.invalidate_cache()

    r = api_client.get(f"/api/search?media=photo&pose_like={q_img}&pose_like_space=pose2d")

    assert r.status_code == 200
    ids = {it["id"] for it in r.json()["items"]}
    assert hit_img in ids and q_img not in ids
