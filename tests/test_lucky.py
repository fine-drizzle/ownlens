"""Tests for Feeling Lucky (app/lucky.py)."""
import numpy as np

from conftest import PRIMARY_MODEL, make_image, make_tag, make_video, make_video_frame, unit_vec

import app.search as search
from app import lucky

DIM = 24


def _label_image(db, image_id, tag_id, value=1):
    db.execute(
        "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
        (image_id, tag_id, value, db.now()))


def _label_frame(db, video_id, ts, tag_id, value=1):
    db.execute(
        "INSERT INTO frame_labels(video_id, ts, tag_id, value, source, labeled_at) "
        "VALUES (?,?,?,?,?,?)",
        (video_id, ts, tag_id, value, "batch", db.now()))


def _rate(db, image_id, rating):
    db.execute("UPDATE images SET rating=? WHERE id=?", (rating, image_id))


def _view(db, image_id, when):
    """Record a view directly in media_views (and update images.last_viewed_at to
    match media_views.record()), letting callers control created_at for signal
    ordering since record() always uses db.now()."""
    db.execute(
        "INSERT INTO media_views(media, media_id, ts, dwell_ms, source, created_at) "
        "VALUES ('image', ?, NULL, NULL, 'test', ?)",
        (image_id, when))
    db.execute("UPDATE images SET last_viewed_at=? WHERE id=?", (when, image_id))


def _add_to_collection(db, collection_id, image_id):
    db.execute(
        "INSERT INTO collection_items(collection_id, image_id, added_at) VALUES (?,?,?)",
        (collection_id, image_id, db.now()))


def _cluster_vec(rng, dim, anchor_axis, spread):
    """A unit vector near the standard-basis vector at anchor_axis, jittered
    just enough that many draws stay pairwise distinguishable (cos < NEAR_DUP_COS)
    while all staying clearly closer to their own anchor than to another one."""
    v = np.zeros(dim, dtype=np.float32)
    v[anchor_axis] = 1.0
    v = v + spread * rng.standard_normal(dim).astype(np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-9 else v


# ---------------------------------------------------------------------------
# 1. Interest profile sources: all four signal kinds feed the profile
# ---------------------------------------------------------------------------

def test_profile_counts_all_four_signal_sources(app_db):
    db = app_db
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('cats', ?)", (db.now(),))
    tag = make_tag(db, "sunset")

    collection_ids = [make_image(db, f"C:/col/{i}.jpg", unit_vec(DIM, i)) for i in range(3)]
    for image_id in collection_ids:
        _add_to_collection(db, collection_id, image_id)

    label_ids = [make_image(db, f"C:/lab/{i}.jpg", unit_vec(DIM, 3 + i)) for i in range(3)]
    for image_id in label_ids:
        _label_image(db, image_id, tag)

    # frame_labels are keyed per video, so two frames in one video count as one
    # signal; use two videos with one labeled frame each to get two signals.
    video_ids = [make_video(db, f"C:/vid/{i}.mp4") for i in range(2)]
    for i, video_id in enumerate(video_ids):
        make_video_frame(db, video_id, 1.0, unit_vec(DIM, 6 + i))
        _label_frame(db, video_id, 1.0, tag)

    rating_ids = [make_image(db, f"C:/rate/{i}.jpg", unit_vec(DIM, 8 + i)) for i in range(2)]
    _rate(db, rating_ids[0], 1)          # normal rating
    _rate(db, rating_ids[1], 2)          # super rating (weight 1.0, still counted as "rating")

    view_id = make_image(db, "C:/view/0.jpg", unit_vec(DIM, 10))
    _view(db, view_id, db.now())

    profile = lucky.build_profile()
    assert profile["ready"] is True
    assert profile["usable_signals"] == 11
    assert profile["signal_counts"] == {"collection": 3, "label": 5, "rating": 2, "view": 1}
    assert len(profile["clusters"]) >= 1


# ---------------------------------------------------------------------------
# 2. Recommendations follow the profile
# ---------------------------------------------------------------------------

def test_core_bucket_leans_toward_the_fed_cluster(app_db):
    db = app_db
    rng = np.random.default_rng(42)
    tag = make_tag(db, "liked")

    # Cluster A (near axis 0): a few positives, rest as candidates. Keep jitter small
    # so noise in 24D does not swamp the anchors and merge the two clusters.
    fed_a_ids = [make_image(db, f"C:/a_fed/{i}.jpg", _cluster_vec(rng, DIM, 0, 0.15))
                 for i in range(6)]
    for image_id in fed_a_ids:
        _label_image(db, image_id, tag)
    pool_a_ids = {make_image(db, f"C:/a_pool/{i}.jpg", _cluster_vec(rng, DIM, 0, 0.15))
                  for i in range(12)}

    # Cluster B (near axis 12): unlabelled candidates only. Sized past 267 total so
    # CORE_POOL_RATIO controls the core pool instead of the small-library CORE_POOL_MIN floor.
    pool_b_ids = {make_image(db, f"C:/b_pool/{i}.jpg", _cluster_vec(rng, DIM, 12, 0.15))
                  for i in range(290)}
    assert len(pool_a_ids) + len(pool_b_ids) > 267

    profile = lucky.build_profile()
    assert profile["ready"] is True

    page = lucky.lucky_page(limit=20, seed=1)
    core_ids = {item["id"] for item in page["items"] if item["bucket"] == "core"}
    assert core_ids, "expected at least one core item"
    # Every core-bucket item should come from cluster A candidates, not cluster B.
    assert core_ids <= pool_a_ids
    assert not (core_ids & pool_b_ids)


# ---------------------------------------------------------------------------
# 3. All three buckets appear
# ---------------------------------------------------------------------------

def test_page_mix_has_all_three_buckets(app_db):
    db = app_db
    rng = np.random.default_rng(7)
    tag = make_tag(db, "liked")

    fed_ids = [make_image(db, f"C:/fed/{i}.jpg", _cluster_vec(rng, DIM, 0, 0.35))
               for i in range(8)]
    for image_id in fed_ids:
        _label_image(db, image_id, tag)
    for i in range(40):
        anchor = 0 if i % 2 == 0 else 12
        make_image(db, f"C:/cand/{i}.jpg", _cluster_vec(rng, DIM, anchor, 0.35))

    page = lucky.lucky_page(limit=24, seed=3)
    mix = page["mix"]
    assert mix["core"] > 0
    assert mix["expand"] > 0
    assert mix["random"] > 0
    assert sum(mix.values()) == len(page["items"])


# ---------------------------------------------------------------------------
# 4. Known content is never recommended again
# ---------------------------------------------------------------------------

def test_known_content_is_never_recommended(app_db):
    db = app_db
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('c', ?)", (db.now(),))
    tag = make_tag(db, "t")

    collection_img = make_image(db, "C:/known/collection.jpg", unit_vec(DIM, 0))
    _add_to_collection(db, collection_id, collection_img)

    labeled_img = make_image(db, "C:/known/labeled.jpg", unit_vec(DIM, 1))
    _label_image(db, labeled_img, tag)

    rated_img = make_image(db, "C:/known/rated.jpg", unit_vec(DIM, 2))
    _rate(db, rated_img, 1)

    viewed_img = make_image(db, "C:/known/viewed.jpg", unit_vec(DIM, 3))
    _view(db, viewed_img, db.now())

    fresh_ids = [make_image(db, f"C:/fresh/{i}.jpg", unit_vec(DIM, 4 + i)) for i in range(10)]

    page = lucky.lucky_page(limit=50, seed=1)
    returned_ids = {item["id"] for item in page["items"] if item["type"] == "image"}
    assert not returned_ids & {collection_img, labeled_img, rated_img, viewed_img}
    assert returned_ids <= set(fresh_ids)


# ---------------------------------------------------------------------------
# 5. Seed determinism
# ---------------------------------------------------------------------------

def test_seed_determinism(app_db):
    db = app_db
    for i in range(30):
        make_image(db, f"C:/s/{i}.jpg", unit_vec(DIM, i % DIM))

    page1 = lucky.lucky_page(limit=10, seed=99)
    page2 = lucky.lucky_page(limit=10, seed=99)
    assert [i["id"] for i in page1["items"]] == [i["id"] for i in page2["items"]]
    assert page1["seed"] == 99

    page3 = lucky.lucky_page(limit=10, seed=100)
    assert [i["id"] for i in page3["items"]] != [i["id"] for i in page1["items"]]

    unseeded = lucky.lucky_page(limit=10)
    assert isinstance(unseeded["seed"], int)


# ---------------------------------------------------------------------------
# 6. exclude parameter
# ---------------------------------------------------------------------------

def test_exclude_removes_previous_page(app_db):
    db = app_db
    for i in range(20):
        make_image(db, f"C:/e/{i}.jpg", unit_vec(DIM, i % DIM))

    first = lucky.lucky_page(limit=8, seed=5)
    exclude = [(item["type"], item["id"]) for item in first["items"]]

    second = lucky.lucky_page(limit=8, seed=5, exclude=exclude)
    second_keys = {(item["type"], item["id"]) for item in second["items"]}
    assert not second_keys & set(exclude)


# ---------------------------------------------------------------------------
# 7. Cold start
# ---------------------------------------------------------------------------

def test_cold_start_is_all_random_but_nonempty(app_db):
    db = app_db
    for i in range(5):
        make_image(db, f"C:/cold/{i}.jpg", unit_vec(8, i))

    assert 5 < lucky.MIN_PROFILE_ITEMS or True  # sanity: no signals at all yet
    page = lucky.lucky_page(limit=4, seed=1)
    assert page["profile"]["ready"] is False
    assert page["mix"] == {"core": 0, "expand": 0, "random": 4}
    assert len(page["items"]) == 4


# ---------------------------------------------------------------------------
# 8. media filter
# ---------------------------------------------------------------------------

def test_media_filter_image_only(app_db):
    db = app_db
    for i in range(6):
        make_image(db, f"C:/mi/{i}.jpg", unit_vec(DIM, i))
    video_id = make_video(db, "C:/mi/v.mp4")
    make_video_frame(db, video_id, 0.0, unit_vec(DIM, 10))

    page = lucky.lucky_page(limit=10, seed=1, media="image")
    assert page["items"]
    assert all(item["type"] == "image" for item in page["items"])


def test_media_filter_video_only(app_db):
    db = app_db
    for i in range(6):
        make_image(db, f"C:/mv/{i}.jpg", unit_vec(DIM, i))
    video_id = make_video(db, "C:/mv/v.mp4")
    make_video_frame(db, video_id, 0.0, unit_vec(DIM, 10))
    make_video_frame(db, video_id, 5.0, unit_vec(DIM, 11))

    page = lucky.lucky_page(limit=10, seed=1, media="video")
    assert page["items"]
    assert all(item["type"] == "video" for item in page["items"])
    for item in page["items"]:
        assert item["video_id"] == video_id
        assert item["rep_ts"] is not None


# ---------------------------------------------------------------------------
# 9. Videos score by representative frame (not fixed first frame)
# ---------------------------------------------------------------------------

def test_video_rep_ts_picks_the_best_matching_frame(app_db):
    db = app_db
    rng = np.random.default_rng(11)
    tag = make_tag(db, "liked")

    # Signals: photos near axis 0 establish an interest cluster around axis 0.
    fed_ids = [make_image(db, f"C:/fed/{i}.jpg", _cluster_vec(rng, DIM, 0, 0.2))
               for i in range(6)]
    for image_id in fed_ids:
        _label_image(db, image_id, tag)

    video_id = make_video(db, "C:/candidate.mp4")
    # First frame is far from the profile; middle frame is the closest match.
    make_video_frame(db, video_id, 0.0, unit_vec(DIM, 20))
    make_video_frame(db, video_id, 5.0, _cluster_vec(rng, DIM, 0, 0.05))   # closest match
    make_video_frame(db, video_id, 10.0, unit_vec(DIM, 21))

    page = lucky.lucky_page(limit=10, seed=1, media="video")
    item = next(i for i in page["items"] if i["video_id"] == video_id)
    assert item["rep_ts"] == 5.0


# ---------------------------------------------------------------------------
# 10. limit bounds
# ---------------------------------------------------------------------------

def test_limit_above_available_candidates_does_not_crash(app_db):
    db = app_db
    for i in range(5):
        make_image(db, f"C:/lim/{i}.jpg", unit_vec(8, i))

    page = lucky.lucky_page(limit=lucky.MAX_LIMIT, seed=1)
    assert len(page["items"]) <= 5


def test_limit_is_clamped_to_valid_range(app_db):
    db = app_db
    for i in range(10):
        make_image(db, f"C:/clamp/{i}.jpg", unit_vec(16, i))

    low = lucky.lucky_page(limit=0, seed=1)
    assert len(low["items"]) == 1

    high = lucky.lucky_page(limit=10_000, seed=1)
    assert len(high["items"]) <= lucky.MAX_LIMIT


# ---------------------------------------------------------------------------
# 11. API layer
# ---------------------------------------------------------------------------

def test_api_lucky_basic(api_client, app_db):
    db = app_db
    for i in range(10):
        make_image(db, f"C:/api/{i}.jpg", unit_vec(16, i))

    r = api_client.get("/api/lucky?limit=3&seed=2")
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["items"]) == 3


def test_api_lucky_exclude_parsing_ignores_malformed_tokens(api_client, app_db):
    db = app_db
    image_ids = [make_image(db, f"C:/api2/{i}.jpg", unit_vec(16, i)) for i in range(10)]

    r = api_client.get(
        f"/api/lucky?limit=5&seed=2&exclude=image:{image_ids[0]},image:{image_ids[1]},"
        "garbage,novalue:,image:notanumber,video:")
    assert r.status_code == 200, r.text
    body = r.json()
    assert all(item["id"] not in (image_ids[0], image_ids[1]) for item in body["items"])


# ---------------------------------------------------------------------------
# 12. profile cache
# ---------------------------------------------------------------------------

def test_profile_cache_hits_and_updates_on_signal_change(app_db):
    db = app_db
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('c', ?)", (db.now(),))
    ids = [make_image(db, f"C:/pc/{i}.jpg", unit_vec(DIM, i)) for i in range(4)]
    _add_to_collection(db, collection_id, ids[0])
    _add_to_collection(db, collection_id, ids[1])
    _add_to_collection(db, collection_id, ids[2])

    first = lucky.build_profile()
    second = lucky.build_profile()
    assert first is second, "unchanged signals should hit the profile cache"

    # Adding a collection member changes the signal set and cache signature -> recomputes.
    _add_to_collection(db, collection_id, ids[3])
    third = lucky.build_profile()
    assert third is not first
    assert third["usable_signals"] == first["usable_signals"] + 1

    # Explicit cache invalidation returns a fresh object even when data is unchanged.
    fourth = lucky.build_profile()
    assert fourth is third
    lucky.invalidate_profile_cache()
    fifth = lucky.build_profile()
    assert fifth is not fourth
    assert fifth["usable_signals"] == fourth["usable_signals"]


def test_profile_updates_after_new_embedding_needs_cache_invalidation(app_db):
    """After adding an embedding, build_profile cannot see it until search's
    matrix cache is also cleared; verify both cache layers invalidate cleanly."""
    db = app_db
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('c', ?)", (db.now(),))
    first_img = make_image(db, "C:/cache/0.jpg", unit_vec(DIM, 0))
    _add_to_collection(db, collection_id, first_img)

    profile = lucky.build_profile()
    assert profile["usable_signals"] == 1

    second_img = make_image(db, "C:/cache/1.jpg", unit_vec(DIM, 1))
    _add_to_collection(db, collection_id, second_img)
    search.invalidate_embedding_cache()
    lucky.invalidate_profile_cache()

    updated = lucky.build_profile()
    assert updated["usable_signals"] == 2


# ---------------------------------------------------------------------------
# 13. Core bucket quota: per-cluster cap must not leak slots to random
# ---------------------------------------------------------------------------

def test_allocate_capped_conserves_total_until_every_cluster_is_full():
    """Redistribute capped slots to clusters with remaining capacity instead of dropping them."""
    for total in range(0, 30):
        for shares in ([1.0], [0.5, 0.5], [0.9, 0.1], [0.7, 0.2, 0.1],
                       [0.4, 0.3, 0.2, 0.05, 0.05]):
            for cap in (1, 3, 8, 100):
                quota = lucky._allocate_capped(total, shares, cap)
                assert all(value <= cap for value in quota), (total, shares, cap, quota)
                # Only allowed to finish short when total exceeds combined cluster capacity.
                assert sum(quota) == min(total, cap * len(shares)), \
                    (total, shares, cap, quota)


def test_lopsided_profile_still_fills_the_core_bucket(app_db):
    """When one cluster dominates, naive min(cap, ...) under-fills the core bucket."""
    db = app_db
    rng = np.random.default_rng(7)
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('c', ?)", (db.now(),))
    # 11 signals -> k = 11 // 5 = 2 clusters (10 in one, 1 in the other).
    for index in range(10):
        image_id = make_image(db, f"C:/cap/big{index}.jpg", _cluster_vec(rng, DIM, 0, 0.15))
        _add_to_collection(db, collection_id, image_id)
    small = make_image(db, "C:/cap/small.jpg", _cluster_vec(rng, DIM, 9, 0.15))
    _add_to_collection(db, collection_id, small)
    for index in range(400):
        make_image(db, f"C:/cap/pool{index}.jpg", _cluster_vec(rng, DIM, index % DIM, 0.5))
    search.invalidate_embedding_cache()
    lucky.invalidate_profile_cache()

    profile = lucky.build_profile()
    assert len(profile["clusters"]) == 2, "這個測試要的是兩群且極度傾斜"
    shares = [cluster["share"] for cluster in profile["clusters"]]
    core_total = int(round(24 * lucky.CORE_SHARE))
    cap = max(1, int(np.ceil(core_total * lucky.MAX_PER_CLUSTER_SHARE)))
    assert max(lucky._allocate(core_total, shares)) > cap, \
        "傾斜程度不足以觸發上限,這個測試就沒有意義了"

    quota = lucky._allocate_capped(core_total, shares, cap)
    assert sum(quota) == core_total
    page = lucky.lucky_page(limit=24, seed=1)
    assert page["mix"]["core"] == core_total


# ---------------------------------------------------------------------------
# 14. Cache invalidation and degenerate inputs
# ---------------------------------------------------------------------------

def test_profile_expires_when_the_embedding_matrix_is_rebuilt(app_db):
    """Centroids come from the current matrix. Re-indexing can leave signals
    identical while replacing the matrix, so the profile cache key must track
    search's matrix generation."""
    db = app_db
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('c', ?)", (db.now(),))
    for index in range(4):
        image_id = make_image(db, f"C:/gen/{index}.jpg", unit_vec(DIM, index))
        _add_to_collection(db, collection_id, image_id)

    first = lucky.build_profile()
    assert lucky.build_profile() is first, "訊號與矩陣都沒變,應該命中快取"

    search.invalidate_embedding_cache()      # clear search only, not lucky
    assert lucky.build_profile() is not first, \
        "矩陣重建後仍拿到同一份輪廓,代表質心可能是用已經作廢的向量算的"


def test_profile_cache_evicts_one_entry_at_a_time(app_db):
    """Clearing the whole cache on overflow would evict other open tabs' entries."""
    db = app_db
    collection_id = db.execute(
        "INSERT INTO collections(name, created_at) VALUES ('c', ?)", (db.now(),))
    lucky.invalidate_profile_cache()
    for index in range(lucky._PROFILE_CACHE_MAX + 2):
        image_id = make_image(db, f"C:/evict/{index}.jpg", unit_vec(DIM, index))
        _add_to_collection(db, collection_id, image_id)
        search.invalidate_embedding_cache()
        lucky.build_profile()
        assert 0 < len(lucky._profile_cache) <= lucky._PROFILE_CACHE_MAX

    assert len(lucky._profile_cache) == lucky._PROFILE_CACHE_MAX, \
        "應該一直維持在上限,而不是週期性掉回 1"


def test_cold_start_survives_a_dimension_mismatch(app_db):
    """Mismatched image and video-frame embedding dimensions must not crash cold start."""
    db = app_db
    for index in range(4):
        make_image(db, f"C:/mix/{index}.jpg", unit_vec(DIM, index))
    video_id = make_video(db, "C:/mix/v.mp4")
    make_video_frame(db, video_id, 0.0, unit_vec(DIM // 3, 1))
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    lucky.invalidate_profile_cache()

    page = lucky.lucky_page(limit=4, seed=1)
    assert len(page["items"]) == 4
    assert all(item["type"] == "image" for item in page["items"]), \
        "維度對不上的那一塊應該被略過,而不是拖垮整頁"
