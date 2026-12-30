"""Three fast paths in search: reusing sort snapshots while scrolling, appending new
vectors per scan batch into the matrix, and fetching IDs only for smart albums.
Fast paths must not change results — every test compares against a full recompute."""

import numpy as np

import app.collections as collections
from app import indexer, search, smart_albums
from conftest import PRIMARY_MODEL, make_image, make_video, make_video_frame, unit_vec


def _ids(result):
    return [it["id"] for it in result["items"]]


def _count_ranks(monkeypatch):
    calls = {"n": 0}
    real = search._rank

    def counting(**kwargs):
        calls["n"] += 1
        return real(**kwargs)

    monkeypatch.setattr(search, "_rank", counting)
    return calls


# ---------- Sort snapshot for pagination ----------

def test_later_pages_reuse_the_first_pages_ranking(app_db, monkeypatch):
    ids = [make_image(app_db, f"p/{i}.jpg", unit_vec(8, i % 8), mtime=float(i))
           for i in range(7)]
    calls = _count_ranks(monkeypatch)
    first = search.search(limit=3, offset=0)
    second = search.search(limit=3, offset=3)
    third = search.search(limit=3, offset=6)
    assert calls["n"] == 1
    assert _ids(first) + _ids(second) + _ids(third) == _ids(search.search(limit=10))
    assert set(_ids(first) + _ids(second) + _ids(third)) == set(ids)


def test_a_new_search_always_reranks(app_db, monkeypatch):
    make_image(app_db, "p/a.jpg", unit_vec(8, 0), mtime=1.0)
    calls = _count_ranks(monkeypatch)
    search.search(limit=1, offset=0)
    search.search(limit=1, offset=0)
    assert calls["n"] == 2


def test_different_conditions_do_not_share_a_snapshot(app_db, monkeypatch):
    for i in range(3):
        make_image(app_db, f"p/{i}.jpg", unit_vec(8, i), mtime=float(i))
    search.search(limit=1, offset=0, sort="taken")
    calls = _count_ranks(monkeypatch)
    search.search(limit=1, offset=1, name_like="p/1")
    assert calls["n"] == 1


def test_scrolling_sees_one_consistent_ranking_while_the_library_changes(app_db):
    for i in range(4):
        make_image(app_db, f"p/{i}.jpg", unit_vec(8, i), mtime=float(i))
    first = search.search(limit=2, offset=0)
    make_image(app_db, "p/newest.jpg", unit_vec(8, 5), mtime=99.0)
    search.refresh_embedding_rows([5])      # scan batch committed: keep snapshot
    second = search.search(limit=2, offset=2)
    assert first["total"] == second["total"] == 4
    assert not set(_ids(first)) & set(_ids(second))


def test_full_invalidation_drops_snapshots(app_db, monkeypatch):
    for i in range(3):
        make_image(app_db, f"p/{i}.jpg", unit_vec(8, i), mtime=float(i))
    search.search(limit=1, offset=0)
    search.invalidate_embedding_cache()
    calls = _count_ranks(monkeypatch)
    search.search(limit=1, offset=1)
    assert calls["n"] == 1


def test_video_cards_from_a_snapshot_are_copies(app_db):
    app_db.set_setting("videos_enabled", "1")
    v = make_video(app_db, "C:/media/v.mp4")
    make_video_frame(app_db, v, 1.0, unit_vec(8, 0))
    make_image(app_db, "p/a.jpg", unit_vec(8, 1))
    search.invalidate_video_cache()
    state = search._rank()
    first = next(it for it in search._page(state, 0, 5)["items"] if it["type"] == "video")
    first["rep_ts"] = -1.0
    again = next(it for it in search._page(state, 0, 5)["items"] if it["type"] == "video")
    assert again["rep_ts"] != -1.0


def test_browse_uses_index_metadata_without_loading_vectors(app_db, monkeypatch):
    app_db.set_setting("videos_enabled", "1")
    photo = make_image(app_db, "p/active.jpg", unit_vec(8, 0), mtime=20)
    make_image(app_db, "p/other-model.jpg", unit_vec(8, 0), model="other")
    missing = make_image(app_db, "p/missing.jpg", unit_vec(8, 0))
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (missing,))
    video = make_video(app_db, "C:/media/v.mp4")
    make_video_frame(app_db, video, 1.0, unit_vec(8, 0), model="other")
    make_video_frame(app_db, video, 3.0, unit_vec(8, 0))
    make_video_frame(app_db, video, 5.0, unit_vec(8, 0))
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video, 3.0, app_db.now()))
    other = make_video(app_db, "C:/media/other.mp4")
    make_video_frame(app_db, other, 1.0, unit_vec(8, 0), model="other")

    def unexpected_matrix(*args):
        raise AssertionError("browsing should not load vector data")

    monkeypatch.setattr(search, "embedding_matrix", unexpected_matrix)
    monkeypatch.setattr(search, "video_frame_matrix", unexpected_matrix)

    first = search.search(limit=1)
    second = search.search(limit=1, offset=1)
    assert first["total"] == second["total"] == 2
    assert first["items"][0]["id"] == photo
    assert second["items"][0]["video_id"] == video
    assert second["items"][0]["preview_ts"] == 5.0
    assert len(first["warnings"]) == 1  # video indexed only for another model

    monkeypatch.setattr(search, "_moment_times", lambda: {video: [5.0]})
    saved = search.search(moments_only=True)
    assert saved["total"] == 1 and saved["items"][0]["video_id"] == video


# ---------- Append new vectors per scan batch ----------

def _matrix_snapshot(key=PRIMARY_MODEL):
    ids, matrix = search.embedding_matrix(key)
    return list(ids), matrix.copy()


def test_refresh_rows_matches_a_full_rebuild(app_db):
    a = make_image(app_db, "p/a.jpg", unit_vec(8, 0))
    b = make_image(app_db, "p/b.jpg", unit_vec(8, 1))
    c = make_image(app_db, "p/c.jpg", unit_vec(8, 2))
    search.embedding_matrix(PRIMARY_MODEL)          # warm the cache
    before = search.cache_generation()

    d = make_image(app_db, "p/d.jpg", unit_vec(8, 3))                 # new image
    app_db.execute("UPDATE embeddings SET vector=? WHERE image_id=?",  # re-embedded
                   (np.asarray(unit_vec(8, 4), dtype=np.float32).tobytes(), b))
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (c,))     # marked missing
    search.refresh_embedding_rows([b, c, d])
    got_ids, got = _matrix_snapshot()

    assert search.cache_generation() > before
    search.invalidate_embedding_cache()
    want_ids, want = _matrix_snapshot()
    assert got_ids == want_ids == [a, b, d]
    assert np.array_equal(got, want)


def test_refresh_rows_into_an_empty_cache_entry(app_db):
    search.embedding_matrix(PRIMARY_MODEL)          # empty-library cache: (0, 1) matrix
    a = make_image(app_db, "p/a.jpg", unit_vec(8, 0))
    search.refresh_embedding_rows([a])
    ids, matrix = search.embedding_matrix(PRIMARY_MODEL)
    assert ids == [a] and matrix.shape == (1, 8)


def test_refresh_rows_with_a_new_dimension_rebuilds(app_db):
    a = make_image(app_db, "p/a.jpg", unit_vec(8, 0))
    search.embedding_matrix(PRIMARY_MODEL)
    b = make_image(app_db, "p/b.jpg", unit_vec(16, 0))
    search.refresh_embedding_rows([b])
    assert PRIMARY_MODEL not in search._cache       # rebuild fully on next read


def test_scan_batches_refresh_rows_instead_of_dropping_the_matrix(monkeypatch):
    calls = []
    monkeypatch.setattr(indexer, "invalidate_embedding_cache", lambda: calls.append("all"))
    monkeypatch.setattr(indexer, "refresh_embedding_rows",
                        lambda rows: calls.append(sorted(rows)))
    cache = indexer._CacheInvalidations()
    cache.embedding_rows.update([3, 1])
    cache.flush_embedding()
    assert calls == [[1, 3]]
    # An earlier full invalidation (e.g. a missing flag flipped) wins over incremental refresh.
    cache.embedding = True
    cache.embedding_rows.add(5)
    cache.flush_embedding()
    assert calls == [[1, 3], "all"]
    cache.flush_embedding()
    assert calls == [[1, 3], "all"]


# ---------- Smart albums: fetch IDs only ----------

def test_smart_album_covers_are_the_newest_members(app_db):
    old = make_image(app_db, "trip/old.jpg", unit_vec(8, 0), mtime=1.0)
    new = make_image(app_db, "trip/new.jpg", unit_vec(8, 1), mtime=3.0)
    mid = make_image(app_db, "trip/mid.jpg", unit_vec(8, 2), mtime=2.0)
    make_image(app_db, "home/other.jpg", unit_vec(8, 3), mtime=9.0)
    rule = smart_albums.parse_rule({"name": "trip/"})
    refs, total = smart_albums.covers(rule, limit=2)
    assert total == 3 == smart_albums.count(rule)
    assert refs == [{"type": "image", "id": new}, {"type": "image", "id": mid}]
    want = [it["id"] for it in smart_albums.members(rule)["items"]]
    assert want[:2] == [new, mid] and old in want


def test_smart_album_member_ids_match_members(app_db):
    app_db.set_setting("videos_enabled", "1")
    a = make_image(app_db, "trip/a.jpg", unit_vec(8, 0))
    v = make_video(app_db, "C:/trip/v.mp4")
    make_video_frame(app_db, v, 1.0, unit_vec(8, 1))
    make_image(app_db, "home/b.jpg", unit_vec(8, 2))
    search.invalidate_video_cache()
    rule = smart_albums.parse_rule({"name": "trip"})
    assert smart_albums.member_ids(rule) == ({a}, {v})
    album = collections.create_collection("旅行", rule)
    images, videos, warnings = collections.search_scope([album])
    assert (images, videos, warnings) == ({a}, {v}, [])
