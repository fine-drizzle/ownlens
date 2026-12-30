"""Tests for view events (app/media_views.py) and /api/views."""
import sqlite3
import threading

import pytest

from conftest import make_image, make_video, make_video_frame, unit_vec

from app import lucky, media_views

DIM = 24


def _write_view(db, media, media_id, when, dwell_ms=None, ts=None, source=None):
    """Insert directly into media_views bypassing record()'s db.now() so tests
    can control created_at, ts, and dwell_ms for aggregation checks."""
    db.execute(
        "INSERT INTO media_views(media, media_id, ts, dwell_ms, source, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (media, media_id, ts, dwell_ms, source, when))


# ---------------------------------------------------------------------------
# 1. record(): one row per open, no merging
# ---------------------------------------------------------------------------

def test_record_writes_one_row_per_open_no_merge(app_db):
    db = app_db
    image_id = make_image(db, "C:/rec/0.jpg", unit_vec(DIM, 0))

    media_views.record("image", image_id, dwell_ms=1000, source="search")
    media_views.record("image", image_id, dwell_ms=2000, source="search")
    media_views.record("image", image_id, dwell_ms=3000, source="search")

    rows = db.query(
        "SELECT * FROM media_views WHERE media='image' AND media_id=?", (image_id,))
    assert len(rows) == 3, "每次開啟都該是獨立一列,不是 UPSERT 合併"

    entry = next(e for e in media_views.recent_engagement() if e["media_id"] == image_id)
    assert entry["opens"] == 3
    assert entry["dwell_ms"] == 6000


def test_record_image_refreshes_last_viewed_at(app_db):
    db = app_db
    image_id = make_image(db, "C:/rec/1.jpg", unit_vec(DIM, 1))
    before = db.query("SELECT last_viewed_at FROM images WHERE id=?", (image_id,))[0]
    assert before["last_viewed_at"] is None

    media_views.record("image", image_id)

    after = db.query("SELECT last_viewed_at FROM images WHERE id=?", (image_id,))[0]
    assert after["last_viewed_at"] is not None


# ---------------------------------------------------------------------------
# 2. record(): invalid requests raise ValueError
# ---------------------------------------------------------------------------

def test_record_rejects_unknown_media_kind(app_db):
    db = app_db
    image_id = make_image(db, "C:/rec/2.jpg", unit_vec(DIM, 2))
    with pytest.raises(ValueError):
        media_views.record("audio", image_id)


def test_record_rejects_nonexistent_media_id(app_db):
    with pytest.raises(ValueError):
        media_views.record("image", 999999)


def test_record_rejects_missing_flagged_media(app_db):
    db = app_db
    image_id = make_image(db, "C:/rec/3.jpg", unit_vec(DIM, 3))
    db.execute("UPDATE images SET missing=1 WHERE id=?", (image_id,))
    with pytest.raises(ValueError):
        media_views.record("image", image_id)


# ---------------------------------------------------------------------------
# 3. recent_engagement(): ordering, limit, skip missing media
# ---------------------------------------------------------------------------

def test_recent_engagement_orders_newest_open_first(app_db):
    db = app_db
    ids = [make_image(db, f"C:/order/{i}.jpg", unit_vec(DIM, i)) for i in range(3)]
    _write_view(db, "image", ids[0], "2026-01-01T00:00:00+00:00")
    _write_view(db, "image", ids[1], "2026-01-02T00:00:00+00:00")
    _write_view(db, "image", ids[2], "2026-01-03T00:00:00+00:00")

    entries = media_views.recent_engagement()
    assert [e["media_id"] for e in entries] == [ids[2], ids[1], ids[0]]


def test_recent_engagement_honours_limit(app_db):
    db = app_db
    ids = [make_image(db, f"C:/lim/{i}.jpg", unit_vec(DIM, i)) for i in range(5)]
    for i, image_id in enumerate(ids):
        _write_view(db, "image", image_id, f"2026-01-0{i + 1}T00:00:00+00:00")

    entries = media_views.recent_engagement(limit=2)
    assert [e["media_id"] for e in entries] == [ids[4], ids[3]]


def test_recent_engagement_skips_missing_media(app_db):
    db = app_db
    kept = make_image(db, "C:/skip/kept.jpg", unit_vec(DIM, 0))
    gone = make_image(db, "C:/skip/gone.jpg", unit_vec(DIM, 1))
    _write_view(db, "image", kept, "2026-01-01T00:00:00+00:00")
    _write_view(db, "image", gone, "2026-01-02T00:00:00+00:00")
    db.execute("UPDATE images SET missing=1 WHERE id=?", (gone,))

    entries = media_views.recent_engagement()
    assert {e["media_id"] for e in entries} == {kept}


def test_recent_engagement_rep_ts_is_the_longest_dwell_open_not_the_latest(app_db):
    db = app_db
    video_id = make_video(db, "C:/rep/v.mp4")
    # Latest open was a brief seek near the end; earlier open had the longest dwell.
    _write_view(db, "video", video_id, "2026-01-01T00:00:00+00:00", dwell_ms=30000, ts=5.0)
    _write_view(db, "video", video_id, "2026-01-02T00:00:00+00:00", dwell_ms=500, ts=59.0)

    entry = media_views.recent_engagement()[0]
    assert entry["media_id"] == video_id
    assert entry["opens"] == 2
    assert entry["dwell_ms"] == 30500
    assert entry["rep_ts"] == 5.0


# ---------------------------------------------------------------------------
# 4. POST /api/views
# ---------------------------------------------------------------------------

def test_post_views_persists_a_row(api_client, app_db):
    db = app_db
    image_id = make_image(db, "C:/api/0.jpg", unit_vec(DIM, 0))

    r = api_client.post("/api/views", json={
        "media": "image", "media_id": image_id, "dwell_ms": 4200, "source": "search"})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True}

    rows = db.query(
        "SELECT media, media_id, dwell_ms, source FROM media_views WHERE media_id=?",
        (image_id,))
    assert len(rows) == 1
    assert dict(rows[0]) == {
        "media": "image", "media_id": image_id, "dwell_ms": 4200, "source": "search"}


def test_post_views_bad_media_kind_returns_400(api_client, app_db):
    db = app_db
    image_id = make_image(db, "C:/api/1.jpg", unit_vec(DIM, 1))

    r = api_client.post("/api/views", json={"media": "audio", "media_id": image_id})
    assert r.status_code == 400


def test_post_views_unknown_id_returns_400(api_client, app_db):
    r = api_client.post("/api/views", json={"media": "image", "media_id": 999999})
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# 5. Videos count as view signals and carry rep_ts into the profile
# ---------------------------------------------------------------------------

def test_viewed_video_counts_in_lucky_signals_with_its_rep_ts(app_db):
    db = app_db
    video_id = make_video(db, "C:/mv/v.mp4")
    make_video_frame(db, video_id, 0.0, unit_vec(DIM, 0))
    make_video_frame(db, video_id, 5.0, unit_vec(DIM, 1))
    media_views.record("video", video_id, ts=5.0, dwell_ms=9000, source="videos")

    profile = lucky.build_profile()
    assert profile["signal_counts"]["view"] == 1

    signals, _views = lucky._collect_signals()
    view_signal = next(s for s in signals if s["kind"] == "view")
    assert view_signal["media"] == "video"
    assert view_signal["id"] == video_id
    assert view_signal["ts"] == 5.0


# ---------------------------------------------------------------------------
# 6. View weight scales with engagement but stays weaker than collections
# ---------------------------------------------------------------------------

def test_view_weight_scales_with_opens_and_dwell_within_bounds():
    single_short_look = lucky._view_weight({"opens": 1, "dwell_ms": 500})
    heavy_repeat_view = lucky._view_weight({"opens": 10, "dwell_ms": 60_000})

    assert lucky.VIEW_MIN_WEIGHT <= single_short_look <= lucky.VIEW_MAX_WEIGHT
    assert lucky.VIEW_MIN_WEIGHT <= heavy_repeat_view <= lucky.VIEW_MAX_WEIGHT
    assert heavy_repeat_view > single_short_look

    # Even heavy repeat views must stay below manually curated collections.
    assert heavy_repeat_view < lucky.SOURCE_WEIGHTS["collection"]


# ---------------------------------------------------------------------------
# 7. Viewed items are excluded from Feeling Lucky recommendations
# ---------------------------------------------------------------------------

def test_viewed_item_never_appears_in_lucky_page(app_db):
    db = app_db
    viewed_img = make_image(db, "C:/viewed/0.jpg", unit_vec(DIM, 0))
    media_views.record("image", viewed_img, source="test")
    fresh_ids = [make_image(db, f"C:/fresh/{i}.jpg", unit_vec(DIM, 1 + i)) for i in range(10)]

    page = lucky.lucky_page(limit=50, seed=1)
    returned_ids = {item["id"] for item in page["items"] if item["type"] == "image"}
    assert viewed_img not in returned_ids
    assert returned_ids <= set(fresh_ids)


# ---------------------------------------------------------------------------
# 8. schema migration 11: backfill images.last_viewed_at into media_views
# ---------------------------------------------------------------------------

def test_migration_11_backfills_last_viewed_at_into_media_views(app_db, monkeypatch):
    db = app_db
    image_id = make_image(db, "C:/legacy/viewed.jpg", unit_vec(DIM, 0))
    when = "2025-06-01T12:00:00+00:00"
    db.execute("UPDATE images SET last_viewed_at=? WHERE id=?", (when, image_id))

    # Simulate pre-upgrade state by clearing media_views and migration >= 11,
    # then re-running init_db() to backfill from images.last_viewed_at.
    conn = getattr(db._local, "conn", None)
    if conn is not None:
        conn.close()
    monkeypatch.setattr(db, "_local", threading.local())
    legacy = sqlite3.connect(db.DB_PATH)
    legacy.execute("DELETE FROM media_views")
    legacy.execute("DELETE FROM schema_migrations WHERE version >= 11")
    legacy.commit()
    legacy.close()

    db.init_db()

    rows = db.query(
        "SELECT media, media_id, ts, dwell_ms, source, created_at FROM media_views "
        "WHERE media_id=?", (image_id,))
    assert len(rows) == 1
    row = dict(rows[0])
    assert row["media"] == "image"
    assert row["source"] == "migrated"
    assert row["ts"] is None
    assert row["dwell_ms"] is None
    assert row["created_at"] == when
    assert db.query("SELECT MAX(version) v FROM schema_migrations")[0]["v"] \
        == db.CURRENT_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# 9. Bounded scan window for recent aggregation
# ---------------------------------------------------------------------------

def test_opens_and_dwell_still_cover_the_whole_history(app_db):
    """The scan window only picks which media to include; open count and dwell
    must still aggregate across full history."""
    db = app_db
    image_id = make_image(db, "C:/hist/0.jpg", unit_vec(DIM, 0))
    noise_id = make_image(db, "C:/hist/1.jpg", unit_vec(DIM, 1))
    for index in range(5):
        _write_view(db, "image", image_id, f"2026-01-{index + 1:02d}T00:00:00+00:00",
                    dwell_ms=1000)
    # Fill the scan window with newer noise so the 5 old rows fall outside it.
    window = media_views.RECENT_SCAN_PER_MEDIA * 2
    for index in range(window + 10):
        _write_view(db, "image", noise_id, f"2026-02-01T00:00:{index % 60:02d}+00:00",
                    dwell_ms=1000)
    _write_view(db, "image", image_id, "2026-03-01T00:00:00+00:00", dwell_ms=1000)

    entry = next(e for e in media_views.recent_engagement(limit=2)
                 if e["media_id"] == image_id)
    assert entry["opens"] == 6, "舊的開啟不該因為落在掃描窗外就被漏掉"
    assert entry["dwell_ms"] == 6000
    assert entry["last_at"] == "2026-03-01T00:00:00+00:00"


def test_recent_engagement_reads_a_bounded_number_of_rows(app_db):
    """Ensure recent_engagement uses a bounded scan instead of a full-table GROUP BY."""
    db = app_db
    image_id = make_image(db, "C:/scan/0.jpg", unit_vec(DIM, 0))
    for index in range(3000):
        _write_view(db, "image", image_id, f"2026-01-01T00:00:{index % 60:02d}+00:00",
                    dwell_ms=1000)

    plan = " ".join(str(dict(row)) for row in db.query(
        """EXPLAIN QUERY PLAN
           SELECT media, media_id, MAX(created_at) AS last_at FROM (
               SELECT media, media_id, created_at FROM media_views
                ORDER BY created_at DESC LIMIT ?)
            GROUP BY media, media_id ORDER BY last_at DESC, media_id DESC LIMIT ?""",
        (media_views.RECENT_LIMIT * media_views.RECENT_SCAN_PER_MEDIA,
         media_views.RECENT_LIMIT)))
    assert "idx_media_views_created" in plan, \
        f"最近清單必須走 created_at 索引,否則等於整表掃描:{plan}"

    entry = media_views.recent_engagement()[0]
    assert entry["media_id"] == image_id
    assert entry["opens"] == 3000, "入選後的聚合仍然涵蓋全部歷史"


# ---------------------------------------------------------------------------
# 10. Parameter bounds and single write path
# ---------------------------------------------------------------------------

def test_record_clamps_out_of_range_values(app_db):
    db = app_db
    image_id = make_image(db, "C:/clamp/0.jpg", unit_vec(DIM, 0))
    media_views.record("image", image_id, ts=-5.0, dwell_ms=-100, source="search")
    media_views.record("image", image_id, ts=float("nan"),
                       dwell_ms=media_views.MAX_DWELL_MS * 99, source="x" * 500)

    rows = db.query("SELECT ts, dwell_ms, source FROM media_views ORDER BY id")
    assert (rows[0]["ts"], rows[0]["dwell_ms"]) == (0.0, 0), "負數要收斂到零"
    assert rows[1]["ts"] == 0.0, "NaN 不該原封不動寫進去"
    assert rows[1]["dwell_ms"] == media_views.MAX_DWELL_MS
    assert len(rows[1]["source"]) == media_views.MAX_SOURCE_LEN


@pytest.mark.parametrize("media_id", [10 ** 30, 0, -1])
def test_post_views_out_of_range_id_returns_400_not_500(api_client, app_db, media_id):
    """SQLite INTEGER is 64-bit; larger IDs raise OverflowError instead of
    ValueError and must return 400 rather than 500."""
    make_image(app_db, "C:/range/0.jpg", unit_vec(DIM, 0))
    r = api_client.post("/api/views", json={"media": "image", "media_id": media_id})
    assert r.status_code == 400, r.text


def test_post_views_absurd_dwell_is_clamped_not_rejected(api_client, app_db):
    """Dwell is best-effort telemetry; clamp absurd values instead of rejecting."""
    image_id = make_image(app_db, "C:/range/1.jpg", unit_vec(DIM, 0))
    r = api_client.post("/api/views", json={"media": "image", "media_id": image_id,
                                            "dwell_ms": 10 ** 30})
    assert r.status_code == 200, r.text
    assert app_db.query("SELECT dwell_ms FROM media_views")[0]["dwell_ms"] \
        == media_views.MAX_DWELL_MS


def test_record_writes_both_rows_or_neither(app_db):
    """INSERT into media_views and last_viewed_at update must be atomic."""
    db = app_db
    image_id = make_image(db, "C:/atomic/0.jpg", unit_vec(DIM, 0))
    with pytest.raises(RuntimeError):
        with db.transaction():
            media_views.record("image", image_id, dwell_ms=1000, source="search")
            raise RuntimeError("模擬中途失敗")

    assert db.query("SELECT COUNT(*) c FROM media_views")[0]["c"] == 0
    assert db.query("SELECT last_viewed_at FROM images WHERE id=?",
                    (image_id,))[0]["last_viewed_at"] is None


def test_feedback_no_longer_accepts_view_as_a_second_write_path(api_client, app_db):
    """/api/views is the only view write path; legacy feedback kind=view only
    updated last_viewed_at without writing media_views."""
    from app import collections as collections_mod

    image_id = make_image(app_db, "C:/dual/0.jpg", unit_vec(DIM, 0))
    assert "view" not in collections_mod.FEEDBACK_KINDS
    r = api_client.post("/api/feedback", json={"image_id": image_id, "kind": "view"})
    assert r.status_code == 400
    assert app_db.query("SELECT last_viewed_at FROM images WHERE id=?",
                        (image_id,))[0]["last_viewed_at"] is None
