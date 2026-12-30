"""Schema 31: exploration trails can start from, and arrive at, a video frame.

neighborhood_steps used to require from_image_id NOT NULL. Version 31 rebuilds
it so the start is either a photo (from_image_id) or one frame of a video
(from_video_id + from_ts), exactly one of the two; to_kind may also be "frame"
with to_id = video id and to_ts = the second.
"""
import sqlite3

import pytest

from tests.conftest import make_image, make_video, unit_vec

DIM = 8

OLD_STEPS_DDL = """
CREATE TABLE neighborhood_steps (
    id INTEGER PRIMARY KEY,
    trail_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    from_image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    to_kind TEXT NOT NULL,
    to_id INTEGER NOT NULL,
    weights TEXT,
    modes TEXT,
    rank INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_steps_trail ON neighborhood_steps(trail_id, step_index);
CREATE INDEX idx_steps_from ON neighborhood_steps(from_image_id);
"""


def _columns(db, table):
    return {r["name"]: r for r in db.query(f"PRAGMA table_info({table})")}


def _indexes(db, table):
    return {r["name"] for r in db.query(f"PRAGMA index_list({table})")}


def _schema_version(db):
    return db.query("SELECT MAX(version) AS v FROM schema_migrations")[0]["v"]


# ---------------------------------------------------------------- migration

def _downgrade_to_v30(db):
    """Put the library back to its schema-30 shape: the old table, no
    idx_steps_from_video, and no version-31 migration record."""
    db.execute("DROP INDEX IF EXISTS idx_steps_from_video")
    conn = db.get_conn()
    conn.execute("DROP TABLE neighborhood_steps")
    conn.executescript(OLD_STEPS_DDL)
    conn.commit()
    db.execute("DELETE FROM schema_migrations WHERE version >= 31")


def test_current_schema_retains_frame_trail_migration(app_db):
    assert app_db.CURRENT_SCHEMA_VERSION >= 36
    assert {31, 32, 33, 34, 35, 36} <= {r["version"] for r in app_db.query("SELECT version FROM schema_migrations")}
    assert _schema_version(app_db) == app_db.CURRENT_SCHEMA_VERSION


def test_fresh_library_has_the_new_table_shape(app_db):
    cols = _columns(app_db, "neighborhood_steps")
    assert {"from_image_id", "from_video_id", "from_ts", "to_ts"} <= set(cols)
    assert cols["from_image_id"]["notnull"] == 0
    assert "idx_steps_from_video" in _indexes(app_db, "neighborhood_steps")


def test_v31_migrates_old_steps_and_keeps_every_row(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    b = make_image(app_db, "b.jpg", unit_vec(DIM, 1))
    _downgrade_to_v30(app_db)
    assert "from_video_id" not in _columns(app_db, "neighborhood_steps")
    assert _columns(app_db, "neighborhood_steps")["from_image_id"]["notnull"] == 1
    app_db.execute(
        "INSERT INTO neighborhood_steps(id, trail_id, step_index, from_image_id, to_kind, "
        "to_id, weights, modes, rank, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (11, "t1", 0, a, "image", b, '{"pose": 0.5}', '{"scene": "differ"}', 3,
         "2026-01-01T00:00:00"))
    app_db.execute(
        "INSERT INTO neighborhood_steps(id, trail_id, step_index, from_image_id, to_kind, "
        "to_id, weights, modes, rank, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (12, "t1", 1, b, "video", 77, None, None, None, "2026-01-01T00:01:00"))
    assert _schema_version(app_db) == 30

    app_db.init_db()

    assert _schema_version(app_db) == app_db.CURRENT_SCHEMA_VERSION
    cols = _columns(app_db, "neighborhood_steps")
    assert {"from_video_id", "from_ts", "to_ts"} <= set(cols)
    assert cols["from_image_id"]["notnull"] == 0
    rows = app_db.query("SELECT * FROM neighborhood_steps ORDER BY id")
    assert [r["id"] for r in rows] == [11, 12]
    first, second = rows
    assert (first["trail_id"], first["step_index"], first["from_image_id"]) == ("t1", 0, a)
    assert (first["to_kind"], first["to_id"], first["rank"]) == ("image", b, 3)
    assert first["weights"] == '{"pose": 0.5}' and first["modes"] == '{"scene": "differ"}'
    assert first["created_at"] == "2026-01-01T00:00:00"
    assert second["from_image_id"] == b and second["to_kind"] == "video"
    assert second["rank"] is None
    for r in rows:
        assert r["from_video_id"] is None and r["from_ts"] is None and r["to_ts"] is None

    indexes = _indexes(app_db, "neighborhood_steps")
    assert {"idx_steps_trail", "idx_steps_from", "idx_steps_from_video"} <= indexes


def test_v31_migrated_table_enforces_the_exactly_one_start_check(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    video = make_video(app_db, "v.mp4")
    _downgrade_to_v30(app_db)
    app_db.init_db()

    insert = ("INSERT INTO neighborhood_steps(trail_id, step_index, from_image_id, "
              "from_video_id, from_ts, to_kind, to_id, created_at) VALUES (?,?,?,?,?,?,?,?)")
    # both set / neither set are refused
    with pytest.raises(sqlite3.IntegrityError):
        app_db.execute(insert, ("t", 0, a, video, 1.0, "image", a, "x"))
    with pytest.raises(sqlite3.IntegrityError):
        app_db.execute(insert, ("t", 0, None, None, None, "image", a, "x"))
    # either one alone is fine
    app_db.execute(insert, ("t", 0, a, None, None, "image", a, "x"))
    app_db.execute(insert, ("t", 1, None, video, 2.5, "frame", video, "x"))


def test_v31_is_idempotent_on_an_already_migrated_library(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    app_db.execute(
        "INSERT INTO neighborhood_steps(trail_id, step_index, from_image_id, to_kind, to_id, "
        "created_at) VALUES ('t', 0, ?, 'image', ?, 'x')", (a, a))
    # Re-running the migration against a table that already has the columns
    # must neither rebuild it nor lose rows.
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 31")
    app_db.init_db()

    assert _schema_version(app_db) == app_db.CURRENT_SCHEMA_VERSION
    assert app_db.query("SELECT COUNT(*) c FROM neighborhood_steps")[0]["c"] == 1


def test_v31_deleting_the_start_media_still_cascades(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    video = make_video(app_db, "v.mp4")
    _downgrade_to_v30(app_db)
    app_db.init_db()
    app_db.execute(
        "INSERT INTO neighborhood_steps(trail_id, step_index, from_image_id, to_kind, to_id, "
        "created_at) VALUES ('t', 0, ?, 'image', ?, 'x')", (a, a))
    app_db.execute(
        "INSERT INTO neighborhood_steps(trail_id, step_index, from_video_id, from_ts, to_kind, "
        "to_id, to_ts, created_at) VALUES ('t', 1, ?, 3.0, 'frame', ?, 4.0, 'x')", (video, video))

    app_db.execute("DELETE FROM videos WHERE id=?", (video,))
    assert [r["step_index"] for r in app_db.query(
        "SELECT step_index FROM neighborhood_steps")] == [0]
    app_db.execute("DELETE FROM images WHERE id=?", (a,))
    assert app_db.query("SELECT COUNT(*) c FROM neighborhood_steps")[0]["c"] == 0


# ------------------------------------------------------------------- routes

@pytest.fixture
def library(app_db):
    return {
        "a": make_image(app_db, "a.jpg", unit_vec(DIM, 0)),
        "b": make_image(app_db, "b.jpg", unit_vec(DIM, 1)),
        "c": make_image(app_db, "c.jpg", unit_vec(DIM, 2)),
        "video": make_video(app_db, "v.mp4"),
        "video2": make_video(app_db, "w.mp4"),
    }


def _photo_step(client, from_id, **body):
    return client.post(f"/api/neighborhood/{from_id}/step", json=body)


def _video_step(client, video_id, ts, **body):
    return client.post(f"/api/neighborhood/video/{video_id}/step", params={"ts": ts},
                       json=body)


def _rows(db):
    return db.query("SELECT * FROM neighborhood_steps ORDER BY id")


def test_photo_to_frame_step_is_stored_with_the_second(api_client, app_db, library):
    r = _photo_step(api_client, library["a"], to_type="frame", to_id=library["video"],
                    to_ts=12.5)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["step_index"] == 0 and body["trail_id"]

    (row,) = _rows(app_db)
    assert row["from_image_id"] == library["a"]
    assert row["from_video_id"] is None and row["from_ts"] is None
    assert (row["to_kind"], row["to_id"], row["to_ts"]) == ("frame", library["video"], 12.5)


def test_server_mints_the_trail_id_and_counts_steps(api_client, library):
    first = _photo_step(api_client, library["a"], to_id=library["b"]).json()
    assert first["step_index"] == 0 and len(first["trail_id"]) == 32

    second = _video_step(api_client, library["video"], 3.0, trail_id=first["trail_id"],
                         to_type="image", to_id=library["c"]).json()
    assert second == {"ok": True, "trail_id": first["trail_id"], "step_index": 1}

    other = _photo_step(api_client, library["a"], to_id=library["b"]).json()
    assert other["trail_id"] != first["trail_id"] and other["step_index"] == 0


def test_blank_trail_id_is_treated_as_missing(api_client, library):
    r = _photo_step(api_client, library["a"], to_id=library["b"], trail_id="   ").json()
    assert r["trail_id"].strip() and r["trail_id"] != "   "


def test_video_step_records_the_start_frame(api_client, app_db, library):
    r = _video_step(api_client, library["video"], 7.25, to_type="image", to_id=library["a"],
                    weights={"pose": 1.0}, modes={"scene": "lock"}, rank=2)
    assert r.status_code == 200, r.text

    (row,) = _rows(app_db)
    assert row["from_image_id"] is None
    assert (row["from_video_id"], row["from_ts"]) == (library["video"], 7.25)
    assert (row["to_kind"], row["to_id"], row["to_ts"]) == ("image", library["a"], None)
    assert row["weights"] == '{"pose": 1.0}' and row["modes"] == '{"scene": "lock"}'
    assert row["rank"] == 2


def test_to_ts_is_dropped_when_the_destination_is_a_photo(api_client, app_db, library):
    r = _photo_step(api_client, library["a"], to_type="image", to_id=library["b"], to_ts=9.0)
    assert r.status_code == 200
    assert _rows(app_db)[0]["to_ts"] is None


def test_video_destination_may_keep_its_representative_second(api_client, app_db, library):
    r = _photo_step(api_client, library["a"], to_type="video", to_id=library["video"],
                    to_ts=4.0)
    assert r.status_code == 200
    row = _rows(app_db)[0]
    assert (row["to_kind"], row["to_ts"]) == ("video", 4.0)


def test_frame_without_to_ts_is_refused(api_client, app_db, library):
    r = _photo_step(api_client, library["a"], to_type="frame", to_id=library["video"])
    assert r.status_code == 400
    r = _video_step(api_client, library["video"], 1.0, to_type="frame", to_id=library["video2"])
    assert r.status_code == 400
    assert _rows(app_db) == []


def test_bad_to_type_is_refused(api_client, app_db, library):
    r = _photo_step(api_client, library["a"], to_type="collection", to_id=1)
    assert r.status_code == 400
    r = _video_step(api_client, library["video"], 1.0, to_type="nope", to_id=1)
    assert r.status_code == 400
    assert _rows(app_db) == []


@pytest.mark.parametrize("bad", [-0.5, -1])
def test_negative_to_ts_is_refused(api_client, app_db, library, bad):
    r = _photo_step(api_client, library["a"], to_type="frame", to_id=library["video"],
                    to_ts=bad)
    assert r.status_code == 400
    # even where it would be dropped, a negative second is refused first
    r = _photo_step(api_client, library["a"], to_type="image", to_id=library["b"], to_ts=bad)
    assert r.status_code == 400
    assert _rows(app_db) == []


def test_overlong_trail_id_is_refused(api_client, library):
    r = _photo_step(api_client, library["a"], to_id=library["b"], trail_id="x" * 65)
    assert r.status_code == 400


def test_unknown_video_and_unknown_image_are_404(api_client, library):
    assert _video_step(api_client, 99999, 1.0, to_id=library["a"]).status_code == 404
    assert _photo_step(api_client, 99999, to_id=library["a"]).status_code == 404


def test_negative_start_ts_on_the_video_route_is_refused(api_client, app_db, library):
    r = _video_step(api_client, library["video"], -1.0, to_id=library["a"])
    assert r.status_code == 400
    assert _rows(app_db) == []


def test_video_step_requires_ts(api_client, library):
    r = api_client.post(f"/api/neighborhood/video/{library['video']}/step",
                        json={"to_id": library["a"]})
    assert r.status_code == 422


def test_video_step_route_is_not_swallowed_by_the_image_step_route(api_client, library):
    """"video" would otherwise be parsed as an image id (422)."""
    r = _video_step(api_client, library["video"], 0.0, to_id=library["a"])
    assert r.status_code == 200


def test_trails_lists_a_mixed_photo_frame_photo_trail(api_client, library):
    a, b, video = library["a"], library["b"], library["video"]
    # Trail starts from a frame, goes to a photo, then from that photo to a frame.
    s0 = _video_step(api_client, video, 5.0, to_type="image", to_id=a,
                     weights={"pose": 0.7}, rank=1).json()
    trail = s0["trail_id"]
    s1 = _photo_step(api_client, a, trail_id=trail, to_type="frame", to_id=video,
                     to_ts=30.0, modes={"scene": "lock"}).json()
    s2 = _video_step(api_client, video, 30.0, trail_id=trail, to_type="image",
                     to_id=b).json()
    assert (s0["step_index"], s1["step_index"], s2["step_index"]) == (0, 1, 2)

    r = api_client.get("/api/neighborhood/trails")
    assert r.status_code == 200, r.text
    (item,) = r.json()["items"]
    assert item["trail_id"] == trail and item["length"] == 3
    steps = item["steps"]
    assert [s["step"] for s in steps] == [0, 1, 2]

    assert steps[0]["from"] is None
    assert steps[0]["from_center"] == {"type": "video", "video_id": video, "ts": 5.0}
    assert steps[0]["to"] == {"type": "image", "id": a}
    assert "ts" not in steps[0]["to"]
    assert steps[0]["weights"] == {"pose": 0.7} and steps[0]["rank"] == 1

    assert steps[1]["from"] == a
    assert steps[1]["from_center"] == {"type": "image", "id": a}
    assert steps[1]["to"] == {"type": "frame", "id": video, "ts": 30.0}
    assert steps[1]["modes"] == {"scene": "lock"}

    assert steps[2]["from"] is None
    assert steps[2]["from_center"] == {"type": "video", "video_id": video, "ts": 30.0}
    assert steps[2]["to"] == {"type": "image", "id": b}


def test_trails_to_ts_zero_is_kept(api_client, library):
    """to_ts 0.0 is a real second, not "absent" (a falsy-check would drop it)."""
    _photo_step(api_client, library["a"], to_type="frame", to_id=library["video"], to_ts=0.0)
    steps = api_client.get("/api/neighborhood/trails").json()["items"][0]["steps"]
    assert steps[0]["to"] == {"type": "frame", "id": library["video"], "ts": 0.0}


def test_trails_from_ts_zero_is_kept(api_client, library):
    _video_step(api_client, library["video"], 0.0, to_id=library["a"])
    steps = api_client.get("/api/neighborhood/trails").json()["items"][0]["steps"]
    assert steps[0]["from_center"] == {"type": "video", "video_id": library["video"],
                                       "ts": 0.0}


def test_migrated_old_rows_read_back_through_the_trails_route(api_client, app_db, library):
    _downgrade_to_v30(app_db)
    app_db.execute(
        "INSERT INTO neighborhood_steps(trail_id, step_index, from_image_id, to_kind, to_id, "
        "weights, modes, rank, created_at) VALUES ('old', 0, ?, 'image', ?, NULL, NULL, NULL, "
        "'2026-01-01T00:00:00')", (library["a"], library["b"]))
    app_db.init_db()

    steps = api_client.get("/api/neighborhood/trails").json()["items"][0]["steps"]
    assert steps == [{
        "step": 0, "from": library["a"],
        "from_center": {"type": "image", "id": library["a"]},
        "to": {"type": "image", "id": library["b"]},
        "weights": {}, "modes": {}, "rank": None, "created_at": "2026-01-01T00:00:00"}]


def test_nan_and_infinite_start_ts_are_refused(api_client, library):
    for bad in ("nan", "inf", "-inf"):
        r = _video_step(api_client, library["video"], bad, to_id=library["a"])
        assert r.status_code == 400, bad


# ---- ids beyond SQLite's signed 64-bit range --------------------------------
# Bound straight into SQL they raise OverflowError (a 500); the routes reject
# them first, same guard as app/media_views.py (MAX_SQLITE_INT).

BIG = 2 ** 63


def test_huge_image_id_in_path_should_be_a_client_error(api_client, library):
    r = api_client.post(f"/api/neighborhood/{BIG}/step", json={"to_id": library["a"]})
    assert 400 <= r.status_code < 500


def test_huge_video_id_in_path_should_be_a_client_error(api_client, library):
    r = api_client.post(f"/api/neighborhood/video/{BIG}/step", params={"ts": 1},
                        json={"to_id": library["a"]})
    assert 400 <= r.status_code < 500


def test_huge_to_id_in_body_should_be_a_client_error(api_client, library):
    r = api_client.post(f"/api/neighborhood/{library['a']}/step", json={"to_id": BIG})
    assert 400 <= r.status_code < 500
