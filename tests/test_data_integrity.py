import sqlite3
import threading

import pytest

from app import artifacts, labels
from conftest import (insert_pose_instance, make_image, make_tag, make_video,
                      unit_vec)


def test_v32_neutral_feedback_upgrade_preserves_membership_labels_and_backup(app_db):
    from app import collections, collection_recommender
    tag_id = make_tag(app_db, "preserved")
    image_id = make_image(app_db, "preserved.jpg", unit_vec(4, 0))
    labels.record(image_id, tag_id, 1, source="detail")
    album_id = collections.create_collection("preserved")
    collections.add_to_collection(album_id, [image_id])
    app_db.execute("DROP TABLE collection_recommendation_skips")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 32")
    app_db.init_db()
    assert app_db.query("SELECT MAX(version) FROM schema_migrations")[0][0] == app_db.CURRENT_SCHEMA_VERSION
    assert app_db.query("SELECT value FROM labels WHERE image_id=?", (image_id,))[0][0] == 1
    assert app_db.query("SELECT image_id FROM collection_items WHERE collection_id=?", (album_id,))[0][0] == image_id
    assert list(app_db.BACKUP_DIR.glob(f"library.pre-v31-to-v{app_db.CURRENT_SCHEMA_VERSION}.*.sqlite3"))
    assert collection_recommender.skip(album_id, [{"type": "image", "id": image_id}]) == 1
    app_db.init_db()
    assert app_db.query("SELECT COUNT(*) FROM collection_recommendation_skips")[0][0] == 1
    app_db.execute("DELETE FROM collections WHERE id=?", (album_id,))
    assert not app_db.query("SELECT 1 FROM collection_recommendation_skips")


def test_transaction_rolls_back_all_writes(app_db):
    with pytest.raises(RuntimeError):
        with app_db.transaction():
            app_db.execute(
                "INSERT INTO directories(path, added_at) VALUES (?,?)",
                ("rollback-me", app_db.now()))
            raise RuntimeError("stop")
    assert app_db.query("SELECT 1 FROM directories WHERE path='rollback-me'") == []


def test_label_history_replays_clear_as_latest_action(app_db):
    tag_id = make_tag(app_db, "replayable")
    image_id = make_image(app_db, "replay.jpg", [1, 0, 0, 0])
    labels.record(image_id, tag_id, 1, source="detail")
    labels.clear(image_id, tag_id, source="detail_clear")
    latest = app_db.query(
        "SELECT action, value FROM label_events WHERE image_id=? AND tag_id=? "
        "ORDER BY id DESC LIMIT 1", (image_id, tag_id))[0]
    assert dict(latest) == {"action": "clear", "value": 0}


def test_invalidate_image_removes_stale_derivatives_not_labels(app_db):
    tag_id = make_tag(app_db, "keep-label")
    image_id = make_image(app_db, "changed.jpg", [1, 0, 0, 0])
    labels.record(image_id, tag_id, 1, source="detail")
    artifacts.ready("image", image_id, "clip", model="SigLIP2-B16",
                    fingerprint="old")

    artifacts.invalidate_image(image_id, "new")

    assert app_db.query("SELECT 1 FROM embeddings WHERE image_id=?", (image_id,)) == []
    assert app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id))[0]["value"] == 1
    status = app_db.query(
        "SELECT state, source_fingerprint FROM artifact_status "
        "WHERE entity_type='image' AND entity_id=? AND artifact='clip'",
        (image_id,))[0]
    assert dict(status) == {"state": "stale", "source_fingerprint": "new"}


def test_invalidate_image_removes_stale_thumbnail_and_metadata(app_db):
    image_id = make_image(app_db, "changed.jpg", [1, 0, 0, 0])
    app_db.THUMB_DIR.mkdir(parents=True, exist_ok=True)
    thumb = app_db.THUMB_DIR / f"{image_id}.jpg"
    thumb.write_bytes(b"old pixels")

    artifacts.invalidate_image(image_id, "new")

    assert not thumb.exists()
    row = app_db.query(
        "SELECT width, height, content_hash, phash, taken_at FROM images WHERE id=?",
        (image_id,))[0]
    assert all(row[key] is None for key in row.keys())
    status = app_db.query(
        "SELECT state FROM artifact_status WHERE entity_type='image' "
        "AND entity_id=? AND artifact='thumbnail'", (image_id,))[0]
    assert status["state"] == "stale"


def test_versioned_migration_creates_backup_before_upgrade(app_db, monkeypatch):
    app_db.execute("DELETE FROM schema_migrations")
    conn = getattr(app_db._local, "conn", None)
    if conn is not None:
        conn.close()
    monkeypatch.setattr(app_db, "_local", threading.local())

    app_db.init_db()

    assert app_db.query("SELECT MAX(version) v FROM schema_migrations")[0]["v"] \
        == app_db.CURRENT_SCHEMA_VERSION
    assert len(list(app_db.BACKUP_DIR.glob("library.pre-v0-to-v*.sqlite3"))) == 1


def test_real_legacy_event_table_migrates_before_action_column(app_db, monkeypatch):
    """Exercise the actual pre-versioned shape, not merely a current DB whose
    migration ledger was deleted."""
    conn = getattr(app_db._local, "conn", None)
    if conn is not None:
        conn.close()
    monkeypatch.setattr(app_db, "_local", threading.local())
    app_db.DB_PATH.unlink()

    legacy = sqlite3.connect(app_db.DB_PATH)
    legacy.executescript("""
        CREATE TABLE labels (
            image_id INTEGER NOT NULL, tag_id INTEGER NOT NULL,
            value INTEGER NOT NULL, labeled_at TEXT,
            PRIMARY KEY (image_id, tag_id)
        );
        CREATE TABLE label_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL, tag_id INTEGER NOT NULL,
            value INTEGER NOT NULL, source TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT INTO labels(image_id, tag_id, value, labeled_at)
        VALUES (7, 8, 1, '2026-01-01T00:00:00');
    """)
    legacy.commit()
    legacy.close()

    app_db.init_db()

    row = app_db.query(
        "SELECT image_id, tag_id, value, action, source FROM label_events")[0]
    assert dict(row) == {
        "image_id": 7, "tag_id": 8, "value": 1,
        "action": "set", "source": "migrated",
    }
    assert app_db.query("SELECT MAX(version) v FROM schema_migrations")[0]["v"] \
        == app_db.CURRENT_SCHEMA_VERSION


def test_v7_to_current_migration_backs_up_and_preserves_mixed_membership(app_db, monkeypatch):
    collection_id = app_db.execute(
        "INSERT INTO collections(name, created_at) VALUES (?,?)", ("舊相簿", app_db.now()))
    image_id = make_image(app_db, "legacy-photo.jpg", unit_vec(8, 0))
    video_id = make_video(app_db, "legacy-video.mp4")
    app_db.execute(
        "INSERT INTO collection_items(collection_id, image_id, added_at) VALUES (?,?,?)",
        (collection_id, image_id, app_db.now()))
    app_db.execute(
        "INSERT INTO collection_video_items(collection_id, video_id, added_at) VALUES (?,?,?)",
        (collection_id, video_id, app_db.now()))

    conn = getattr(app_db._local, "conn", None)
    if conn is not None:
        conn.close()
    monkeypatch.setattr(app_db, "_local", threading.local())

    legacy = sqlite3.connect(app_db.DB_PATH)
    legacy.executescript("""
        PRAGMA foreign_keys=OFF;
        DROP TABLE collection_recommendation_feedback;
        DROP TABLE collection_recommendations;
        DROP TABLE collection_models;
        ALTER TABLE collection_video_items DROP COLUMN evidence_source;
        ALTER TABLE collection_video_items DROP COLUMN evidence_ts;
        ALTER TABLE collections DROP COLUMN recommendation_min_items;
        ALTER TABLE collections DROP COLUMN recommendations_enabled;
        DELETE FROM schema_migrations WHERE version >= 8;
    """)
    legacy.commit()
    legacy.close()

    app_db.init_db()

    backups = list(app_db.BACKUP_DIR.glob(
        f"library.pre-v7-to-v{app_db.CURRENT_SCHEMA_VERSION}.*.sqlite3"))
    assert len(backups) == 1
    with sqlite3.connect(backups[0]) as backup:
        assert backup.execute(
            "SELECT collection_id, image_id FROM collection_items").fetchone() \
            == (collection_id, image_id)
        assert backup.execute(
            "SELECT collection_id, video_id FROM collection_video_items").fetchone() \
            == (collection_id, video_id)

    collection = app_db.query(
        "SELECT recommendations_enabled, recommendation_min_items FROM collections WHERE id=?",
        (collection_id,))[0]
    assert dict(collection) == {"recommendations_enabled": 1,
                                "recommendation_min_items": None}
    video_membership = app_db.query(
        "SELECT video_id, evidence_ts, evidence_source FROM collection_video_items WHERE collection_id=?",
        (collection_id,))[0]
    assert dict(video_membership) == {
        "video_id": video_id, "evidence_ts": None, "evidence_source": None,
    }
    assert app_db.query("SELECT MAX(version) v FROM schema_migrations")[0]["v"]         == app_db.CURRENT_SCHEMA_VERSION
    assert app_db.query(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='video_pose_instances'")


def test_v10_rebuilds_the_pose_index_instead_of_converting_it(app_db, monkeypatch):
    """The RTMPose swap must drop every pose row, not migrate it.

    BlazePose-33 keypoints, the descriptor anchors built on them, and
    BlazePose visibility scores have no meaning under Halpe-26 / SimCC. A
    converted row would sit in the same search index as freshly detected ones
    and silently mix two incompatible metric spaces.
    """
    image_id = make_image(app_db, "posed.jpg", unit_vec(8, 0))
    video_id = make_video(app_db, "posed.mp4")
    insert_pose_instance(app_db, image_id)
    app_db.execute(
        "UPDATE images SET pose_indexed_at=? WHERE id=?", (app_db.now(), image_id))
    app_db.execute(
        "INSERT INTO video_pose_scans(video_id, ts, scanned_at) VALUES (?,?,?)",
        (video_id, 1.0, app_db.now()))
    # A label is user data and must survive untouched.
    tag_id = make_tag(app_db, "站姿")
    app_db.execute(
        "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
        (image_id, tag_id, 1, app_db.now()))

    conn = getattr(app_db._local, "conn", None)
    if conn is not None:
        conn.close()
    monkeypatch.setattr(app_db, "_local", threading.local())
    legacy = sqlite3.connect(app_db.DB_PATH)
    legacy.execute("DELETE FROM schema_migrations WHERE version >= 10")
    legacy.commit()
    legacy.close()

    app_db.init_db()

    assert app_db.query("SELECT COUNT(*) c FROM pose_instances")[0]["c"] == 0
    assert app_db.query("SELECT COUNT(*) c FROM video_pose_scans")[0]["c"] == 0
    # Cleared so the index job picks the image up again.
    assert app_db.query(
        "SELECT pose_indexed_at p FROM images WHERE id=?", (image_id,))[0]["p"] is None
    # User data survives.
    assert app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?",
        (image_id, tag_id))[0]["value"] == 1

    columns = {r["name"] for r in app_db.query("PRAGMA table_info(pose_instances)")}
    assert "descriptor" not in columns and "kp3d" not in columns
    assert {"kp2d", "desc2d", "head_facing"} <= columns


def test_columns_added_after_v1_reach_an_already_migrated_database(app_db, monkeypatch):
    """COLUMN_MIGRATIONS runs only in migration 1, so columns added later are
    invisible to existing databases. Three per-axis timestamps were missed this
    way — fresh DBs worked, while upgraded DBs hit `no such column`."""
    for column in ("scene_indexed_at", "cloth_indexed_at", "pair_indexed_at"):
        app_db.execute(f"ALTER TABLE images DROP COLUMN {column}")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 12")
    conn = getattr(app_db._local, "conn", None)
    if conn is not None:
        conn.close()
    monkeypatch.setattr(app_db, "_local", threading.local())

    app_db.init_db()

    columns = {r["name"] for r in app_db.query("PRAGMA table_info(images)")}
    assert {"scene_indexed_at", "cloth_indexed_at", "pair_indexed_at"} <= columns
