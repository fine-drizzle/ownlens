"""Boundaries for the existing v1-v21 SQLite migration runner.

The tests exercise ``app.db`` itself so the legacy API remains the only
migration entry point while the historical callbacks become independent from
current feature modules.
"""

import sqlite3
import threading

import numpy as np
import pytest

from app import db
from conftest import insert_pose_instance, make_image, unit_vec


def _switch_db(monkeypatch, db_mod, root):
    old_connection = getattr(db_mod._local, "conn", None)
    if old_connection is not None:
        old_connection.close()
    data_dir = root / "data"
    monkeypatch.setattr(db_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(db_mod, "DB_PATH", data_dir / "library.sqlite3")
    monkeypatch.setattr(db_mod, "THUMB_DIR", data_dir / "thumbs")
    monkeypatch.setattr(db_mod, "MODELS_DIR", data_dir / "models")
    monkeypatch.setattr(db_mod, "VIDEO_THUMB_DIR", data_dir / "thumbs" / "video")
    monkeypatch.setattr(db_mod, "TRANSCODE_DIR", data_dir / "transcodes")
    monkeypatch.setattr(db_mod, "BACKUP_DIR", data_dir / "backups")
    monkeypatch.setattr(db_mod, "TRASH_DIR", data_dir / "trash")
    monkeypatch.setattr(db_mod, "_local", threading.local())
    return data_dir


def _schema_signature(path):
    with sqlite3.connect(path) as conn:
        return set(
            conn.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )


def _store_clothing_rows(db_mod, pose_id):
    for part in ("upper", "lower"):
        for family in ("dino", "clip", "color"):
            db_mod.execute(
                "INSERT INTO region_embeddings(scope, ref_id, space, model, vector) "
                "VALUES ('pose_instance', ?, ?, 'migration-test', ?)"
                , (pose_id, f"cloth_{part}_{family}", b"vector"))


def test_v15_fallback_cleanup_is_frozen_and_feature_independent(app_db):
    fallback_image = make_image(app_db, "fallback.jpg", unit_vec(8, 0))
    fallback_pose = insert_pose_instance(app_db, fallback_image)
    app_db.execute(
        "UPDATE pose_instances SET bbox=? WHERE id=?",
        ("[0,0,1,1]", fallback_pose),
    )
    app_db.execute(
        "UPDATE images SET cloth_indexed_at=? WHERE id=?",
        (app_db.now(), fallback_image),
    )
    _store_clothing_rows(app_db, fallback_pose)

    visible_image = make_image(app_db, "visible.jpg", unit_vec(8, 1))
    visible_pose = insert_pose_instance(app_db, visible_image)
    visible_kp = np.zeros((26, 3), dtype=np.float32)
    visible_kp[:, 2] = 0.9
    app_db.execute(
        "UPDATE pose_instances SET bbox=?, kp2d=? WHERE id=?",
        ("[0,0,1,1]", visible_kp.tobytes(), visible_pose),
    )
    app_db.execute(
        "UPDATE images SET cloth_indexed_at=? WHERE id=?",
        (app_db.now(), visible_image),
    )
    _store_clothing_rows(app_db, visible_pose)

    app_db._migration_15_clothing_fallback_crops(app_db.get_conn())

    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE ref_id=?", (fallback_pose,)
    ) == []
    assert len(app_db.query(
        "SELECT 1 FROM region_embeddings WHERE ref_id=?", (visible_pose,)
    )) == 6
    assert app_db.query(
        "SELECT cloth_indexed_at FROM images WHERE id=?", (fallback_image,)
    )[0]["cloth_indexed_at"] is None
    assert app_db.query(
        "SELECT cloth_indexed_at FROM images WHERE id=?", (visible_image,)
    )[0]["cloth_indexed_at"] is not None


def test_v15_fallback_threshold_keeps_float32_boundary(app_db):
    image_id = make_image(app_db, "threshold.jpg", unit_vec(8, 2))
    pose_id = insert_pose_instance(app_db, image_id)
    boundary_kp = np.zeros((26, 3), dtype=np.float32)
    boundary_kp[:, 2] = np.float32(0.45)
    app_db.execute(
        "UPDATE pose_instances SET bbox=?, kp2d=? WHERE id=?",
        ("[0,0,1,1]", boundary_kp.tobytes(), pose_id),
    )
    _store_clothing_rows(app_db, pose_id)

    app_db._migration_15_clothing_fallback_crops(app_db.get_conn())

    assert len(app_db.query(
        "SELECT 1 FROM region_embeddings WHERE ref_id=?", (pose_id,)
    )) == 6


def test_new_database_matches_upgrade_from_v18(app_db, monkeypatch, tmp_path):
    staged_data = _switch_db(monkeypatch, db, tmp_path / "staged")
    staged_data.mkdir(parents=True, exist_ok=True)
    db.init_db()
    connection = db.get_conn()
    connection.execute("DROP TABLE IF EXISTS sapiens_nudenet_boxes")
    connection.execute("DROP TABLE IF EXISTS sapiens_nudenet_runs")
    connection.execute("DROP TABLE IF EXISTS sapiens_person_maps")
    connection.execute("DROP TABLE IF EXISTS sapiens_runs")
    connection.execute("DROP TABLE IF EXISTS exposure_annotation_events")
    connection.execute("DROP TABLE IF EXISTS exposure_annotations")
    connection.execute("DELETE FROM schema_migrations WHERE version >= 19")
    connection.commit()
    staged_signature = _schema_signature(db.DB_PATH)

    # The staged database now has the shape and ledger of a v18 library.
    old_connection = getattr(db._local, "conn", None)
    if old_connection is not None:
        old_connection.close()
    monkeypatch.setattr(db, "_local", threading.local())
    db.init_db()
    staged_signature = _schema_signature(db.DB_PATH)

    _switch_db(monkeypatch, db, tmp_path / "fresh")
    db.init_db()
    fresh_signature = _schema_signature(db.DB_PATH)

    assert staged_signature == fresh_signature


def test_failed_migration_rolls_back_its_writes(app_db, monkeypatch):
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 15")

    def fail_after_write(conn):
        conn.execute(
            "INSERT INTO settings(key, value) VALUES ('migration-probe', 'written')"
        )
        raise RuntimeError("synthetic migration failure")

    monkeypatch.setattr(
        app_db,
        "MIGRATIONS",
        [
            (version, name, fail_after_write if version == 15 else migrate)
            for version, name, migrate in app_db.MIGRATIONS
        ],
    )

    with pytest.raises(RuntimeError, match="synthetic migration failure"):
        app_db.init_db()

    assert app_db.query(
        "SELECT 1 FROM settings WHERE key='migration-probe'"
    ) == []
    assert app_db.query("SELECT MAX(version) AS version FROM schema_migrations")[0]["version"] == 14


def test_v21_failure_rolls_back_schema_ddl_ledger_and_data(app_db, monkeypatch):
    """The schema DDL and v21 callback share one rollback boundary."""
    app_db.execute(
        "INSERT INTO settings(key, value) VALUES ('v21-probe', 'kept')"
    )
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 21")

    def fail_after_ddl(conn):
        conn.execute("ALTER TABLE images ADD COLUMN v21_probe TEXT")
        conn.execute(
            "UPDATE settings SET value='must-rollback' WHERE key='v21-probe'"
        )
        raise RuntimeError("synthetic v21 failure")

    monkeypatch.setattr(
        app_db,
        "SCHEMA",
        app_db.SCHEMA
        + "\nCREATE TABLE v21_schema_probe (value TEXT NOT NULL);\n",
    )
    monkeypatch.setattr(
        app_db,
        "MIGRATIONS",
        [
            (version, name, fail_after_ddl if version == 21 else migrate)
            for version, name, migrate in app_db.MIGRATIONS
        ],
    )

    with pytest.raises(RuntimeError, match="synthetic v21 failure"):
        app_db.init_db()

    assert app_db.query(
        "SELECT value FROM settings WHERE key='v21-probe'"
    )[0]["value"] == "kept"
    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == 20
    assert app_db.query(
        "SELECT 1 FROM schema_migrations WHERE version=21"
    ) == []
    assert app_db.query(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v21_schema_probe'"
    ) == []
    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        app_db.query("SELECT v21_probe FROM images")


def test_v21_replays_former_startup_columns_for_v20_library(app_db):
    startup_columns = (
        ("pose_instances", "orientation"),
        ("pose_instances", "orientation_confidence"),
        ("pose_instances", "orientation_reason"),
        ("collections", "pinned"),
        ("images", "cover_indexed_at"),
        ("video_frames", "sharpness"),
    )
    for table, column in startup_columns:
        app_db.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 21")

    app_db.init_db()

    for table, column in startup_columns:
        assert column in {
            row["name"] for row in app_db.query(f"PRAGMA table_info({table})")
        }
    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == app_db.CURRENT_SCHEMA_VERSION


def test_init_db_rejects_active_transaction_without_rolling_it_back(app_db):
    app_db.execute(
        "INSERT INTO settings(key, value) VALUES ('transaction-probe', 'before')"
    )

    with app_db.transaction() as conn:
        conn.execute(
            "UPDATE settings SET value='inside' WHERE key='transaction-probe'"
        )
        with pytest.raises(RuntimeError, match="init_db cannot run inside"):
            app_db.init_db()
        assert conn.execute(
            "SELECT value FROM settings WHERE key='transaction-probe'"
        ).fetchone()[0] == "inside"

    assert app_db.query(
        "SELECT value FROM settings WHERE key='transaction-probe'"
    )[0]["value"] == "inside"


def test_future_schema_is_rejected_before_startup_mutation(app_db):
    future = app_db.CURRENT_SCHEMA_VERSION + 1
    app_db.execute(
        "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?,?,?)",
        (future, "future-test", app_db.now()),
    )

    with pytest.raises(RuntimeError, match="newer than supported"):
        app_db.init_db()

    assert app_db.query(
        "SELECT name FROM schema_migrations WHERE version=?", (future,)
    )[0]["name"] == "future-test"


def test_wal_backup_includes_committed_rows(app_db):
    app_db.execute(
        "INSERT INTO settings(key, value) VALUES ('wal-probe', 'committed')"
    )

    backup = app_db._backup_before_migration(18)

    with sqlite3.connect(backup) as copied:
        assert copied.execute(
            "SELECT value FROM settings WHERE key='wal-probe'"
        ).fetchone() == ("committed",)


def test_v25_removes_the_caption_feature_and_its_queued_jobs(app_db):
    """A v24 library carrying caption rows must come out clean on v25.

    The tables are re-created by hand here because SCHEMA no longer declares
    them — which is the point: after this migration a fresh database and an
    upgraded one must look identical.
    """
    app_db.execute("""CREATE TABLE image_captions (
        image_id INTEGER NOT NULL, model_key TEXT NOT NULL, model_repo TEXT NOT NULL,
        model_revision TEXT NOT NULL, task_prompt TEXT NOT NULL, caption TEXT NOT NULL,
        source_fingerprint TEXT, generated_at TEXT NOT NULL,
        PRIMARY KEY (image_id, model_key))""")
    app_db.execute("""CREATE VIRTUAL TABLE image_captions_fts USING fts5(
        caption, image_id UNINDEXED, model_key UNINDEXED)""")
    app_db.execute("""CREATE TABLE caption_embeddings (
        image_id INTEGER NOT NULL, caption_model_key TEXT NOT NULL,
        embedding_model_key TEXT NOT NULL, caption_generated_at TEXT NOT NULL,
        vector BLOB NOT NULL, embedded_at TEXT NOT NULL,
        PRIMARY KEY (image_id, caption_model_key, embedding_model_key))""")
    image_id = make_image(app_db, "captioned.jpg", unit_vec(4, 0))
    app_db.execute(
        "INSERT INTO image_captions VALUES (?,?,?,?,?,?,?,?)",
        (image_id, "florence-nsfw-v2-ext", "repo", "rev", "<C>", "a caption", "1:2", "now"))
    app_db.set_setting("caption_enabled", "1")
    app_db.set_setting("caption_model", "florence-nsfw-v2-ext")
    app_db.execute(
        "INSERT INTO artifact_status(entity_type, entity_id, artifact, model, state, updated_at)"
        " VALUES ('image', ?, 'caption', 'florence-nsfw-v2-ext', 'ready', ?)",
        (image_id, app_db.now()))
    app_db.execute(
        "INSERT INTO jobs(kind, payload, state, created_at, updated_at) "
        "VALUES ('caption_index','{}','queued',?,?)",
        (app_db.now(), app_db.now()))
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 25")

    app_db.init_db()

    tables = {row["name"] for row in app_db.query(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert not tables & {"image_captions", "image_captions_fts", "caption_embeddings"}
    assert app_db.get_setting("caption_enabled") is None
    assert app_db.get_setting("caption_model") is None
    assert not app_db.query("SELECT 1 FROM artifact_status WHERE artifact='caption'")
    # A queued job for an unregistered kind would be requeued forever.
    assert not app_db.query("SELECT 1 FROM jobs WHERE kind='caption_index'")
    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == app_db.CURRENT_SCHEMA_VERSION


def test_v25_is_a_no_op_on_a_library_that_never_had_captions(app_db):
    """Most libraries have nothing to drop; the migration must not care."""
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 25")

    app_db.init_db()

    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == app_db.CURRENT_SCHEMA_VERSION


def test_v26_gives_an_existing_library_the_sam2_scene_mark(app_db):
    """A new COLUMN_MIGRATIONS entry only reaches existing databases via a
    numbered migration — the trap migration 12 already documents."""
    app_db.execute("ALTER TABLE images DROP COLUMN scene_sam2_indexed_at")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 26")

    app_db.init_db()

    columns = {row["name"] for row in app_db.query("PRAGMA table_info(images)")}
    assert "scene_sam2_indexed_at" in columns
    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == app_db.CURRENT_SCHEMA_VERSION


def test_v38_removes_exposure_review_tables(app_db):
    legacy_tables = (
        "exposure_annotations",
        "exposure_annotation_events",
        "sapiens_runs",
        "sapiens_person_maps",
        "sapiens_nudenet_runs",
        "sapiens_nudenet_boxes",
    )
    for table in legacy_tables:
        app_db.execute(f"CREATE TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY)")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 38")

    app_db.init_db()

    tables = {
        row["name"]
        for row in app_db.query("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert not (tables & set(legacy_tables))
    assert app_db.query(
        "SELECT MAX(version) AS version FROM schema_migrations"
    )[0]["version"] == app_db.CURRENT_SCHEMA_VERSION
