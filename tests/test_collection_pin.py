"""Pinned albums: albums can be pinned to the navigation sidebar.

This is a UI preference, but existing v20 libraries still need migration v21
to add the column rather than skipping it because the schema ledger moved ahead.
"""
import sqlite3

import pytest

import app.collections as collections
import app.db as db


def _album(name: str) -> int:
    return collections.create_collection(name)


def test_new_album_is_not_pinned(app_db):
    _album("海邊")
    assert collections.list_collections()[0]["pinned"] is False


def test_pin_and_unpin(app_db):
    album_id = _album("家人")

    assert collections.set_pinned(album_id, True) is True
    assert collections.list_collections()[0]["pinned"] is True

    assert collections.set_pinned(album_id, False) is True
    assert collections.list_collections()[0]["pinned"] is False


def test_pinning_an_unknown_album_reports_it(app_db):
    assert collections.set_pinned(9999, True) is False


def test_pin_does_not_change_the_listing_order(app_db):
    """Keep sidebar order predictable so the most recently pinned album does not jump to the top."""
    for name in ("丙", "甲", "乙"):
        _album(name)
    collections.set_pinned(collections.list_collections()[-1]["id"], True)

    assert [c["name"] for c in collections.list_collections()] == ["丙", "乙", "甲"]


def test_v20_database_without_the_column_gains_it_during_v21_migration(app_db):
    """Simulate a v20 library missing the column; migration v21 must restore it transactionally."""
    conn = db.get_conn()
    conn.executescript("""
        CREATE TABLE collections_old AS SELECT id, name, created_at,
               recommendations_enabled, recommendation_min_items FROM collections;
        DROP TABLE collections;
        ALTER TABLE collections_old RENAME TO collections;
    """)
    conn.commit()
    with pytest.raises(sqlite3.OperationalError):
        db.query("SELECT pinned FROM collections")

    db.execute("DELETE FROM schema_migrations WHERE version >= 21")
    db.init_db()

    assert db.query("SELECT pinned FROM collections") == []


def test_pin_api_round_trip(api_client, app_db):
    album_id = _album("待整理")

    result = api_client.patch(f"/api/collections/{album_id}/pin", json={"pinned": True})
    assert result.status_code == 200
    assert result.json() == {"id": album_id, "pinned": True}

    listed = api_client.get("/api/collections").json()
    assert [c["name"] for c in listed if c["pinned"]] == ["待整理"]

    api_client.patch(f"/api/collections/{album_id}/pin", json={"pinned": False})
    assert [c for c in api_client.get("/api/collections").json() if c["pinned"]] == []


def test_pin_api_404s_on_an_unknown_album(api_client, app_db):
    assert api_client.patch("/api/collections/4242/pin", json={"pinned": True}).status_code == 404
