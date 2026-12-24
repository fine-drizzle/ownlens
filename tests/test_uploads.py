"""Tests for manual media upload domain logic and HTTP API (app/uploads.py, app/routers/uploads.py)."""

from __future__ import annotations

import hashlib
import io
import time
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.auth as auth
import app.db as db
import app.main as main
import app.uploads as uploads
import app.video as video


def _make_image_bytes(
    color: tuple[int, int, int] = (40, 120, 200),
    size: tuple[int, int] = (64, 48),
    fmt: str = "JPEG",
    exif_dt: str | None = None,
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    save_kwargs = {}
    if fmt.upper() == "JPEG" and exif_dt:
        exif = img.getexif()
        exif[306] = exif_dt  # DateTime
        save_kwargs["exif"] = exif.tobytes()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _blake2(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def test_uploads_require_auth(app_db):
    auth.set_password("secret-pass")
    client = TestClient(main.app)

    assert client.get("/api/uploads/config").status_code == 401
    assert client.put("/api/uploads/config", json={"organize_by_date": False}).status_code == 401
    assert client.post(
        "/api/uploads/file?filename=a.jpg",
        content=_make_image_bytes(),
    ).status_code == 401
    assert client.post("/api/uploads/complete").status_code == 401


def test_upload_image_happy_path_exif_and_builtin_dir(api_client, app_db):
    raw = _make_image_bytes(color=(10, 200, 90), size=(80, 60), exif_dt="2023:07:15 14:30:00")
    r = api_client.post(
        "/api/uploads/file",
        params={"filename": "holiday.jpg"},
        content=raw,
        headers={"Content-Type": "image/jpeg"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["status"] == "uploaded"
    assert body["media"] == "image"
    assert body["width"] == 80
    assert body["height"] == 60
    assert body["size"] == len(raw)
    assert body["content_hash"] == _blake2(raw)
    assert body["taken_at"] == "2023-07-15T14:30:00"

    saved = Path(body["path"])
    assert saved.is_file()
    assert saved.read_bytes() == raw
    assert saved.parent == db.UPLOAD_DIR.resolve() / "2023" / "07"
    assert saved.name == "holiday.jpg"

    dirs = db.query("SELECT path FROM directories")
    assert [d["path"] for d in dirs] == [str(db.UPLOAD_DIR.resolve())]


def test_upload_uses_last_modified_ms_fallback_and_preserves_mtime(api_client):
    dt = datetime(2022, 11, 5, 9, 15, 0)
    ms = int(dt.timestamp() * 1000)
    raw = _make_image_bytes(fmt="PNG", size=(32, 32))
    r = api_client.post(
        "/api/uploads/file",
        params={"filename": "shot.png", "last_modified_ms": ms},
        content=raw,
    )
    assert r.status_code == 200, r.text
    saved = Path(r.json()["path"])
    assert saved.parent == db.UPLOAD_DIR.resolve() / "2022" / "11"
    assert abs(saved.stat().st_mtime - (ms / 1000.0)) < 2.0


def test_upload_config_and_target_directory_lifecycle(api_client, tmp_path):
    custom_dir = tmp_path / "my_photos"
    custom_dir.mkdir()
    assert api_client.post("/api/dirs", json={"path": str(custom_dir)}).status_code == 200
    dir_id = db.query("SELECT id FROM directories WHERE path=?", (str(custom_dir.resolve()),))[0]["id"]

    cfg = api_client.put(
        "/api/uploads/config",
        json={"directory_id": dir_id, "organize_by_date": False},
    )
    assert cfg.status_code == 200, cfg.text
    assert cfg.json()["default_directory_id"] == dir_id
    assert cfg.json()["organize_by_date"] is False

    raw = _make_image_bytes()
    r = api_client.post("/api/uploads/file", params={"filename": "flat.jpg"}, content=raw)
    assert r.status_code == 200, r.text
    saved = Path(r.json()["path"])
    assert saved == custom_dir.resolve() / "flat.jpg"

    # Invalid directory_id -> 404
    bad = api_client.put("/api/uploads/config", json={"directory_id": 99999})
    assert bad.status_code == 404

    # Deleting the chosen directory resets default_directory_id cleanly
    assert api_client.delete(f"/api/dirs/{dir_id}").status_code == 200
    after = api_client.get("/api/uploads/config").json()
    assert after["default_directory_id"] is None


def test_filename_sanitization_and_collision_suffixes(api_client):
    assert uploads.sanitize_filename("../../evil.JPG") == ("evil", ".jpg")
    assert uploads.sanitize_filename(r"C:\foo\bar\baz.png") == ("baz", ".png")
    assert uploads.sanitize_filename("CON.jpg") == ("_CON", ".jpg")
    assert uploads.sanitize_filename('bad<>:"|?*name.webp')[1] == ".webp"

    raw1 = _make_image_bytes(color=(1, 2, 3))
    raw2 = _make_image_bytes(color=(250, 120, 10))
    r1 = api_client.post(
        "/api/uploads/file",
        params={"filename": "../../photo.jpg", "organize_by_date": "false"},
        content=raw1,
    )
    r2 = api_client.post(
        "/api/uploads/file",
        params={"filename": "photo.jpg", "organize_by_date": "false"},
        content=raw2,
    )
    assert r1.status_code == 200 and r2.status_code == 200
    p1, p2 = Path(r1.json()["path"]), Path(r2.json()["path"])
    assert p1.name == "photo.jpg"
    assert p2.name == "photo (1).jpg"
    assert p1.read_bytes() == raw1
    assert p2.read_bytes() == raw2


def test_upload_validation_and_no_leftover_tmp(api_client, monkeypatch):
    # Unsupported extension
    r = api_client.post("/api/uploads/file", params={"filename": "script.exe"}, content=b"MZ123")
    assert r.status_code == 400

    # Empty body
    r = api_client.post("/api/uploads/file", params={"filename": "empty.jpg"}, content=b"")
    assert r.status_code == 400

    # Corrupt image bytes renamed .jpg
    r = api_client.post("/api/uploads/file", params={"filename": "fake.jpg"}, content=b"not an image")
    assert r.status_code == 400

    # Oversized upload
    monkeypatch.setattr(uploads, "MAX_IMAGE_UPLOAD_BYTES", 32)
    r = api_client.post(
        "/api/uploads/file",
        params={"filename": "big.jpg"},
        content=_make_image_bytes(),
    )
    assert r.status_code == 413

    # Video disabled
    r = api_client.post("/api/uploads/file", params={"filename": "clip.mp4"}, content=b"0000")
    assert r.status_code == 400

    # Ensure no leftover .tmp files anywhere under UPLOAD_DIR
    if db.UPLOAD_DIR.exists():
        assert list(db.UPLOAD_DIR.rglob("*.tmp")) == []


def test_upload_video_enabled_with_probe(api_client, monkeypatch):
    db.set_setting("videos_enabled", "1")
    monkeypatch.setattr(
        video,
        "probe",
        lambda path: {
            "duration": 12.5,
            "vcodec": "h264",
            "acodec": "aac",
            "width": 1280,
            "height": 720,
            "container": ".mp4",
        },
    )
    ok = api_client.post(
        "/api/uploads/file",
        params={"filename": "clip.mp4", "organize_by_date": "false"},
        content=b"fake-mp4-stream",
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["media"] == "video"
    assert ok.json()["duration"] == 12.5
    assert Path(ok.json()["path"]).is_file()

    monkeypatch.setattr(video, "probe", lambda path: None)
    bad = api_client.post(
        "/api/uploads/file",
        params={"filename": "corrupt.mp4", "organize_by_date": "false"},
        content=b"broken-mp4-stream",
    )
    assert bad.status_code == 400
    assert list(db.UPLOAD_DIR.rglob("*.tmp")) == []


def test_duplicate_skipping_db_same_batch_and_override(api_client, tmp_path):
    raw = _make_image_bytes(color=(99, 88, 77))
    chash = _blake2(raw)
    existing_path = tmp_path / "already.jpg"
    existing_path.write_bytes(raw)
    dir_id = db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(tmp_path.resolve()), db.now()),
    )
    img_id = db.execute(
        "INSERT INTO images(path, directory_id, size, mtime, content_hash, indexed_at, missing) "
        "VALUES (?,?,?,?,?,?,0)",
        (str(existing_path), dir_id, len(raw), time.time(), chash, db.now()),
    )

    # Existing DB duplicate is skipped
    r_dup = api_client.post("/api/uploads/file", params={"filename": "dup.jpg"}, content=raw)
    assert r_dup.status_code == 200, r_dup.text
    assert r_dup.json()["status"] == "duplicate"
    assert r_dup.json()["existing_id"] == img_id
    assert not db.UPLOAD_DIR.exists() or list(db.UPLOAD_DIR.rglob("dup.jpg")) == []

    # Same-batch duplicate before scan_index runs
    raw2 = _make_image_bytes(color=(12, 34, 56))
    r_first = api_client.post(
        "/api/uploads/file",
        params={"filename": "batch.jpg", "organize_by_date": "false"},
        content=raw2,
    )
    r_second = api_client.post(
        "/api/uploads/file",
        params={"filename": "batch2.jpg", "organize_by_date": "false"},
        content=raw2,
    )
    assert r_first.json()["status"] == "uploaded"
    assert r_second.json()["status"] == "duplicate"
    assert r_second.json()["existing_id"] is None

    # Override skip_duplicates=false saves a second copy
    r_force = api_client.post(
        "/api/uploads/file",
        params={"filename": "batch.jpg", "organize_by_date": "false", "skip_duplicates": "false"},
        content=raw2,
    )
    assert r_force.json()["status"] == "uploaded"
    assert Path(r_force.json()["path"]).name == "batch (1).jpg"


def test_collection_linking_smart_reject_duplicate_and_pending(api_client, tmp_path):
    smart = api_client.post(
        "/api/collections",
        json={"name": "Smart", "rule": {"name": "trip"}},
    )
    assert smart.status_code == 200, smart.text
    smart_id = smart.json()["id"]

    manual = api_client.post("/api/collections", json={"name": "Trip"})
    assert manual.status_code == 200, manual.text
    manual_id = manual.json()["id"]

    raw = _make_image_bytes(color=(1, 200, 200))
    r_smart = api_client.post(
        "/api/uploads/file",
        params={"filename": "x.jpg", "collection_id": smart_id},
        content=raw,
    )
    assert r_smart.status_code == 409

    # Upload new image linked to manual album -> queued in pending_upload_collections
    r_new = api_client.post(
        "/api/uploads/file",
        params={"filename": "trip1.jpg", "collection_id": manual_id, "organize_by_date": "false"},
        content=raw,
    )
    assert r_new.status_code == 200, r_new.text
    saved_path = r_new.json()["path"]
    assert db.query(
        "SELECT 1 FROM pending_upload_collections WHERE path=? AND collection_id=?",
        (saved_path, manual_id),
    )

    # Simulate scan_index indexing trip1.jpg
    new_img_id = db.execute(
        "INSERT INTO images(path, directory_id, size, mtime, content_hash, indexed_at, missing) "
        "VALUES (?,?,?,?,?,?,0)",
        (saved_path, r_new.json()["directory_id"], len(raw), time.time(), _blake2(raw), db.now()),
    )
    linked = uploads.apply_pending_collections()
    assert linked == 1
    assert db.query(
        "SELECT 1 FROM collection_items WHERE collection_id=? AND image_id=?",
        (manual_id, new_img_id),
    )
    assert not db.query("SELECT 1 FROM pending_upload_collections")

    # Duplicate upload with a second manual album links immediately
    manual2_id = api_client.post("/api/collections", json={"name": "Best"}).json()["id"]
    r_dup = api_client.post(
        "/api/uploads/file",
        params={"filename": "trip1_copy.jpg", "collection_id": manual2_id},
        content=raw,
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["status"] == "duplicate"
    assert r_dup.json()["added_to_collection"] is True
    assert db.query(
        "SELECT 1 FROM collection_items WHERE collection_id=? AND image_id=?",
        (manual2_id, new_img_id),
    )

    # Minor-blocked pending upload is dropped without linking
    raw_blocked = _make_image_bytes(color=(220, 10, 10))
    r_blk = api_client.post(
        "/api/uploads/file",
        params={"filename": "blocked.jpg", "collection_id": manual_id, "organize_by_date": "false"},
        content=raw_blocked,
    )
    blk_path = r_blk.json()["path"]
    blk_id = db.execute(
        "INSERT INTO images(path, directory_id, size, mtime, content_hash, indexed_at, missing) "
        "VALUES (?,?,?,?,?,?,1)",
        (blk_path, r_blk.json()["directory_id"], len(raw_blocked), time.time(), _blake2(raw_blocked), db.now()),
    )
    db.execute(
        "INSERT INTO minor_blocks(image_id, score, model, blocked_at, allowed) VALUES (?,?,?,?,0)",
        (blk_id, 0.99, "test", db.now()),
    )
    assert uploads.apply_pending_collections() == 0
    assert not db.query(
        "SELECT 1 FROM collection_items WHERE collection_id=? AND image_id=?",
        (manual_id, blk_id),
    )
    assert not db.query("SELECT 1 FROM pending_upload_collections")


def test_upload_complete_scan_queueing(api_client):
    r1 = api_client.post("/api/uploads/complete")
    assert r1.status_code == 200
    job1 = r1.json()["job_id"]
    assert job1 is not None

    # Reuses existing queued scan_index
    r2 = api_client.post("/api/uploads/complete")
    assert r2.status_code == 200
    assert r2.json()["job_id"] == job1

    # Simulate job1 moving to running -> next complete enqueues one follow-up scan
    db.execute("UPDATE jobs SET state='running' WHERE id=?", (job1,))
    r3 = api_client.post("/api/uploads/complete")
    assert r3.status_code == 200
    job2 = r3.json()["job_id"]
    assert job2 is not None and job2 != job1

    # Another complete while job2 is queued reuses job2
    r4 = api_client.post("/api/uploads/complete")
    assert r4.json()["job_id"] == job2
