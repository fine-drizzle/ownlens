"""Player "Show in file manager": opens only the video's path and allows local browsers only."""
import subprocess

import pytest
from fastapi.testclient import TestClient

import app.main as main


def _client(host):
    client = TestClient(main.app, client=(host, 50000))
    r = client.post("/api/auth/setup", json={"password": "test-pass-only"})
    assert r.status_code == 200, r.text
    return client


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, *a, **k: calls.append(list(args)))
    return calls


def _video(db, path):
    return db.execute("INSERT INTO videos(path, missing) VALUES (?,0)", (str(path),))


def test_reveal_opens_file_manager_on_the_video(app_db, tmp_path, launched):
    media = tmp_path / "clip one.mp4"
    media.write_bytes(b"x")
    video_id = _video(app_db, media)

    response = _client("127.0.0.1").post(f"/api/videos/{video_id}/reveal")

    assert response.status_code == 200
    assert len(launched) == 1
    assert any(str(media) in arg or arg == str(tmp_path) for arg in launched[0])


def test_reveal_refuses_lan_clients(app_db, tmp_path, launched):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"x")
    video_id = _video(app_db, media)

    response = _client("192.168.1.20").post(f"/api/videos/{video_id}/reveal")

    assert response.status_code == 403
    assert launched == []


def test_reveal_missing_file_is_404(app_db, tmp_path, launched):
    video_id = _video(app_db, tmp_path / "gone.mp4")

    response = _client("127.0.0.1").post(f"/api/videos/{video_id}/reveal")

    assert response.status_code == 404
    assert launched == []
