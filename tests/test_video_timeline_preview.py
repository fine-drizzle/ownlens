"""Timeline preview in the player (DESIGN-BRIEF A-25, layer 3).

Two contracts: ``/api/videos/{id}/moments`` hands the player every indexed
moment at once (it snaps the cursor itself), and a thumbnail that is already
on disk is served under a *read* lease, so previews keep working while the
same video streams (``/api/video-file`` holds a read lease for the whole
response).
"""
from __future__ import annotations

import asyncio
import time

import pytest
from PIL import Image

from app import video
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from tests.conftest import make_video, make_video_frame, unit_vec

DIM = 8


@pytest.fixture
def isolated_manager(monkeypatch):
    manager = ArtifactLeaseManager(poll_interval=0.01)
    monkeypatch.setattr(artifact_leases, "manager", manager)
    return manager


def _cache_thumb(db_mod, video_id: int, ts: float):
    db_mod.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    path = db_mod.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
    return path


# ---------- /moments ----------

def test_moments_lists_every_indexed_moment_in_time_order(app_db, api_client):
    vid = make_video(app_db, "long.mp4")
    app_db.execute("UPDATE videos SET duration=? WHERE id=?", (2520.0, vid))
    # More than /frames' 1000 cap: a preview wants all of them, not a summary.
    for i in reversed(range(1200)):
        make_video_frame(app_db, vid, i * 2.0 + 0.5, unit_vec(DIM, i % DIM))

    r = api_client.get(f"/api/videos/{vid}/moments")

    assert r.status_code == 200
    body = r.json()
    assert body["video_id"] == vid and body["duration"] == 2520.0
    assert body["message"] is None
    ts = [it["ts"] for it in body["items"]]
    assert len(ts) == 1200 and ts == sorted(ts)
    assert body["items"][0] == {"ts": 0.5, "thumb_url": f"/api/video-thumb/{vid}/500"}


def test_moments_skip_reference_frames_and_other_models(app_db, api_client):
    vid = make_video(app_db, "mixed.mp4")
    make_video_frame(app_db, vid, 1.0, unit_vec(DIM, 0))
    make_video_frame(app_db, vid, 2.0, unit_vec(DIM, 1))
    make_video_frame(app_db, vid, 3.0, unit_vec(DIM, 2), model="some-other-model")
    # A frame analysed on the spot for composition search is not a moment.
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (vid, 2.0, app_db.now()))

    body = api_client.get(f"/api/videos/{vid}/moments").json()

    assert [it["ts"] for it in body["items"]] == [1.0]


def test_moments_of_an_unindexed_video_says_why(app_db, api_client):
    vid = make_video(app_db, "fresh.mp4")

    body = api_client.get(f"/api/videos/{vid}/moments").json()

    assert body["items"] == []
    assert body["message"]


def test_moments_missing_video_404(app_db, api_client):
    assert api_client.get("/api/videos/999999/moments").status_code == 404


# ---------- thumbnails while the video streams ----------

def test_cached_thumbnail_is_served_while_the_video_streams(app_db, isolated_manager):
    from app.main import video_thumb
    vid = make_video(app_db, "playing.mp4")
    make_video_frame(app_db, vid, 1.0, unit_vec(DIM, 0))
    path = _cache_thumb(app_db, vid, 1.0)
    stream = isolated_manager.acquire_video_read(vid)   # what /api/video-file holds

    try:
        # Snaps 1.2s to the 1.0s moment, without waiting for the stream to end.
        response = asyncio.run(asyncio.wait_for(video_thumb(vid, 1200), 1))
        assert str(response.response.path) == str(path)
        assert response.headers["cache-control"] == "private, no-store"
        response.lease.release()
    finally:
        stream.release()
    assert isolated_manager.active_count(vid) == 0


def test_missing_thumbnail_waits_for_the_stream_then_rebuilds(
        app_db, isolated_manager, tmp_path, monkeypatch):
    from app.main import video_thumb
    source = tmp_path / "playing.mp4"
    source.write_bytes(b"placeholder")
    vid = make_video(app_db, str(source))
    make_video_frame(app_db, vid, 1.0, unit_vec(DIM, 0))
    monkeypatch.setattr(video, "extract_frame_at",
                        lambda path, ts, max_side: Image.new("RGB", (64, 36)))
    stream = isolated_manager.acquire_video_read(vid)

    async def scenario():
        task = asyncio.create_task(video_thumb(vid, 1000))
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with isolated_manager._condition:
                state = isolated_manager._videos.get(vid)
                if state is not None and state.writer_waiters:
                    break
            await asyncio.sleep(0.005)
        assert not task.done()          # writing a JPEG must not race the stream
        stream.release()
        return await asyncio.wait_for(task, 3)

    response = asyncio.run(scenario())
    assert (app_db.VIDEO_THUMB_DIR / f"{vid}_1000.jpg").is_file()
    response.lease.release()
    assert isolated_manager.active_count(vid) == 0
