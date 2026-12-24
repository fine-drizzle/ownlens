import asyncio
import threading

import pytest
from starlette.requests import Request

from app import video
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from conftest import make_video, make_video_frame, unit_vec


@pytest.fixture(autouse=True)
def isolated_manager(monkeypatch):
    monkeypatch.setattr(artifact_leases, "manager", ArtifactLeaseManager())


@pytest.mark.parametrize("range_header,status", [(None, 200), ("bytes=1-3", 206),
                                                   ("bytes=99-100", 416)])
@pytest.mark.parametrize("send_fails", [False, True])
def test_playback_lease_lasts_through_asgi_send(app_db, tmp_path, range_header,
                                             status, send_fails):
    from app.main import video_file
    path = tmp_path / "play.mp4"
    path.write_bytes(b"abcdef")
    vid = make_video(app_db, str(path))
    scope = {"type": "http", "method": "GET", "path": "/", "headers": [],
             "asgi": {"version": "3.0", "spec_version": "2.4"}}
    if range_header:
        scope["headers"] = [(b"range", range_header.encode())]
    response = asyncio.run(video_file(vid, Request(scope)))
    assert response.status_code == status
    entered, acquired = threading.Event(), threading.Event()

    def writer():
        entered.set()
        with artifact_leases.write(vid):
            acquired.set()

    thread = threading.Thread(target=writer)
    thread.start()
    assert entered.wait(2)
    assert not acquired.wait(0.05)

    async def run():
        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            assert not acquired.is_set()
            if send_fails:
                raise RuntimeError("client disconnected")

        await response(scope, receive, send)

    try:
        if send_fails:
            with pytest.raises(RuntimeError, match="disconnected"):
                asyncio.run(run())
        else:
            asyncio.run(run())
    finally:
        response.lease.release()
        thread.join(2)
    assert acquired.is_set() and not thread.is_alive()


@pytest.mark.parametrize("whole_library", [False, True])
def test_purge_waits_for_reader_and_preserves_labels(app_db, whole_library):
    vid = make_video(app_db, "clear.mp4")
    make_video_frame(app_db, vid, 1.0, unit_vec(4, 0))
    tag = app_db.execute("INSERT INTO tags(name, created_at) VALUES (?,?)", ("manual", app_db.now()))
    app_db.execute("INSERT INTO frame_labels(video_id, ts, tag_id, value, source, labeled_at) "
                   "VALUES (?,1.0,?,1,'player',?)", (vid, tag, app_db.now()))
    lease = artifact_leases.read(vid)
    started, finished = threading.Event(), threading.Event()
    errors = []

    def purge():
        started.set()
        try:
            video.purge_video_derived(None if whole_library else vid)
        except BaseException as exc:
            errors.append(exc)
        finally:
            app_db.close_current_thread()
            finished.set()

    thread = threading.Thread(target=purge)
    thread.start()
    try:
        assert started.wait(2)
        assert not finished.wait(0.05)
        assert app_db.query("SELECT * FROM video_frames WHERE video_id=?", (vid,))
    finally:
        lease.release()
        thread.join(3)
    assert finished.is_set() and not errors
    assert not app_db.query("SELECT * FROM video_frames WHERE video_id=?", (vid,))
    assert app_db.query("SELECT value FROM frame_labels WHERE video_id=?", (vid,))[0]["value"] == 1


def test_response_task_cancellation_releases_lease():
    from starlette.responses import Response
    from app.infrastructure.media_response import LeasedResponse
    lease = artifact_leases.read(1)
    response = LeasedResponse(Response(b"body"), lease)

    async def run():
        sending = asyncio.Event()

        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            sending.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(response({"type": "http"}, receive, send))
        await sending.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert lease.released
    with artifact_leases.write(1):
        pass


@pytest.mark.parametrize("stop,expected", [("shutdown", "queued"), ("cancel", "cancelled")])
def test_waiting_video_writer_obeys_job_context(app_db, monkeypatch, stop, expected):
    import time
    from app import jobs
    vid = make_video(app_db, "busy.mp4")
    reader = artifact_leases.read(vid)
    monkeypatch.setattr(video, "_atomic_ffmpeg",
                        lambda *a, **k: pytest.fail("writer entered while read held"))
    runner = jobs.JobRunner({"video_remux": video.run_remux_job}, db_module=app_db)
    job_id = runner.enqueue("video_remux", {"video_id": vid})

    def state():
        return app_db.query("SELECT state FROM jobs WHERE id=?", (job_id,))[0]["state"]

    runner.start()
    try:
        deadline = time.monotonic() + 3
        while state() != "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert state() == "running"
        if stop == "shutdown":
            runner.request_stop("shutdown")
        else:
            runner.cancel(job_id)
        deadline = time.monotonic() + 3
        while state() != expected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert state() == expected
        assert not reader.released
    finally:
        runner.request_stop("shutdown")
        reader.release()
        assert runner.join(3)


def test_missing_media_route_releases_lease(app_db):
    from fastapi import HTTPException
    from app.main import video_file, video_thumb
    for route, args in [(video_file, (999, Request({"type": "http", "headers": []}))),
                        (video_thumb, (999, 0))]:
        with pytest.raises(HTTPException) as error:
            asyncio.run(route(*args))
        assert error.value.status_code == 404
        assert artifact_leases.manager.active_count(999) == 0


@pytest.mark.parametrize("send_fails", [False, True])
def test_thumbnail_blocks_global_purge_until_response_finishes(app_db, send_fails):
    from PIL import Image
    from app.main import video_thumb

    vid = make_video(app_db, "thumbnail.mp4")
    make_video_frame(app_db, vid, 1.0, unit_vec(4, 0))
    app_db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    path = app_db.VIDEO_THUMB_DIR / f"{vid}_1000.jpg"
    Image.new("RGB", (8, 8)).save(path)
    response = asyncio.run(video_thumb(vid, 1000))
    finished = threading.Event()
    errors = []

    def purge():
        try:
            video.purge_video_derived(None)
        except BaseException as exc:
            errors.append(exc)
        finally:
            app_db.close_current_thread()
            finished.set()

    thread = threading.Thread(target=purge)
    thread.start()

    async def run():
        async def receive():
            return {"type": "http.disconnect"}

        async def send(message):
            assert path.exists()
            assert not finished.is_set()
            if send_fails:
                raise RuntimeError("client disconnected")

        await response({"type": "http", "method": "GET", "headers": []}, receive, send)

    try:
        assert not finished.wait(0.05)
        if send_fails:
            with pytest.raises(RuntimeError, match="disconnected"):
                asyncio.run(run())
        else:
            asyncio.run(run())
        # Assert the wrapper itself released, before the test's cleanup.
        assert response.lease.released
        thread.join(3)
        assert finished.is_set() and not errors
        assert not path.exists()
    finally:
        response.lease.release()
        thread.join(3)


@pytest.mark.parametrize("unlink_fails", [False, True])
def test_purge_invalidates_cached_regions_even_after_file_failure(app_db, monkeypatch,
                                                                unlink_fails):
    from pathlib import Path
    from app import regions, search

    vid = make_video(app_db, "cached.mp4")
    regions.store_frame(vid, 1.0, "scene", "test-model", unit_vec(4, 0))
    search.invalidate_region_cache()
    assert search.video_frame_region_matrix("scene", "test-model")[0].tolist() == [vid]
    if unlink_fails:
        original_unlink = Path.unlink

        def fail_unlink(path, *args, **kwargs):
            if path == app_db.TRANSCODE_DIR / f"{vid}.mp4":
                raise PermissionError("busy artifact")
            return original_unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(PermissionError, match="busy artifact"):
            video.purge_video_derived(vid)
    else:
        video.purge_video_derived(vid)
    assert not app_db.query("SELECT * FROM video_frame_regions WHERE video_id=?", (vid,))
    assert search.video_frame_region_matrix("scene", "test-model")[0].size == 0
    assert artifact_leases.manager.active_count(vid) == 0
