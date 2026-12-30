"""Lifecycle and video-lease contracts for pose and face indexing jobs."""

from __future__ import annotations

import json
import threading
import time

import pytest
from PIL import Image

from app import face, pose, video
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from tests.conftest import make_image, make_video, make_video_frame, unit_vec
from tests.job_context_helpers import (
    job_state as _state,
    make_runner,
    stop_runner as _stop,
    wait_until as _wait_until,
)


def _runner(db, kind: str, handler):
    return make_runner(db, kind, handler, lane="recognition-test")


def _seed_photo(db, tmp_path, name: str) -> int:
    path = tmp_path / name
    Image.new("RGB", (32, 32), "white").save(path)
    return make_image(db, str(path), unit_vec(4, 0))


def _seed_video_frame(db, tmp_path, name: str = "clip.mp4", ts: float = 2.0):
    source = tmp_path / name
    source.write_bytes(b"fake-video")
    video_id = make_video(db, str(source))
    make_video_frame(db, video_id, ts, unit_vec(4, 0))
    db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), "white").save(
        db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg")
    return video_id, ts


def _wait_for_writer_waiters(manager: ArtifactLeaseManager, video_id: int,
                             count: int, timeout: float = 4.0) -> bool:
    """Wait until the test's two writers are ordered in the lease queue."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with manager._condition:  # deterministic ordering for this acceptance test
            state = manager._videos.get(video_id)
            if state is not None and len(state.writer_waiters) >= count:
                return True
        time.sleep(0.01)
    with manager._condition:
        state = manager._videos.get(video_id)
        return state is not None and len(state.writer_waiters) >= count


@pytest.mark.parametrize("kind", ["pose_index", "face_index"])
@pytest.mark.parametrize(
    "interrupt,expected", [("shutdown", "queued"), ("cancel", "cancelled")])
def test_pose_and_face_handlers_use_runner_context_for_interrupts(
        app_db, tmp_path, monkeypatch, kind, interrupt, expected):
    """A real worker maps typed context checkpoints to the durable state."""
    _seed_photo(app_db, tmp_path, f"{kind}-{interrupt}.jpg")
    entered = threading.Event()
    release = threading.Event()

    if kind == "pose_index":
        def fake_detect(_image, _progress_cb=None):
            entered.set()
            assert release.wait(4)
            return []

        monkeypatch.setattr(pose.visual_model, "active_key", lambda: None)
        monkeypatch.setattr(pose, "detect_image", fake_detect)
        monkeypatch.setattr(pose.jobs, "is_cancelled",
                            lambda *_args: pytest.fail("default runner used"))
        handler = pose.run_pose_index_job
    else:
        face.set_enabled(True)

        def fake_load(_progress_cb=None):
            return object(), object()

        def fake_detect(_image):
            entered.set()
            assert release.wait(4)
            return []

        monkeypatch.setattr(face, "_load_sessions", fake_load)
        monkeypatch.setattr(face, "detect_and_embed", fake_detect)
        monkeypatch.setattr(face.jobs, "is_cancelled",
                            lambda *_args: pytest.fail("default runner used"))
        handler = face.run_index_job

    runner = _runner(app_db, kind, handler)
    job_id = runner.enqueue(kind)
    runner.start()
    try:
        assert entered.wait(3)
        if interrupt == "shutdown":
            runner.request_stop("test-shutdown")
        else:
            assert runner.cancel(job_id)
        release.set()
        assert _wait_until(lambda: _state(app_db, job_id) == expected)
    finally:
        release.set()
        _stop(runner)


@pytest.mark.parametrize("kind", ["pose_index", "face_index"])
def test_video_candidate_is_revalidated_after_purge_while_waiting_for_lease(
        app_db, tmp_path, monkeypatch, kind):
    """A snapshot taken before purge cannot recreate deleted derived rows."""
    video_id, ts = _seed_video_frame(app_db, tmp_path, f"{kind}-purge.mp4")
    manager = ArtifactLeaseManager()
    monkeypatch.setattr(artifact_leases, "manager", manager)
    held = manager.acquire_video_write(video_id)
    purge_done = threading.Event()
    purge_errors: list[BaseException] = []

    def purge() -> None:
        try:
            video.purge_video_derived(video_id)
        except BaseException as exc:
            purge_errors.append(exc)
        finally:
            app_db.close_current_thread()
            purge_done.set()

    purge_thread = threading.Thread(target=purge, name="purge-before-index")
    purge_thread.start()
    try:
        assert _wait_for_writer_waiters(manager, video_id, 1)

        if kind == "pose_index":
            monkeypatch.setattr(pose.visual_model, "active_key", lambda: None)
            monkeypatch.setattr(
                pose, "detect_image",
                lambda *_args, **_kwargs: pytest.fail("stale pose was inferred"),
            )
            handler = pose.run_pose_index_job
        else:
            face.set_enabled(True)
            monkeypatch.setattr(face, "_load_sessions",
                                lambda _progress_cb=None: (object(), object()))
            monkeypatch.setattr(
                face, "detect_and_embed",
                lambda *_args: pytest.fail("stale face was inferred"),
            )
            handler = face.run_index_job

        runner = _runner(app_db, kind, handler)
        job_id = runner.enqueue(kind)
        runner.start()
        try:
            # The purge is first in FIFO order; the indexer must wait behind it
            # before it can re-read the frame candidate.
            assert _wait_for_writer_waiters(manager, video_id, 2)
            held.release()
            assert purge_done.wait(3)
            assert not purge_errors, repr(purge_errors)
            assert _wait_until(lambda: _state(app_db, job_id) == "done")
        finally:
            held.release()
            _stop(runner)
    finally:
        held.release()
        purge_thread.join(3)
        assert not purge_thread.is_alive()
        assert not purge_errors, repr(purge_errors)

    assert _state(app_db, job_id) == "done"
    assert app_db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=?",
                        (video_id, ts)) == []
    assert app_db.query("SELECT 1 FROM video_pose_instances WHERE video_id=?",
                        (video_id,)) == []
    assert app_db.query("SELECT 1 FROM video_pose_scans WHERE video_id=?",
                        (video_id,)) == []
    assert app_db.query("SELECT 1 FROM video_faces WHERE video_id=?",
                        (video_id,)) == []
    assert app_db.query("SELECT 1 FROM video_face_scans WHERE video_id=?",
                        (video_id,)) == []


@pytest.mark.parametrize("kind", ["pose_index", "face_index"])
def test_video_lease_releases_after_inference_failure(
        app_db, tmp_path, monkeypatch, kind):
    """A recoverable model error cannot strand the per-video writer lease."""
    video_id, ts = _seed_video_frame(app_db, tmp_path, f"{kind}-failure.mp4")
    manager = ArtifactLeaseManager()
    monkeypatch.setattr(artifact_leases, "manager", manager)

    if kind == "pose_index":
        monkeypatch.setattr(pose.visual_model, "active_key", lambda: None)
        monkeypatch.setattr(
            pose, "detect_image",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("synthetic pose inference failure")),
        )
        handler = pose.run_pose_index_job
        marker = "synthetic pose inference failure"
    else:
        face.set_enabled(True)
        monkeypatch.setattr(face, "_load_sessions",
                            lambda _progress_cb=None: (object(), object()))
        monkeypatch.setattr(
            face, "detect_and_embed",
            lambda *_args: (_ for _ in ()).throw(
                RuntimeError("synthetic face inference failure")),
        )
        handler = face.run_index_job
        marker = "synthetic face inference failure"

    runner = _runner(app_db, kind, handler)
    job_id = runner.enqueue(kind)
    runner.start()
    try:
        assert _wait_until(lambda: _state(app_db, job_id) == "done")
    finally:
        _stop(runner)

    assert manager.active_count(video_id) == 0
    with manager.acquire_video_write(video_id, timeout=0.5):
        pass
    progress = app_db.query("SELECT progress FROM jobs WHERE id=?", (job_id,))[0]
    assert marker in json.loads(progress["progress"])["errors"][0]
    assert app_db.query(
        "SELECT 1 FROM video_pose_instances WHERE video_id=? AND ts=?",
        (video_id, ts)) == []
    assert app_db.query(
        "SELECT 1 FROM video_faces WHERE video_id=? AND ts=?",
        (video_id, ts)) == []
