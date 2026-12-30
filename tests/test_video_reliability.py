import threading
import time
import subprocess as py_subprocess
import sys
import json

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app import pose, search, video
from conftest import make_video, make_video_frame, unit_vec


class _BlockingStderr:
    def __init__(self, lines=()):
        self.lines = list(lines)
        self.started = threading.Event()
        self.released = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        self.started.set()
        yield from self.lines
        self.released.wait(3)

    def close(self):
        self.closed.set()
        self.released.set()


class _EofStderr:
    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        self.started.set()
        return iter(())

    def close(self):
        self.closed.set()


class _FakeFfmpegProcess:
    def __init__(self, lines=()):
        self.stderr = _BlockingStderr(lines)
        self.returncode = None
        self.killed = threading.Event()
        self.waited = threading.Event()

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed.set()
        self.returncode = -9
        self.stderr.released.set()

    def wait(self):
        self.waited.set()
        return self.returncode


class _EofLiveFfmpegProcess(_FakeFfmpegProcess):
    def __init__(self):
        self.stderr = _EofStderr()
        self.returncode = None
        self.killed = threading.Event()
        self.waited = threading.Event()

    def kill(self):
        self.killed.set()
        self.returncode = -9


class _ImmediateFfmpegProcess(_EofLiveFfmpegProcess):
    def __init__(self, returncode):
        super().__init__()
        self.returncode = returncode


class _ReaderErrorStderr(_EofStderr):
    def __iter__(self):
        self.started.set()
        raise RuntimeError("synthetic stderr reader failure")


class _ReaderErrorFfmpegProcess(_EofLiveFfmpegProcess):
    def __init__(self):
        self.stderr = _ReaderErrorStderr()
        self.returncode = None
        self.killed = threading.Event()
        self.waited = threading.Event()


class _AtomicContext:
    def __init__(self, cancel_event, shutdown_event, progress_cb):
        self.job_id = 7
        self._cancel_event = cancel_event
        self._shutdown_event = shutdown_event
        self._progress_cb = progress_cb

    def checkpoint(self):
        if self._cancel_event.is_set():
            raise video.jobs.JobCancelled(f"job {self.job_id} cancelled by user")
        if self._shutdown_event.is_set():
            raise video.jobs.JobShutdownRequested(
                f"job {self.job_id} interrupted by shutdown")

    def report_progress(self, progress):
        self._progress_cb(progress)


def _capture_error(errors, fn, *args):
    try:
        fn(*args)
    except BaseException as exc:
        errors.append(exc)


def _job_state(db, job_id):
    rows = db.query("SELECT state FROM jobs WHERE id=?", (job_id,))
    return rows[0]["state"] if rows else None


def _wait_until(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _make_video_runner(kind, db):
    return video.jobs.JobRunner(
        {kind: getattr(video, {
            "video_remux": "run_remux_job",
            "video_transcode": "run_transcode_job",
            "video_index": "run_video_index_job",
        }[kind])},
        max_parallel_jobs=1,
        db_module=db,
        lane_selector=lambda _kind: "video",
        error_formatter=str,
    )


def _insert_playback_video(db, tmp_path, name="source.mp4"):
    source = tmp_path / name
    source.write_bytes(b"source")
    video_id = make_video(db, str(source))
    db.execute(
        "UPDATE videos SET duration=?, play_status='remux', acodec='aac' WHERE id=?",
        (10.0, video_id),
    )
    return video_id


def _run_atomic_in_thread(monkeypatch, tmp_path, *, lines=(), cancel=False,
                          shutdown=False, progress_cb=lambda _item: None):
    from app import video

    proc = _FakeFfmpegProcess(lines)
    cancel_event = threading.Event()
    shutdown_event = threading.Event()
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", lambda *args, **kwargs: proc)
    out = tmp_path / "atomic.mp4"
    errors = []
    context = _AtomicContext(cancel_event, shutdown_event, progress_cb)

    def run():
        try:
            video._atomic_ffmpeg([], out, context, 10.0)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert proc.stderr.started.wait(2)
    if cancel:
        cancel_event.set()
    if shutdown:
        shutdown_event.set()
    return worker, proc, out, errors


def test_atomic_ffmpeg_shutdown_kills_quiet_child_and_joins_stderr(
        monkeypatch, tmp_path):
    from app import video

    worker, proc, out, errors = _run_atomic_in_thread(
        monkeypatch, tmp_path, shutdown=True)
    worker.join(2)

    assert not worker.is_alive()
    assert errors and isinstance(errors[0], video.jobs.JobShutdownRequested)
    assert proc.killed.is_set() and proc.waited.is_set()
    assert proc.stderr.closed.is_set()
    assert not out.exists()
    assert not out.with_suffix(".mp4.part").exists()


def test_atomic_ffmpeg_user_cancel_is_typed_and_callback_failure_cleans_child(
        monkeypatch, tmp_path):
    from app import video

    worker, proc, out, errors = _run_atomic_in_thread(
        monkeypatch, tmp_path, cancel=True)
    worker.join(2)
    assert not worker.is_alive()
    assert errors and isinstance(errors[0], video.jobs.JobCancelled)
    assert proc.killed.is_set() and proc.waited.is_set()
    assert not out.with_suffix(".mp4.part").exists()

    def fail_progress(_item):
        raise RuntimeError("progress callback failed")

    worker, proc, out, errors = _run_atomic_in_thread(
        monkeypatch, tmp_path, lines=("frame=1 time=00:00:01.00",),
        progress_cb=fail_progress)
    worker.join(2)
    assert not worker.is_alive()
    assert errors and isinstance(errors[0], RuntimeError)
    assert "progress callback failed" in str(errors[0])
    assert proc.killed.is_set() and proc.waited.is_set()
    assert not out.with_suffix(".mp4.part").exists()


def test_atomic_ffmpeg_reader_start_failure_still_cleans_child(
        monkeypatch, tmp_path):
    from app import video

    proc = _FakeFfmpegProcess()
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", lambda *args, **kwargs: proc)
    real_thread = threading.Thread

    class FailingReader(real_thread):
        def start(self):
            raise RuntimeError("synthetic reader start failure")

    monkeypatch.setattr(video.threading, "Thread", FailingReader)
    out = tmp_path / "reader-start.mp4"
    context = _AtomicContext(threading.Event(), threading.Event(), lambda _item: None)

    with pytest.raises(RuntimeError, match="synthetic reader start failure"):
        video._atomic_ffmpeg([], out, context, 10.0)

    assert proc.killed.is_set() and proc.waited.is_set()
    assert proc.stderr.closed.is_set()
    assert not out.with_suffix(".mp4.part").exists()


def test_atomic_ffmpeg_waits_for_live_child_after_stderr_eof(
        monkeypatch, tmp_path):
    """EOF on stderr is not process completion; shutdown must still kill it."""
    proc = _EofLiveFfmpegProcess()
    cancel_event = threading.Event()
    shutdown_event = threading.Event()
    context = _AtomicContext(cancel_event, shutdown_event, lambda _item: None)
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", lambda *args, **kwargs: proc)
    out = tmp_path / "eof-live.mp4"
    errors = []

    worker = threading.Thread(
        target=lambda: _capture_error(
            errors, video._atomic_ffmpeg, [], out, context, 10.0))
    worker.start()
    assert proc.stderr.started.wait(2)
    # The reader has reached EOF while the fake child is still live.
    worker.join(0.15)
    assert worker.is_alive()
    shutdown_event.set()
    worker.join(2)

    assert not worker.is_alive()
    assert errors and isinstance(errors[0], video.jobs.JobShutdownRequested)
    assert proc.killed.is_set() and proc.waited.is_set()
    assert proc.stderr.closed.is_set()
    assert not out.with_suffix(".mp4.part").exists()


def test_atomic_ffmpeg_reader_error_kills_live_child(
        monkeypatch, tmp_path):
    proc = _ReaderErrorFfmpegProcess()
    context = _AtomicContext(threading.Event(), threading.Event(), lambda _item: None)
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", lambda *args, **kwargs: proc)
    out = tmp_path / "reader-error.mp4"
    errors = []

    worker = threading.Thread(
        target=lambda: _capture_error(
            errors, video._atomic_ffmpeg, [], out, context, 10.0))
    worker.start()
    assert proc.stderr.started.wait(2)
    worker.join(2)

    assert not worker.is_alive()
    assert errors and "synthetic stderr reader failure" in str(errors[0])
    assert proc.killed.is_set() and proc.waited.is_set()
    assert proc.stderr.closed.is_set()
    assert not out.with_suffix(".mp4.part").exists()


def test_video_remux_context_runner_success_marks_ready(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path)
    calls = []

    def fake_popen(cmd, **_kwargs):
        part = Path(cmd[-1])
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"remuxed")
        proc = _ImmediateFfmpegProcess(0)
        calls.append(proc)
        return proc

    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(video.jobs, "is_cancelled",
                        lambda *_args: pytest.fail("default runner cancellation used"))
    monkeypatch.setattr(video.jobs, "is_shutdown_requested",
                        lambda *_args: pytest.fail("default runner shutdown used"))
    runner = _make_video_runner("video_remux", app_db)
    job_id = runner.enqueue("video_remux", {"video_id": video_id})
    runner.start()
    try:
        assert _wait_until(lambda: _job_state(app_db, job_id) == "done")
    finally:
        runner.request_stop("test-shutdown")
        assert runner.join(3)

    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "ready"
    assert Path(row["play_path"]).read_bytes() == b"remuxed"
    assert len(calls) == 1
    assert not Path(row["play_path"] + ".part").exists()


def test_video_remux_success_published_before_shutdown_stays_done(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path, "publish-before-stop.mp4")
    published = threading.Event()
    release_handler = threading.Event()

    def fake_popen(cmd, **_kwargs):
        part = Path(cmd[-1])
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"published")
        return _ImmediateFfmpegProcess(0)

    original_atomic = video._atomic_ffmpeg

    def pause_after_publication(cmd, out, context, duration):
        ok = original_atomic(cmd, out, context, duration)
        if ok:
            # _atomic_ffmpeg has already replaced .part with the final output.
            published.set()
            assert release_handler.wait(3)
        return ok

    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(video, "_atomic_ffmpeg", pause_after_publication)
    runner = _make_video_runner("video_remux", app_db)
    job_id = runner.enqueue("video_remux", {"video_id": video_id})
    runner.start()
    try:
        assert published.wait(2)
        runner.request_stop("shutdown")
        release_handler.set()
        assert runner.join(3)
    finally:
        release_handler.set()
        runner.request_stop("test-cleanup")
        assert runner.join(3)

    assert _job_state(app_db, job_id) == "done"
    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "ready"
    assert Path(row["play_path"]).read_bytes() == b"published"


def test_video_remux_context_runner_shutdown_requeues(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path)
    proc = _FakeFfmpegProcess()
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", lambda *args, **kwargs: proc)
    runner = _make_video_runner("video_remux", app_db)
    job_id = runner.enqueue("video_remux", {"video_id": video_id})
    runner.start()
    try:
        assert proc.stderr.started.wait(2)
        runner.request_stop("shutdown")
        assert runner.join(3)
    finally:
        runner.request_stop("test-cleanup")
        assert runner.join(3)

    assert _job_state(app_db, job_id) == "queued"
    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "remux"
    assert row["play_path"] is None
    assert proc.killed.is_set() and proc.waited.is_set()


def test_video_remux_context_runner_user_cancel_marks_cancelled(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path)
    proc = _FakeFfmpegProcess()
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", lambda *args, **kwargs: proc)
    runner = _make_video_runner("video_remux", app_db)
    job_id = runner.enqueue("video_remux", {"video_id": video_id})
    runner.start()
    try:
        assert proc.stderr.started.wait(2)
        assert runner.cancel(job_id)
        assert _wait_until(lambda: _job_state(app_db, job_id) == "cancelled")
    finally:
        runner.request_stop("test-shutdown")
        assert runner.join(3)

    assert proc.killed.is_set() and proc.waited.is_set()
    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "remux"
    assert row["play_path"] is None


def test_video_transcode_nvenc_falls_back_to_cpu(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path, "fallback.mp4")
    processes = []
    commands = []

    def fake_popen(cmd, **_kwargs):
        commands.append(cmd)
        process = _ImmediateFfmpegProcess(1 if "h264_nvenc" in cmd else 0)
        if process.returncode == 0:
            part = Path(cmd[-1])
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(b"cpu-encoded")
        processes.append(process)
        return process

    monkeypatch.setattr(video, "_has_nvenc", lambda: True)
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", fake_popen)
    runner = _make_video_runner("video_transcode", app_db)
    job_id = runner.enqueue("video_transcode", {"video_id": video_id})
    runner.start()
    try:
        assert _wait_until(lambda: _job_state(app_db, job_id) == "done")
    finally:
        runner.request_stop("test-shutdown")
        assert runner.join(3)

    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "ready"
    assert Path(row["play_path"]).read_bytes() == b"cpu-encoded"
    assert len(commands) == 2
    assert "h264_nvenc" in commands[0]
    assert "libx264" in commands[1]
    assert all(proc.waited.is_set() for proc in processes)


def test_video_transcode_nvenc_and_cpu_failure_is_failed(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path, "fallback-failure.mp4")
    processes = []
    commands = []

    def fake_popen(cmd, **_kwargs):
        commands.append(cmd)
        process = _ImmediateFfmpegProcess(1)
        processes.append(process)
        return process

    monkeypatch.setattr(video, "_has_nvenc", lambda: True)
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", fake_popen)
    runner = _make_video_runner("video_transcode", app_db)
    job_id = runner.enqueue("video_transcode", {"video_id": video_id})
    runner.start()
    try:
        assert _wait_until(lambda: _job_state(app_db, job_id) == "failed")
    finally:
        runner.request_stop("test-shutdown")
        assert runner.join(3)

    assert len(commands) == 2
    assert "h264_nvenc" in commands[0]
    assert "libx264" in commands[1]
    assert all(proc.waited.is_set() for proc in processes)
    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "remux"
    assert row["play_path"] is None
    assert not (app_db.TRANSCODE_DIR / f"{video_id}.mp4.part").exists()


def test_video_transcode_shutdown_before_cpu_fallback_requeues(
        app_db, monkeypatch, tmp_path):
    video_id = _insert_playback_video(app_db, tmp_path, "fallback-shutdown.mp4")
    first_done = threading.Event()
    release_first = threading.Event()
    commands = []

    def fake_popen(cmd, **_kwargs):
        commands.append(cmd)
        part = Path(cmd[-1])
        process = _ImmediateFfmpegProcess(1)
        # The first attempt fails. The wrapper below pauses before the handler
        # can perform its required checkpoint before retrying with CPU.
        if len(commands) > 1:
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(b"unexpected")
        return process

    original_atomic = video._atomic_ffmpeg

    def pause_after_first_failure(cmd, out, context, duration):
        result = original_atomic(cmd, out, context, duration)
        if len(commands) == 1:
            first_done.set()
            assert release_first.wait(3)
        return result

    monkeypatch.setattr(video, "_has_nvenc", lambda: True)
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "fake-ffmpeg")
    monkeypatch.setattr(video.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(video, "_atomic_ffmpeg", pause_after_first_failure)
    runner = _make_video_runner("video_transcode", app_db)
    job_id = runner.enqueue("video_transcode", {"video_id": video_id})
    runner.start()
    try:
        assert first_done.wait(2)
        runner.request_stop("shutdown")
        release_first.set()
        assert runner.join(3)
    finally:
        release_first.set()
        runner.request_stop("test-cleanup")
        assert runner.join(3)

    assert _job_state(app_db, job_id) == "queued"
    assert len(commands) == 1
    row = app_db.query(
        "SELECT play_status, play_path FROM videos WHERE id=?", (video_id,))[0]
    assert row["play_status"] == "remux"
    assert row["play_path"] is None


def test_video_handlers_are_explicit_context_registry_entries():
    import app.jobs as jobs

    jobs.bootstrap_handlers()
    specs = jobs._registry.snapshot()
    assert specs["video_remux"].style == "context"
    assert specs["video_transcode"].style == "context"
    assert specs["video_index"].style == "context"


def test_video_import_has_no_registry_or_worker_side_effects():
    root = Path(__file__).resolve().parents[1]
    result = py_subprocess.run(
        [sys.executable, "-c",
         "import app.jobs as j; import app.video; "
         "print(repr(j.registered_kinds())); "
         "print(len(j.runner().worker_threads))"],
        cwd=root, check=True, capture_output=True, text=True,
    )
    assert result.stdout.splitlines() == ["()", "0"]


def test_merge_hits_keeps_each_eligible_video_visible():
    vids = np.array([1, 1, 1, 2], dtype=np.int64)
    ts = np.array([1.0, 2.0, 3.0, 1.0])
    scores = np.array([0.99, 0.98, 0.97, 0.8])
    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=2, min_score=0.5)
    assert set(hits) == {1, 2}


def test_merge_hits_keeps_full_representative_timestamp_precision():
    hits = search._merge_hits(
        np.array([7], dtype=np.int64), np.array([1.234]), np.array([0.9]),
        gap=10, top_k=10, min_score=0.5)

    assert hits[7]["segments"][0]["rep_ts"] == 1.234


def test_video_status_explains_model_mismatch(app_db):
    video_id = make_video(app_db, "mismatch.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0), model="ViT-B-32")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0), model="dinov2-small")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0), model="dinov2-base")

    row = video.list_videos()[0]
    assert row["frame_count"] == 0
    assert row["all_frame_count"] == 1
    assert not row["searchable"]
    assert "其他模型" in row["search_issue"]


def test_list_videos_attaches_latest_job(app_db):
    # Regression: after the JobContext refactor the jobs facade lost _serialize,
    # causing /api/videos (Settings > Video index) to 500 whenever any video job existed.
    import json
    video_id = make_video(app_db, "with-job.mp4")
    job_id = app_db.execute(
        "INSERT INTO jobs(kind, payload, state, created_at, updated_at) VALUES (?,?,?,?,?)",
        ("video_index", json.dumps({"video_id": video_id}), "done", app_db.now(), app_db.now()))

    latest = video._latest_jobs_by_video()

    assert latest[video_id]["id"] == job_id
    assert latest[video_id]["kind"] == "video_index"


def test_search_warns_when_video_frames_use_other_model(app_db):
    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "mismatch-search.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0), model="ViT-B-32")
    search.invalidate_video_cache()

    result = search.search(media="video")
    assert result["items"] == []
    assert result["warnings"] and "SigLIP2-B16" in result["warnings"][0]


def test_current_model_sampled_frames_are_found_by_text_search(app_db, monkeypatch):
    """Regression for the UI saying frames exist while search returned no
    video: the searchable contract is current-model vectors, not any frame."""
    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "searchable.mp4")
    app_db.execute(
        "UPDATE videos SET play_status='transcode', vcodec='hevc', acodec='aac', "
        "width=1920, height=1080 WHERE id=?", (video_id,))
    make_video_frame(app_db, video_id, 2.0, unit_vec(4, 0), model="SigLIP2-B16")
    make_video_frame(app_db, video_id, 12.0, unit_vec(4, 1), model="SigLIP2-B16")
    monkeypatch.setattr(search.models, "embed_text",
                        lambda model, text: unit_vec(4, 0))
    search.invalidate_video_cache()

    result = search.search(q="matching scene", media="video", model="SigLIP2-B16")

    assert result["total"] == 1
    assert result["items"][0]["video_id"] == video_id
    assert result["items"][0]["segments"][0]["rep_ts"] == 2.0
    assert result["items"][0]["vcodec"] == "hevc"
    assert result["items"][0]["acodec"] == "aac"
    assert result["items"][0]["width"] == 1920


def test_sparse_extract_surfaces_ffmpeg_reason(monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(video, "config", lambda: {"sampling_strategy": "sparse_seek"})
    monkeypatch.setattr(video.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout=b"", stderr=b"decoder exploded"))
    with pytest.raises(RuntimeError, match="decoder exploded"):
        # extract_segment is a generator (frames cannot be collected into a list at
        # native resolution), so ffmpeg errors surface only once iteration begins.
        list(video.extract_segment("bad.mp4", 0, 1, 1, 256))


def test_video_model_load_failure_is_visible(app_db, tmp_path, monkeypatch):
    media = tmp_path / "model-fail.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 1.0))
    def fail_load(*_args, **_kwargs):
        raise RuntimeError("weights unavailable")

    monkeypatch.setattr(video.models, "load_with_progress", fail_load)

    with pytest.raises(RuntimeError, match="模型 SigLIP2-B16 載入失敗"):
        video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))

    artifact = app_db.query(
        "SELECT state, error FROM artifact_status WHERE entity_type='video' "
        "AND entity_id=? AND artifact='frames' AND model='SigLIP2-B16'", (video_id,))[0]
    assert artifact["state"] == "failed"
    assert "weights unavailable" in artifact["error"]


def test_zero_frame_video_job_is_failed_not_indexed(app_db, tmp_path, monkeypatch):
    media = tmp_path / "empty.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 1.0))
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: [])
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})

    with pytest.raises(RuntimeError, match="沒有產生任何可搜尋影格"):
        video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))

    row = app_db.query("SELECT indexed_at FROM videos WHERE id=?", (video_id,))[0]
    assert row["indexed_at"] is None
    artifact = app_db.query(
        "SELECT state, error FROM artifact_status WHERE entity_type='video' "
        "AND entity_id=? AND artifact='frames' AND model='SigLIP2-B16'", (video_id,))[0]
    assert artifact["state"] == "failed" and "沒有產生" in artifact["error"]


def test_successful_video_job_records_searchable_model(app_db, tmp_path, monkeypatch):
    media = tmp_path / "ok.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 1.0))
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: [
        (0.2, Image.new("RGB", (32, 32), "white"))])
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack([
        unit_vec(4, 0) for _ in images]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})

    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))

    row = video.list_videos()[0]
    assert row["searchable"] and row["frame_count"] == 1
    assert row["artifact"]["state"] == "ready"


def test_adaptive_plan_drives_native_extraction_and_records_provenance(
        app_db, tmp_path, monkeypatch):
    media = tmp_path / "adaptive.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))
    detail = {"sampler": "adaptive_probe", "sampler_version": 1,
              "probe_count": 5, "selected_count": 1}
    monkeypatch.setattr(video, "adaptive_sampling_plan",
                        lambda *a, **k: ([7.5], detail))
    monkeypatch.setattr(video, "_extract_times_sparse", lambda *a, **k: [
        (7.5, Image.new("RGB", (32, 32), "white"))])
    monkeypatch.setattr(video, "extract_segment",
                        lambda *a, **k: pytest.fail("fixed grid should not run"))
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack([
        unit_vec(4, 0) for _ in images]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "adaptive_probe"})

    video.run_video_index_job(_video_context(
        1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"},
        lambda _p: None))

    rows = app_db.query(
        "SELECT ts FROM video_frames WHERE video_id=? AND model='SigLIP2-B16'",
        (video_id,))
    artifact = app_db.query(
        "SELECT detail FROM artifact_status WHERE entity_type='video' AND entity_id=? "
        "AND artifact='frames' AND model='SigLIP2-B16'", (video_id,))[0]
    assert [row["ts"] for row in rows] == [7.5]
    assert json.loads(artifact["detail"])["sampling"] == detail


def test_adaptive_probe_failure_falls_back_to_fixed_sparse_sampling(
        app_db, tmp_path, monkeypatch):
    media = tmp_path / "adaptive-fallback.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))
    monkeypatch.setattr(video, "adaptive_sampling_plan",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("probe failed")))
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: [
        (1.0, Image.new("RGB", (32, 32), "white"))])
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack([
        unit_vec(4, 0) for _ in images]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "adaptive_probe"})

    video.run_video_index_job(_video_context(
        1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"},
        lambda _p: None))

    artifact = app_db.query(
        "SELECT detail FROM artifact_status WHERE entity_type='video' AND entity_id=? "
        "AND artifact='frames' AND model='SigLIP2-B16'", (video_id,))[0]
    sampling = json.loads(artifact["detail"])["sampling"]
    assert sampling["sampler"] == "sparse_seek"
    assert "probe failed" in sampling["adaptive_fallback"]


def test_short_static_video_keeps_three_searchable_frames(app_db, tmp_path, monkeypatch):
    """The short-video floor survives embedding de-duplication."""
    media = tmp_path / "static-short.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 6.0))
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: [
        (0.2, Image.new("RGB", (32, 32), "white")),
        (2.2, Image.new("RGB", (32, 32), "white")),
        (4.2, Image.new("RGB", (32, 32), "white")),
    ])
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack([
        unit_vec(4, 0) for _ in images]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})

    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))

    count = app_db.query(
        "SELECT COUNT(*) c FROM video_frames WHERE video_id=? AND model=?",
        (video_id, "SigLIP2-B16"))[0]["c"]
    assert count == 3


def _fake_pose_instance():
    desc2d = np.zeros((pose.N_BONES, 2), dtype=np.float32)
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    return {
        "person_idx": 0, "bbox": [0.1, 0.2, 0.8, 0.9],
        "orientation": "front",
        "orientation_confidence": 0.9, "orientation_reason": "test",
        "head_facing": "toward", "head_facing_confidence": 0.8,
        "kp2d": np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32),
        "desc2d": desc2d, "desc2d_mirror": desc2d.copy(),
        "conf2d": conf.copy(), "quality2d": 0.7,
    }


def test_video_pose_frame_persistence_is_idempotent(app_db, monkeypatch):
    video_id = make_video(app_db, "pose.mp4")
    monkeypatch.setattr(pose, "detect_image", lambda *args, **kwargs: [_fake_pose_instance()])

    assert pose.index_video_frame(video_id, 1.25, Image.new("RGB", (32, 32))) == 1
    assert pose.index_video_frame(video_id, 1.25, Image.new("RGB", (32, 32))) == 1

    rows = app_db.query(
        "SELECT person_idx, bbox, quality2d, orientation, head_facing "
        "FROM video_pose_instances WHERE video_id=? AND ts=?", (video_id, 1.25))
    assert len(rows) == 1
    assert dict(rows[0]) == {
        "person_idx": 0, "bbox": "[0.1, 0.2, 0.8, 0.9]",
        "quality2d": 0.7, "orientation": "front", "head_facing": "toward"}
    assert app_db.query(
        "SELECT 1 FROM video_pose_scans WHERE video_id=? AND ts=?", (video_id, 1.25))


def test_pose_job_backfills_existing_sampled_video_frame(app_db, tmp_path, monkeypatch):
    media = tmp_path / "existing.mp4"
    media.write_bytes(b"placeholder")
    video_id = make_video(app_db, str(media))
    make_video_frame(app_db, video_id, 2.0, unit_vec(4, 0))
    app_db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), "white").save(
        app_db.VIDEO_THUMB_DIR / f"{video_id}_2000.jpg")
    monkeypatch.setattr(pose, "detect_image", lambda *args, **kwargs: [_fake_pose_instance()])

    pose.run_pose_index_job(_video_context(1, {}, lambda progress: None))

    assert app_db.query(
        "SELECT 1 FROM video_pose_instances WHERE video_id=? AND ts=2.0", (video_id,))
    assert video.list_videos()[0]["pose_frames"] == 1


def test_purge_video_derived_removes_pose_rows_and_scan(app_db, monkeypatch):
    video_id = make_video(app_db, "purge-pose.mp4")
    monkeypatch.setattr(pose, "detect_image", lambda *args, **kwargs: [_fake_pose_instance()])
    pose.index_video_frame(video_id, 3.0, Image.new("RGB", (32, 32)))

    video.purge_video_derived(video_id)

    assert not app_db.query(
        "SELECT 1 FROM video_pose_instances WHERE video_id=?", (video_id,))
    assert not app_db.query(
        "SELECT 1 FROM video_pose_scans WHERE video_id=?", (video_id,))


def _video_context(job_id, payload, progress_cb):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, payload=payload,
                           report_progress=progress_cb, checkpoint=lambda: None)


@pytest.mark.parametrize("stop,expected", [("shutdown", "queued"), ("cancel", "cancelled")])
def test_video_index_stops_inside_segment_with_own_context(
        app_db, monkeypatch, tmp_path, stop, expected):
    video_id = _insert_playback_video(app_db, tmp_path)
    entered, release = threading.Event(), threading.Event()

    def frames(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        yield 0.2, Image.new("RGB", (32, 32))

    monkeypatch.setattr(video, "extract_segment", frames)
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video.visual_model, "active_key", lambda: None)
    monkeypatch.setattr(video.models, "embed_images",
                        lambda *a: pytest.fail("inference started after stop"))
    monkeypatch.setattr(video.jobs, "is_cancelled",
                        lambda *a: pytest.fail("default runner used"))
    runner = _make_video_runner("video_index", app_db)
    job_id = runner.enqueue("video_index", {"video_id": video_id})
    runner.start()
    try:
        assert entered.wait(4)
        if stop == "shutdown":
            runner.request_stop("shutdown")
        else:
            runner.cancel(job_id)
        release.set()
        assert _wait_until(lambda: _job_state(app_db, job_id) == expected)
    finally:
        release.set()
        runner.request_stop("shutdown")
        assert runner.join(5)
    assert not app_db.query("SELECT * FROM video_frames WHERE video_id=?", (video_id,))
