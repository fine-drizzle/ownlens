"""Regression coverage for the final explicit JobContext bootstrap entries."""

from __future__ import annotations

import inspect
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app import jobs, nudenet_index, video
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from tests.job_context_helpers import make_runner, stop_runner as _stop, wait_state as _wait_state


def _add_video_pose(db, video_id: int, ts: float = 1.0) -> int:
    desc = np.zeros((14, 2), dtype=np.float32)
    return db.execute(
        "INSERT INTO video_pose_instances "
        "(video_id,ts,person_idx,bbox,kp2d,desc2d,desc2d_mirror,conf2d,quality2d) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (video_id, ts, 0, json.dumps([0.1, 0.1, 0.9, 0.9]),
         np.zeros((17, 3), dtype=np.float32).tobytes(), desc.tobytes(),
         desc.tobytes(), np.ones(14, dtype=np.float32).tobytes(), 0.9),
    )


def _context(payload=None, progress=None, checkpoint=None):
    return SimpleNamespace(
        job_id=1,
        payload=payload or {},
        report_progress=progress or (lambda _value: None),
        checkpoint=checkpoint or (lambda: None),
    )


def test_every_bootstrap_handler_is_one_context_callable():
    jobs.bootstrap_handlers()
    specs = jobs._registry.snapshot()
    assert set(specs) == jobs.EXPECTED_HANDLER_KINDS
    # 22 since schema 25 removed caption_index along with the caption feature;
    # 23 with ocr_index (image text); 24 with moment_sync (moment bookmarks);
    # 20 once the four Sapiens2 debug-page jobs were removed.
    assert len(specs) == 20
    for kind, spec in specs.items():
        assert spec.style == "context", kind
        assert tuple(inspect.signature(spec.fn).parameters) == ("context",), kind


@pytest.mark.parametrize(("stop", "expected"), [
    ("shutdown", "queued"),
    ("cancel", "cancelled"),
])
def test_nudenet_video_lease_wait_is_interruptible(
        app_db, tmp_path, monkeypatch, stop, expected):
    video_id = app_db.execute(
        "INSERT INTO videos(path, missing) VALUES (?,0)",
        (str(tmp_path / "source.mp4"),),
    )
    _add_video_pose(app_db, video_id)
    monkeypatch.setattr(artifact_leases, "manager", ArtifactLeaseManager())
    monkeypatch.setattr(nudenet_index.nudenet, "is_downloaded", lambda: True)
    monkeypatch.setattr(nudenet_index.nudenet, "load", lambda: None)
    monkeypatch.setattr(nudenet_index.nudenet, "provider", lambda: "fake")
    monkeypatch.setattr(video, "config", lambda: {"frame_max_side": 64})
    extracted = []
    monkeypatch.setattr(
        video, "extract_frame_at",
        lambda *args: extracted.append(args) or pytest.fail("decode entered while lease was blocked"),
    )

    reader = artifact_leases.read(video_id)
    write_called = threading.Event()
    original_write = artifact_leases.write

    def observed_write(*args, **kwargs):
        write_called.set()
        return original_write(*args, **kwargs)

    monkeypatch.setattr(artifact_leases, "write", observed_write)
    runner = make_runner(app_db, "nudenet_index", nudenet_index.run_index_job, lane="nudenet-test")
    job_id = runner.enqueue("nudenet_index", {"frames": True})
    runner.start()
    try:
        assert _wait_state(app_db, job_id, "running")
        assert write_called.wait(3)
        if stop == "shutdown":
            runner.request_stop("shutdown")
        else:
            assert runner.cancel(job_id)
        assert _wait_state(app_db, job_id, expected)
        assert not extracted
        assert not app_db.query(
            "SELECT 1 FROM video_axis_scans WHERE video_id=? AND ts=?",
            (video_id, 1.0),
        )
    finally:
        reader.release()
        _stop(runner)


def test_nudenet_revalidates_video_candidate_after_lease_wait(
        app_db, tmp_path, monkeypatch):
    video_id = app_db.execute(
        "INSERT INTO videos(path, missing) VALUES (?,0)",
        (str(tmp_path / "source.mp4"),),
    )
    pose_id = _add_video_pose(app_db, video_id)
    monkeypatch.setattr(artifact_leases, "manager", ArtifactLeaseManager())
    monkeypatch.setattr(nudenet_index.nudenet, "is_downloaded", lambda: True)
    monkeypatch.setattr(nudenet_index.nudenet, "load", lambda: None)
    monkeypatch.setattr(nudenet_index.nudenet, "provider", lambda: "fake")
    monkeypatch.setattr(video, "config", lambda: {"frame_max_side": 64})
    extracted = []
    monkeypatch.setattr(video, "extract_frame_at", lambda *args: extracted.append(args))
    progress = []
    reader = artifact_leases.read(video_id)
    write_called = threading.Event()
    original_write = artifact_leases.write

    def observed_write(*args, **kwargs):
        write_called.set()
        return original_write(*args, **kwargs)

    monkeypatch.setattr(artifact_leases, "write", observed_write)
    context = _context(progress=progress.append)
    errors = []

    def invoke():
        try:
            nudenet_index.run_index_job(context)
        except BaseException as exc:  # pragma: no cover - assertion below reports it
            errors.append(exc)
        finally:
            app_db.close_current_thread()

    worker = threading.Thread(
        target=invoke, daemon=True)
    worker.start()
    try:
        assert write_called.wait(3)
        app_db.execute("DELETE FROM video_pose_instances WHERE id=?", (pose_id,))
        reader.release()
        worker.join(3)
        assert not worker.is_alive()
        assert not errors
        assert not extracted
        assert not app_db.query(
            "SELECT 1 FROM video_axis_scans WHERE video_id=? AND ts=?",
            (video_id, 1.0),
        )
        assert progress and progress[-1]["phase"] == "done"
        assert progress[-1]["stale_frames"] == 1
    finally:
        reader.release()
        if worker.is_alive():
            worker.join(3)
