"""Shared lifecycle helpers for JobContext integration tests."""
from __future__ import annotations

import time

from app.infrastructure.jobs import JobRunner


def wait_until(predicate, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def job_state(db, job_id: int) -> str | None:
    rows = db.query("SELECT state FROM jobs WHERE id=?", (job_id,))
    return rows[0]["state"] if rows else None


def wait_state(db, job_id: int, expected: str, timeout: float = 4.0) -> bool:
    return wait_until(lambda: job_state(db, job_id) == expected, timeout=timeout)


def make_runner(
    db,
    kind: str,
    handler,
    *,
    lane: str = "test",
    max_parallel_jobs: int = 1,
) -> JobRunner:
    return JobRunner(
        {kind: handler},
        max_parallel_jobs=max_parallel_jobs,
        db_module=db,
        lane_for=lambda _kind: lane,
        error_formatter=str,
    )


def stop_runner(runner: JobRunner, reason: str = "test-shutdown", timeout: float = 3.0) -> None:
    runner.request_stop(reason)
    assert runner.join(timeout)
