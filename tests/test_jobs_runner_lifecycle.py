"""Real-thread lifecycle contracts for the P3 JobRunner slice."""

from __future__ import annotations

import json
import asyncio
import sqlite3
import threading
import time
from datetime import datetime, timezone

import pytest

from app.infrastructure.jobs import JobRunner, JobShutdownRequested


TEST_LANES = {
    "scan_index": "library",
    "backfill_model": "library",
    "video_index": "video",
}


def make_runner(db, handlers, *, max_parallel_jobs=3):
    return JobRunner(
        handlers,
        max_parallel_jobs=max_parallel_jobs,
        db_module=db,
        lane_for=lambda kind: TEST_LANES.get(kind, "general"),
        error_formatter=str,
    )


class ThreadDb:
    """Small real SQLite module double that records thread-owned closes."""

    def __init__(self, path):
        self.path = path
        self.local = threading.local()
        self.opened: list[int] = []
        self.closed: list[int] = []
        self._lock = threading.Lock()
        self.fail_recovery = False
        self.claim_enter: threading.Event | None = None
        self.claim_release: threading.Event | None = None
        conn = sqlite3.connect(path)
        conn.executescript(
            """
            CREATE TABLE jobs (
                id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL,
                state TEXT NOT NULL,
                progress TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
        conn.close()

    def _conn(self):
        conn = getattr(self.local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=5)
            conn.row_factory = sqlite3.Row
            self.local.conn = conn
            with self._lock:
                self.opened.append(threading.get_ident())
        return conn

    def now(self):
        return datetime.now(timezone.utc).isoformat()

    def execute(self, sql, args=()):
        if self.fail_recovery and "state='queued'" in sql and "state='running'" in sql:
            raise RuntimeError("synthetic recovery failure")
        conn = self._conn()
        cur = conn.execute(sql, args)
        conn.commit()
        return int(cur.lastrowid or 0)

    def execute_rowcount(self, sql, args=()):
        if "state='running'" in sql and self.claim_enter is not None:
            self.claim_enter.set()
            assert self.claim_release is not None
            self.claim_release.wait(3)
        conn = self._conn()
        cur = conn.execute(sql, args)
        conn.commit()
        return int(cur.rowcount)

    def query(self, sql, args=()):
        return self._conn().execute(sql, args).fetchall()

    def close_current_thread(self):
        conn = getattr(self.local, "conn", None)
        if conn is not None:
            conn.close()
            self.local.conn = None
            with self._lock:
                self.closed.append(threading.get_ident())

    def insert(self, kind, *, state="queued", payload=None):
        now = self.now()
        return self.execute(
            "INSERT INTO jobs(kind,payload,state,progress,error,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (kind, json.dumps(payload or {}), state, "{}", None, now, now),
        )


def wait_until(predicate, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def state(db, job_id):
    row = db.query("SELECT state FROM jobs WHERE id=?", (job_id,))
    return row[0]["state"] if row else None


def stop(runner):
    runner.request_stop("test-shutdown")
    assert runner.join(3)


def test_same_lane_order_cross_lane_parallelism_and_global_cap(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    lock = threading.Lock()
    active = 0
    max_active = 0
    starts = []
    two_active = threading.Event()
    start_gate = threading.Event()

    def make_handler(label):
        def handler(ctx):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                starts.append(label)
                if active >= 2:
                    two_active.set()
            # Keep the first two independent lanes occupied together so this
            # assertion measures the real global cap rather than scheduling
            # luck on a busy CI host.
            start_gate.wait(2)
            ctx.report_progress({"label": label})
            ctx.checkpoint()
            with lock:
                active -= 1

        return handler

    runner = make_runner(
        db,
        {
            "scan_index": make_handler("first-library"),
            "backfill_model": make_handler("second-library"),
            "video_index": make_handler("video"),
        },
        max_parallel_jobs=2,
    )
    ids = [
        db.insert("scan_index"),
        db.insert("backfill_model"),
        db.insert("video_index"),
    ]
    runner.start()
    assert two_active.wait(2)
    start_gate.set()
    assert wait_until(lambda: all(state(db, job_id) == "done" for job_id in ids))
    stop(runner)

    assert starts.index("first-library") < starts.index("second-library")
    assert max_active <= 2
    assert max_active == 2  # independent lanes overlap under the global cap
    assert db.closed
    assert set(db.closed).issubset(set(db.opened))


def test_shutdown_interrupts_slot_wait_and_requeues_typed_checkpoint(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    held = threading.Event()
    called = threading.Event()

    def long_handler(ctx):
        held.set()
        while True:
            time.sleep(0.01)
            ctx.checkpoint()

    def second_handler(_ctx):
        called.set()

    runner = make_runner(
        db,
        {"scan_index": long_handler, "video_index": second_handler},
        max_parallel_jobs=1,
    )
    first = db.insert("scan_index")
    runner.start()
    assert held.wait(2)
    second = db.insert("video_index")
    runner.wake()
    runner.request_stop("shutdown")
    assert runner.join(2)

    assert state(db, first) == "queued"
    assert state(db, second) == "queued"
    assert not called.is_set()
    assert db.closed


def test_user_cancel_is_separate_from_shutdown_and_recovery(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    running = threading.Event()

    def cancellable(ctx):
        running.set()
        while True:
            time.sleep(0.01)
            ctx.checkpoint()

    runner = make_runner(db, {"scan_index": cancellable})
    job_id = db.insert("scan_index", state="running")
    runner.start()
    assert running.wait(2)
    assert runner.cancel(job_id)
    assert wait_until(lambda: state(db, job_id) == "cancelled")
    assert not runner.is_cancelled(job_id)
    stop(runner)


def test_registry_freeze_unknown_kind_failure_and_transaction_lane_discovery(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    seen = []

    def handler(ctx):
        seen.append(ctx.payload["value"])

    runner = make_runner(db, {"video_index": handler})
    recovered = db.insert("video_index", state="running", payload={"value": 3})
    unknown = db.insert("missing_kind")
    runner.start()
    assert wait_until(lambda: state(db, recovered) == "done")
    assert wait_until(lambda: state(db, unknown) == "failed")
    assert seen == [3]
    with pytest.raises(RuntimeError, match="cannot register"):
        runner.register("late", lambda _ctx: None)
    stop(runner)

    # A transaction can commit a new lane after the runner started. Re-running
    # explicit bootstrap must rediscover it without starting a second runner.
    conn = db._conn()
    conn.execute("BEGIN")
    queued = runner.enqueue("video_index", {"value": 9}, transaction=conn)
    conn.commit()
    runner.start()
    assert wait_until(lambda: state(db, queued) == "done")
    assert seen == [3, 9]
    stop(runner)


def test_start_failure_rolls_back_runner_state_and_enqueue_does_not_restart(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    runner = make_runner(db, {"scan_index": lambda _ctx: None})
    db.fail_recovery = True
    with pytest.raises(RuntimeError, match="synthetic recovery failure"):
        runner.start()
    assert not runner.started
    assert runner.active_worker_count == 0

    db.fail_recovery = False
    job_id = db.insert("scan_index")
    runner.start()
    assert wait_until(lambda: state(db, job_id) == "done")
    stop(runner)

    queued = runner.enqueue("scan_index")
    assert state(db, queued) == "queued"
    assert not runner.started


def test_thread_start_failure_preserves_original_error_and_allows_retry(tmp_path, monkeypatch):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    runner = make_runner(db, {"scan_index": lambda _ctx: None})
    db.insert("scan_index")
    original_start = threading.Thread.start
    failed = {"once": True}

    def fail_once(thread):
        if failed["once"]:
            failed["once"] = False
            raise RuntimeError("synthetic thread start failure")
        return original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_once)
    with pytest.raises(RuntimeError, match="synthetic thread start failure"):
        runner.start()
    assert not runner.started
    assert runner.active_worker_count == 0

    monkeypatch.setattr(threading.Thread, "start", original_start)
    runner.start()
    assert wait_until(lambda: state(db, 1) == "done")
    stop(runner)


def test_queued_cancel_losing_claim_is_rechecked_as_running(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    entered = threading.Event()
    release = threading.Event()
    called = threading.Event()
    db.claim_enter = entered
    db.claim_release = release

    def handler(_ctx):
        called.set()

    runner = make_runner(db, {"scan_index": handler})
    job_id = db.insert("scan_index")
    runner.start()
    assert entered.wait(2)
    # The claim SQL is paused before execution, so cancellation updates the
    # queued row and the eventual conditional claim returns zero.
    assert runner.cancel(job_id)
    release.set()
    assert wait_until(lambda: state(db, job_id) == "cancelled")
    assert not called.is_set()
    stop(runner)


def test_failure_during_shutdown_stays_failed_and_normal_completion_stays_done(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    failing_started = threading.Event()
    fail_release = threading.Event()
    completed_started = threading.Event()
    complete_release = threading.Event()

    def failing(_ctx):
        failing_started.set()
        fail_release.wait(2)
        raise RuntimeError("real handler failure")

    def completing(_ctx):
        completed_started.set()
        complete_release.wait(2)

    runner = make_runner(
        db,
        {"scan_index": failing, "video_index": completing},
        max_parallel_jobs=2,
    )
    failed_id = db.insert("scan_index")
    done_id = db.insert("video_index")
    runner.start()
    assert failing_started.wait(2)
    assert completed_started.wait(2)
    runner.request_stop("shutdown")
    fail_release.set()
    complete_release.set()
    assert runner.join(2)
    assert state(db, failed_id) == "failed"
    assert state(db, done_id) == "done"


def test_join_timeout_keeps_writer_lock_until_worker_join(tmp_path):
    from app.infrastructure.runtime import LibraryLockBusy, LibraryProcessLock

    db = ThreadDb(tmp_path / "jobs.sqlite3")
    entered = threading.Event()
    release = threading.Event()

    def handler(ctx):
        entered.set()
        release.wait(2)
        ctx.checkpoint()

    runner = make_runner(db, {"scan_index": handler})
    runner_id = db.insert("scan_index")
    runner.start()
    assert entered.wait(2)
    lock = LibraryProcessLock(tmp_path / "library.lock")
    lock.acquire()
    runner.request_stop("shutdown")
    assert not runner.join(0.01)
    # The lifecycle must keep this handle until the worker is joined. A
    # second acquisition in this process is rejected by the lock primitive.
    with pytest.raises(LibraryLockBusy):
        LibraryProcessLock(tmp_path / "library.lock").acquire()
    release.set()
    assert runner.join(2)
    lock.release()
    assert state(db, runner_id) == "queued"


def test_model_progress_watcher_closes_its_own_thread_connection(app_db, monkeypatch):
    from app import models

    caller = threading.get_ident()
    watcher_threads = []
    original_close = models.db.close_current_thread
    load_entered = threading.Event()
    release_load = threading.Event()
    callback_started = threading.Event()
    release_callback = threading.Event()
    load_done = threading.Event()
    watcher_id = []

    def close_current_thread():
        if threading.get_ident() != caller:
            watcher_threads.append(threading.get_ident())
        original_close()

    def fake_load(_key):
        load_entered.set()
        assert release_load.wait(3)
        return {"model": "fake"}

    monkeypatch.setattr(models, "_loaded", {})
    monkeypatch.setattr(models, "_load", fake_load)
    monkeypatch.setattr(models.db, "close_current_thread", close_current_thread)

    def progress(_item):
        if not watcher_id:
            watcher_id.append(threading.get_ident())
            models.db.get_conn()
            callback_started.set()
            assert release_callback.wait(3)

    def load():
        models.load_with_progress("SigLIP2-B16", progress)
        load_done.set()

    loader = threading.Thread(target=load)
    loader.start()
    assert load_entered.wait(2)
    assert callback_started.wait(3)
    release_load.set()
    # The callback deliberately remains blocked for more than the old one
    # second join timeout.  A true join keeps the load thread alive here.
    timeout_probe = threading.Event()
    timer = threading.Timer(1.1, timeout_probe.set)
    timer.start()
    assert timeout_probe.wait(2)
    assert not load_done.is_set()
    release_callback.set()
    loader.join(3)
    assert load_done.is_set()
    assert watcher_id
    assert watcher_id[0] != loader.ident
    assert watcher_threads


def test_production_lifespan_releases_lock_when_startup_fails(app_db, monkeypatch):
    """The lock is acquired before startup and released on a failed bootstrap."""
    import app.main as main
    from app.infrastructure.runtime import LibraryProcessLock

    def fail_start():
        raise RuntimeError("synthetic bootstrap failure")

    monkeypatch.setattr(main.jobs, "ensure_worker_started", fail_start)

    async def run_lifespan():
        with pytest.raises(RuntimeError, match="synthetic bootstrap failure"):
            async with main._lifespan(main.app):
                pass

    asyncio.run(run_lifespan())
    lock = LibraryProcessLock(main.db.DATA_DIR / ".library.lock")
    lock.acquire()
    lock.release()


def test_production_lifespan_holds_lock_through_real_join(app_db, monkeypatch):
    """The real lifespan keeps the writer lock busy during its final join."""
    import app.main as main
    from app.infrastructure.runtime import LibraryLockBusy, LibraryProcessLock

    class FakeRunner:
        started = True

    join_timeout_returned = threading.Event()
    join_release = threading.Event()
    body_release = threading.Event()
    body_entered = threading.Event()
    stopped = threading.Event()
    join_calls = []

    def fake_join(timeout=None):
        join_calls.append(timeout)
        if timeout is not None:
            join_timeout_returned.set()
            return False
        join_release.wait(3)
        return join_release.is_set()

    monkeypatch.setattr(main, "_configure_test_mode", lambda: None)
    monkeypatch.setattr(main.auth, "test_mode_enabled", lambda: True)
    monkeypatch.setattr(main.db, "init_db", lambda: None)
    monkeypatch.setattr(main.downloads, "apply", lambda: None)
    monkeypatch.setattr(main.trash_mod, "purge_expired", lambda: None)
    monkeypatch.setattr(main.jobs, "bootstrap_handlers", lambda: None)
    monkeypatch.setattr(main.jobs, "ensure_worker_started", lambda: None)
    monkeypatch.setattr(main.jobs, "runner", lambda: FakeRunner())
    monkeypatch.setattr(main.jobs, "has_active", lambda _kind: False)
    monkeypatch.setattr(main.jobs, "request_stop",
                        lambda _reason="shutdown": stopped.set())
    monkeypatch.setattr(main.jobs, "join", fake_join)
    monkeypatch.setattr(main.collection_recommender, "reconcile_all", lambda: [])
    monkeypatch.setattr(main.face, "status", lambda: {
        "enabled": False, "indexed": 0, "total": 0})

    errors = []

    async def run_lifespan():
        try:
            async with main._lifespan(main.app):
                body_entered.set()
                await asyncio.to_thread(body_release.wait)
        except BaseException as exc:
            errors.append(exc)

    lifecycle = threading.Thread(target=lambda: asyncio.run(run_lifespan()))
    lifecycle.start()
    assert body_entered.wait(3)
    body_release.set()
    assert join_timeout_returned.wait(3)
    assert stopped.is_set()

    held = LibraryProcessLock(main.db.DATA_DIR / ".library.lock")
    with pytest.raises(LibraryLockBusy):
        held.acquire()

    join_release.set()
    lifecycle.join(3)
    assert not lifecycle.is_alive()
    assert not errors
    assert join_calls == [30, None]

    # Once every worker has joined, the same production lock can be acquired.
    held.acquire()
    held.release()


def test_legacy_bootstrap_composes_all_handlers_without_import_decorators():
    import app.jobs as jobs

    jobs.bootstrap_handlers()
    assert jobs.registered_kinds() == tuple(sorted(jobs.EXPECTED_HANDLER_KINDS))
    assert jobs.lane_for("backfill_regions") == "general"
    assert jobs.lane_for("backfill_chapters") == "general"
