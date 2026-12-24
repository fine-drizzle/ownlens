"""Generic persistent job runner primitives.

This module deliberately has no import of a feature module, HTTP router, or
legacy application facade. A host injects its database capability, lane
selector, and error formatter. The compatibility adapter in ``app.jobs`` is
responsible for wiring the existing feature handlers into these primitives.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)
Handler = Callable[..., Any]
LaneSelector = Callable[[str], str]
ErrorFormatter = Callable[[Exception], str]


class JobCancelled(Exception):
    """A handler cooperatively stopped because the user cancelled its job."""


class JobShutdownRequested(Exception):
    """A handler cooperatively stopped because the application is shutting down."""


@dataclass(frozen=True, slots=True)
class HandlerSpec:
    """A handler plus its explicit calling convention."""

    fn: Handler
    style: str


class HandlerRegistry:
    """Explicit job-kind registry that freezes before recovery/claim."""

    _STYLES = frozenset({"legacy", "context", "context4"})

    def __init__(
        self,
        handlers: Mapping[str, Handler | HandlerSpec] | None = None,
        *,
        default_style: str = "context",
    ) -> None:
        if default_style not in self._STYLES:
            raise ValueError("unknown handler style")
        self._handlers: dict[str, HandlerSpec] = {
            kind: value if isinstance(value, HandlerSpec)
            else HandlerSpec(value, default_style)
            for kind, value in (handlers or {}).items()
        }
        self._lock = threading.RLock()
        self._frozen = False

    def register(
        self,
        kind: str,
        handler: Handler | None = None,
        *,
        style: str = "legacy",
    ):
        if style not in self._STYLES:
            raise ValueError("unknown handler style")

        def decorator(fn: Handler) -> Handler:
            if not kind or not isinstance(kind, str):
                raise ValueError("job kind must be a non-empty string")
            with self._lock:
                if self._frozen:
                    raise RuntimeError(
                        f"cannot register job handler after runner start: {kind}")
                existing = self._handlers.get(kind)
                if existing is not None and existing.fn is not fn:
                    raise RuntimeError(f"duplicate job handler registration: {kind}")
                self._handlers[kind] = HandlerSpec(fn, style)
            return fn

        return decorator if handler is None else decorator(handler)

    def freeze(self) -> None:
        with self._lock:
            self._frozen = True

    @property
    def frozen(self) -> bool:
        with self._lock:
            return self._frozen

    def snapshot(self) -> dict[str, HandlerSpec]:
        with self._lock:
            return dict(self._handlers)

    def kinds(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._handlers))


@dataclass(slots=True)
class JobContext:
    """The narrow lifecycle surface exposed to a new-style handler."""

    job_id: int
    payload: dict
    _runner: "JobRunner"

    def report_progress(self, progress: dict) -> None:
        self._runner._set_progress(self.job_id, progress)

    def is_user_cancelled(self) -> bool:
        return self._runner.is_cancelled(self.job_id)

    def is_shutdown_requested(self) -> bool:
        return self._runner.is_shutdown_requested(self.job_id)

    def checkpoint(self) -> None:
        self._runner.checkpoint(self.job_id)


class JobRunner:
    """One lifecycle-owned persistent runner with injected host capabilities."""

    def __init__(
        self,
        handlers: HandlerRegistry | Mapping[str, Handler | HandlerSpec] | None = None,
        *,
        max_parallel_jobs: int = 3,
        db_module: Any,
        lane_for: LaneSelector | None = None,
        error_formatter: ErrorFormatter | None = None,
        paused_lanes: Callable[[], Set[str]] | None = None,
    ) -> None:
        if handlers is None:
            self.registry = HandlerRegistry()
        elif isinstance(handlers, HandlerRegistry):
            self.registry = handlers
        else:
            self.registry = HandlerRegistry(handlers, default_style="context")
        if max_parallel_jobs < 1:
            raise ValueError("max_parallel_jobs must be at least 1")
        self.max_parallel_jobs = int(max_parallel_jobs)
        self.db = db_module
        if not callable(getattr(db_module, "execute_rowcount", None)):
            raise TypeError("db_module must provide execute_rowcount for state claims")
        self._lane_for = lane_for or (lambda _kind: "general")
        self._error_formatter = error_formatter or str
        # Paused lanes (Immich-style queue pause): claim nothing new, and a
        # running job of that lane leaves at its next checkpoint exactly as it
        # does on shutdown — back to ``queued``, its finished work kept.
        self._paused_lanes = paused_lanes or (lambda: frozenset())
        self._running_lanes: dict[int, str] = {}
        self._parallel_slots = threading.BoundedSemaphore(self.max_parallel_jobs)
        self._wake = threading.Event()
        self._stop_event = threading.Event()
        self._state_lock = threading.RLock()
        self._workers: dict[str, threading.Thread] = {}
        self._cancel_flags: set[int] = set()
        self._started = False
        self._starting = False
        self._stopping = False
        self._stop_reason: str | None = None

    @property
    def started(self) -> bool:
        with self._state_lock:
            return self._started

    @property
    def worker_threads(self) -> tuple[threading.Thread, ...]:
        with self._state_lock:
            return tuple(self._workers.values())

    @property
    def active_worker_count(self) -> int:
        return sum(1 for worker in self.worker_threads if worker.is_alive())

    def register(self, kind: str, handler: Handler | None = None, *, style: str = "context"):
        return self.registry.register(kind, handler, style=style)

    def registered_kinds(self) -> tuple[str, ...]:
        return self.registry.kinds()

    def validate_registry(self, expected: set[str] | frozenset[str]) -> None:
        missing = set(expected).difference(self.registry.kinds())
        if missing:
            raise RuntimeError(
                "job handler registry incomplete before startup: "
                + ", ".join(sorted(missing))
            )

    def start(self) -> None:
        """Freeze handlers, recover interrupted jobs, then start lane workers."""
        with self._state_lock:
            if self._started and not self._stopping:
                self._spawn_queued_lanes()
                self._wake.set()
                return
            if self._started and any(worker.is_alive() for worker in self._workers.values()):
                return
            if self._starting:
                raise RuntimeError("job runner start is already in progress")
            self.registry.freeze()
            self._stop_event = threading.Event()
            self._wake = threading.Event()
            self._stopping = False
            self._stop_reason = None
            self._starting = True
        try:
            self._recover_interrupted_jobs()
            with self._state_lock:
                self._started = True
            self._spawn_queued_lanes()
        except BaseException:
            self.request_stop("startup-failed")
            self.join()
            with self._state_lock:
                self._started = False
                self._workers.clear()
            raise
        finally:
            with self._state_lock:
                self._starting = False

    def request_stop(self, reason: str = "shutdown") -> None:
        with self._state_lock:
            self._stop_reason = str(reason)
            self._stopping = True
            self._stop_event.set()
            self._wake.set()

    def join(self, timeout: float | None = None) -> bool:
        workers = self.worker_threads
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        for worker in workers:
            # ``Thread.start`` can fail before the OS thread exists. Calling
            # join on that object raises a different RuntimeError and would
            # hide the original startup failure.
            if worker.ident is None and not worker.is_alive():
                continue
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            worker.join(remaining)
        alive = any(worker.is_alive() for worker in workers)
        if not alive:
            with self._state_lock:
                if self._stopping:
                    self._started = False
                    self._workers.clear()
        return not alive

    def enqueue(self, kind: str, payload: dict | None = None, transaction=None) -> int:
        now = self.db.now()
        values = (kind, json.dumps(payload or {}), "queued", "{}", now, now)
        if transaction is not None:
            cursor = transaction.execute(
                "INSERT INTO jobs(kind, payload, state, progress, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?)", values)
            return int(cursor.lastrowid)
        job_id = self.db.execute(
            "INSERT INTO jobs(kind, payload, state, progress, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?)", values)
        with self._state_lock:
            running = self._started and not self._stopping
        if running:
            self.wake()
        return int(job_id)

    def wake(self) -> None:
        with self._state_lock:
            running = self._started and not self._stopping
        if running:
            self._spawn_queued_lanes()
            self._wake.set()

    def has_active(self, kind: str) -> bool:
        rows = self.db.query(
            "SELECT 1 FROM jobs WHERE kind=? AND state IN ('queued','running') LIMIT 1",
            (kind,),
        )
        return bool(rows)

    def has_active_for(self, kind: str, payload_key: str, payload_value) -> bool:
        for row in self.db.query(
            "SELECT payload FROM jobs WHERE kind=? AND state IN ('queued','running')", (kind,)
        ):
            if json.loads(row["payload"] or "{}").get(payload_key) == payload_value:
                return True
        return False

    def get(self, job_id: int) -> dict | None:
        rows = self.db.query("SELECT * FROM jobs WHERE id=?", (job_id,))
        return self._serialize(rows[0]) if rows else None

    def get_latest(self, kind: str) -> dict | None:
        rows = self.db.query("SELECT * FROM jobs WHERE kind=? ORDER BY id DESC LIMIT 1", (kind,))
        return self._serialize(rows[0]) if rows else None

    def list_jobs(self, limit: int = 50) -> list[dict]:
        return [
            self._serialize(row)
            for row in self.db.query("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
        ]

    def cancel(self, job_id: int) -> bool:
        rows = self.db.query("SELECT state FROM jobs WHERE id=?", (job_id,))
        if not rows:
            return False
        state = rows[0]["state"]
        if state == "queued":
            changed = self._execute_rowcount(
                "UPDATE jobs SET state='cancelled', updated_at=? "
                "WHERE id=? AND state='queued'",
                (self.db.now(), job_id),
            )
            if changed:
                self._wake.set()
                return True
            rows = self.db.query("SELECT state FROM jobs WHERE id=?", (job_id,))
            state = rows[0]["state"] if rows else None
        if state == "running":
            with self._state_lock:
                self._cancel_flags.add(int(job_id))
            self._wake.set()
            return True
        return False

    def is_cancelled(self, job_id: int) -> bool:
        with self._state_lock:
            return int(job_id) in self._cancel_flags

    def is_shutdown_requested(self, job_id: int | None = None) -> bool:
        if self._stop_event.is_set():
            return True
        return job_id is not None and self.is_paused_job(job_id)

    def is_lane_paused(self, lane: str) -> bool:
        return lane in self._paused_lanes()

    def is_paused_job(self, job_id: int) -> bool:
        with self._state_lock:
            lane = self._running_lanes.get(int(job_id))
        return lane is not None and self.is_lane_paused(lane)

    def checkpoint(self, job_id: int) -> None:
        if self.is_cancelled(job_id):
            raise JobCancelled(f"job {job_id} cancelled by user")
        if self.is_shutdown_requested(job_id):
            raise JobShutdownRequested(f"job {job_id} interrupted by shutdown")

    def retry(self, job_id: int) -> int | None:
        rows = self.db.query(
            "SELECT kind, payload FROM jobs WHERE id=? AND state IN ('failed','cancelled')",
            (job_id,),
        )
        if not rows:
            return None
        return self.enqueue(rows[0]["kind"], json.loads(rows[0]["payload"] or "{}"))

    def _recover_interrupted_jobs(self) -> None:
        self.db.execute(
            "UPDATE jobs SET state='queued', updated_at=? WHERE state='running'",
            (self.db.now(),),
        )

    def _spawn_queued_lanes(self) -> None:
        rows = self.db.query("SELECT DISTINCT kind FROM jobs WHERE state='queued'")
        for row in rows:
            self._spawn_lane_for_kind(row["kind"])

    def _spawn_lane_for_kind(self, kind: str) -> None:
        lane = self._lane_for(kind)
        with self._state_lock:
            if not self._started or self._stopping:
                return
            existing = self._workers.get(lane)
            if existing is not None and existing.is_alive():
                return
            worker = threading.Thread(
                target=self._loop,
                args=(lane,),
                daemon=True,
                name=f"lis-job-{lane}",
            )
            self._workers[lane] = worker
            worker.start()

    def _next_queued_for_lane(self, lane: str):
        for row in self.db.query("SELECT * FROM jobs WHERE state='queued' ORDER BY id"):
            if self._lane_for(row["kind"]) == lane:
                return row
        return None

    def _acquire_slot(self) -> bool:
        while not self._stop_event.is_set():
            if self._parallel_slots.acquire(timeout=0.05):
                return True
        return False

    def _execute_rowcount(self, sql: str, args: tuple) -> int:
        return int(self.db.execute_rowcount(sql, args))

    def _set_progress(self, job_id: int, progress: dict) -> None:
        self.db.execute(
            "UPDATE jobs SET progress=?, updated_at=? WHERE id=?",
            (json.dumps(progress), self.db.now(), job_id),
        )

    def _set_state(self, job_id: int, state: str, error: str | None = None) -> None:
        if error is None:
            self.db.execute(
                "UPDATE jobs SET state=?, updated_at=? WHERE id=?",
                (state, self.db.now(), job_id),
            )
        else:
            self.db.execute(
                "UPDATE jobs SET state=?, error=?, updated_at=? WHERE id=?",
                (state, error, self.db.now(), job_id),
            )

    def _invoke_handler(self, spec: HandlerSpec, context: JobContext) -> None:
        if spec.style == "context":
            spec.fn(context)
        elif spec.style == "context4":
            spec.fn(context.job_id, context.payload, context.report_progress, context)
        else:
            spec.fn(context.job_id, context.payload, context.report_progress)

    def _run_job(self, row) -> None:
        job_id, kind = int(row["id"]), row["kind"]
        payload = json.loads(row["payload"] or "{}")
        spec = self.registry.snapshot().get(kind)
        if spec is None:
            self._set_state(job_id, "failed", f"no handler registered for kind={kind}")
            return
        context = JobContext(job_id=job_id, payload=payload, _runner=self)
        with self._state_lock:
            self._running_lanes[job_id] = self._lane_for(kind)
        try:
            self._invoke_handler(spec, context)
            if self.is_cancelled(job_id):
                self._set_state(job_id, "cancelled")
            else:
                self._set_state(job_id, "done")
        except JobCancelled:
            self._set_state(job_id, "cancelled")
        except JobShutdownRequested:
            self._set_state(job_id, "queued")
        except Exception as exc:
            traceback.print_exc()
            self._set_state(job_id, "failed", self._error_formatter(exc))
        finally:
            with self._state_lock:
                self._cancel_flags.discard(job_id)
                self._running_lanes.pop(job_id, None)

    def _loop(self, lane: str) -> None:
        try:
            while not self._stop_event.is_set():
                if self.is_lane_paused(lane):
                    self._wake.wait(timeout=0.5)
                    self._wake.clear()
                    continue
                row = self._next_queued_for_lane(lane)
                if row is None:
                    self._wake.wait(timeout=0.2)
                    self._wake.clear()
                    continue
                if not self._acquire_slot():
                    return
                try:
                    with self._state_lock:
                        if self._stop_event.is_set():
                            return
                        if lane in self._paused_lanes():
                            continue
                        job_id = int(row["id"])
                    claimed = self._execute_rowcount(
                        "UPDATE jobs SET state='running', updated_at=? "
                        "WHERE id=? AND state='queued'",
                        (self.db.now(), job_id),
                    )
                    if claimed != 1:
                        continue
                    self._run_job(row)
                finally:
                    self._parallel_slots.release()
        except Exception:
            _log.exception("job lane worker stopped unexpectedly: %s", lane)
        finally:
            close_current_thread = getattr(self.db, "close_current_thread", None)
            if close_current_thread is not None:
                close_current_thread()

    def _serialize(self, row) -> dict:
        return {
            "id": row["id"],
            "kind": row["kind"],
            "lane": self._lane_for(row["kind"]),
            "paused": self.is_lane_paused(self._lane_for(row["kind"])),
            "payload": json.loads(row["payload"] or "{}"),
            "state": row["state"],
            "progress": json.loads(row["progress"] or "{}"),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
