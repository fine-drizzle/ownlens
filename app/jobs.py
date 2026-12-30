"""Compatibility facade for the lifecycle-owned background JobRunner.

Feature modules continue to use the historical
``enqueue/cancel/retry`` functions. The runner, context, and registry live in
``app.infrastructure.jobs`` and receive their database/lane/error
capabilities through construction; this module only adapts the legacy handler
signature and preserves the public names used by existing routes.
"""

from __future__ import annotations

import json
import os
import threading

from . import db, downloads
from .i18n import N_, tr
from .infrastructure.jobs import (
    HandlerRegistry,
    HandlerSpec,
    JobCancelled,
    JobContext,
    JobRunner as _InfrastructureJobRunner,
    JobShutdownRequested,
)


JOB_LANES = {
    "scan_index": "library",
    "backfill_model": "library",
    "switch_primary": "library",
    "backfill_visual": "visual",
    "video_index": "video",
    "backfill_video_axes": "video",
    "video_remux": "video",
    "video_transcode": "video",
    # Moment bookmark backups and supplemental frames share the video lane so they do not contend for the same video lease.
    "moment_sync": "video",
    "pose_index": "recognition",
    "face_index": "recognition",
    "retrain": "classification",
    "collection_retrain": "classification",
    "retrain_all_gates": "classification",
    "rescore_all": "classification",
    "auto_organize_scan": "classification",
    # NudeNet index: CPU onnxruntime, its own lane so it never blocks the
    # library lane.
    "nudenet_index": "nudenet",
    # Text in images (OCR): CPU onnxruntime too, own lane for the same reason.
    "ocr_index": "ocr",
}


# What each lane is, in the words the settings page uses (Immich shows one
# card per queue; a lane is this app's queue).
LANE_LABELS = {
    "library": N_("掃描與語意索引"),
    "visual": N_("相似影像(DINO)"),
    "video": N_("影片"),
    "recognition": N_("姿態與人臉"),
    "classification": N_("標籤分數與訓練"),
    "nudenet": N_("裸露判定"),
    "ocr": N_("圖中文字"),
    "general": N_("視覺軸與章節"),
}
ALL_LANES = tuple(LANE_LABELS)
PAUSED_SETTING = "jobs.paused_lanes"


def lane_for(kind: str) -> str:
    # ``backfill_chapters`` and ``backfill_regions`` intentionally retain the
    # historical general fallback until a later package assigns a dedicated
    # lane. They are still explicit registered handlers below.
    return JOB_LANES.get(kind, "general")


# Bootstrap contract: all 20 currently imported feature handlers must be
# present before recovery or claim. Infrastructure owns the runner/registry;
# feature modules do not register handlers as an import-time side effect.
EXPECTED_HANDLER_KINDS = frozenset({
    "scan_index", "backfill_model", "backfill_visual", "backfill_video_axes",
    "backfill_regions", "backfill_chapters", "video_index",
    "video_remux", "video_transcode", "pose_index", "face_index", "retrain",
    "retrain_all_gates", "rescore_all", "switch_primary", "collection_retrain",
    "auto_organize_scan", "nudenet_index", "ocr_index", "moment_sync",
})


# ---------- pausing (legacy/docs/WORK-2026-09-UI-V2.md D-7) ----------
#
# Like Immich's per-queue pause: a paused lane claims nothing new, and its
# running job steps out at the next checkpoint back to ``queued`` — the same
# path a shutdown takes, so everything it finished is kept and a resume
# continues from there.  Persisted, so a restart does not silently resume.
# Read on every checkpoint, so it is cached per database file.

_paused_lock = threading.Lock()
_paused_cache: dict = {"path": None, "lanes": frozenset()}
_paused_gen = 0


def paused_lanes() -> frozenset[str]:
    while True:
        path = str(db.DB_PATH)
        with _paused_lock:
            if _paused_cache["path"] == path:
                return _paused_cache["lanes"]
            gen = _paused_gen
        try:
            raw = json.loads(db.get_setting(PAUSED_SETTING, "[]") or "[]")
            lanes = frozenset(str(v) for v in raw if str(v) in LANE_LABELS)
        except Exception:
            # Before init_db (or on a broken value) nothing is paused; do not
            # cache, so the real answer is read once the database is up.
            return frozenset()
        with _paused_lock:
            if _paused_gen == gen:
                _paused_cache.update(path=path, lanes=lanes)
                return lanes
            if _paused_cache["path"] == path:
                return _paused_cache["lanes"]


def set_paused(lanes, paused: bool) -> frozenset[str]:
    """Pause or resume the given lanes (unknown names are ignored);
    returns the paused set afterwards."""
    global _paused_gen
    wanted = {str(v) for v in lanes if str(v) in LANE_LABELS}
    current = set(paused_lanes())
    current = (current | wanted) if paused else (current - wanted)
    ordered = [lane for lane in ALL_LANES if lane in current]
    db.set_setting(PAUSED_SETTING, json.dumps(ordered))
    with _paused_lock:
        _paused_gen += 1
        _paused_cache.update(path=str(db.DB_PATH), lanes=frozenset(ordered))
    if not paused:
        wake()
    return frozenset(ordered)


def lane_summary() -> list[dict]:
    """One row per lane: paused?, and how many jobs wait / run in it."""
    counts = {lane: {"queued": 0, "running": 0} for lane in ALL_LANES}
    for row in db.query("SELECT kind, state, COUNT(*) n FROM jobs "
                        "WHERE state IN ('queued','running') GROUP BY kind, state"):
        lane = lane_for(row["kind"])
        counts.setdefault(lane, {"queued": 0, "running": 0})[row["state"]] += int(row["n"])
    paused = paused_lanes()
    return [{"lane": lane, "label": tr(LANE_LABELS.get(lane, lane)), "paused": lane in paused,
             **counts[lane]} for lane in counts]


def _configured_worker_limit() -> int:
    try:
        return max(1, int(os.environ.get("LIS_JOB_WORKERS", "3")))
    except ValueError:
        return 3


class JobRunner(_InfrastructureJobRunner):
    """Legacy-host adapter with this application's lane/error capabilities."""

    def __init__(
        self,
        handlers=None,
        *,
        max_parallel_jobs: int | None = None,
        db_module=db,
        lane_selector=None,
        error_formatter=None,
        paused=None,
    ) -> None:
        super().__init__(
            handlers,
            max_parallel_jobs=(
                _configured_worker_limit() if max_parallel_jobs is None else max_parallel_jobs
            ),
            db_module=db_module,
            lane_for=lane_selector or lane_for,
            error_formatter=error_formatter or downloads.explain,
            paused_lanes=paused,
        )


_registry = HandlerRegistry(default_style="legacy")
_default_runner = JobRunner(
    _registry,
    max_parallel_jobs=_configured_worker_limit(),
    db_module=db,
    lane_selector=lane_for,
    error_formatter=downloads.explain,
    paused=paused_lanes,
)

# Diagnostics/older tests may inspect these names. They reference the same
# registry and runner state and do not create a second worker implementation.
_handlers = _registry._handlers
_workers = _default_runner._workers
_parallel_slots = _default_runner._parallel_slots
MAX_PARALLEL_JOBS = _default_runner.max_parallel_jobs
_bootstrap_lock = threading.RLock()
_bootstrapped = False


def bootstrap_handlers() -> None:
    """Compose the complete legacy handler map before runner startup.

    Imports are intentionally local: importing a feature module remains free
    of worker startup, while the application bootstrap owns this one explicit
    composition point. The complete mapping prevents a refactor from silently
    dropping a job kind.
    """
    global _bootstrapped
    with _bootstrap_lock:
        if _bootstrapped:
            return
        from . import (
            auto_organize,
            chapters,
            classifiers,
            collection_recommender,
            face,
            indexer,
            moment_sync,
            nudenet_index,
            ocr_index,
            pose,
            video,
        )
        handlers = {
            "scan_index": indexer.run_scan_job,
            "backfill_model": indexer.run_backfill_job,
            "backfill_visual": indexer.run_visual_backfill_job,
            "backfill_video_axes": indexer.run_video_axes_backfill_job,
            "backfill_regions": indexer.run_regions_backfill_job,
            "backfill_chapters": chapters.run_chapters_backfill_job,
            "video_index": video.run_video_index_job,
            "video_remux": video.run_remux_job,
            "video_transcode": video.run_transcode_job,
            "pose_index": pose.run_pose_index_job,
            "face_index": face.run_index_job,
            "retrain": classifiers.run_retrain_job,
            "retrain_all_gates": classifiers.run_retrain_all_gates_job,
            "rescore_all": classifiers.run_rescore_all_job,
            "switch_primary": classifiers.run_switch_primary_job,
            "collection_retrain": collection_recommender.run_collection_retrain_job,
            "auto_organize_scan": auto_organize.run_auto_organize_scan_job,
            "nudenet_index": nudenet_index.run_index_job,
            "ocr_index": ocr_index.run_index_job,
            "moment_sync": moment_sync.run_job,
        }
        if set(handlers) != EXPECTED_HANDLER_KINDS:
            raise RuntimeError("explicit job bootstrap map does not match expected kinds")
        for kind, handler in handlers.items():
            _registry.register(kind, handler, style="context")
        _bootstrapped = True


def register(kind: str, handler=None, *, style: str = "legacy"):
    """Register a legacy or explicitly context-shaped handler."""
    return _registry.register(kind, handler, style=style)


def registered_kinds() -> tuple[str, ...]:
    return _registry.kinds()


def runner() -> JobRunner:
    return _default_runner


def enqueue(kind: str, payload: dict | None = None, transaction=None) -> int:
    return _default_runner.enqueue(kind, payload, transaction)


def has_active(kind: str) -> bool:
    return _default_runner.has_active(kind)


def has_active_for(kind: str, payload_key: str, payload_value) -> bool:
    return _default_runner.has_active_for(kind, payload_key, payload_value)


def get(job_id: int) -> dict | None:
    return _default_runner.get(job_id)


def get_latest(kind: str) -> dict | None:
    return _default_runner.get_latest(kind)


def list_jobs(limit: int = 50) -> list[dict]:
    return _default_runner.list_jobs(limit)


def cancel(job_id: int) -> bool:
    return _default_runner.cancel(job_id)


def is_cancelled(job_id: int) -> bool:
    """Compatibility meaning: user cancellation only, never shutdown."""
    return _default_runner.is_cancelled(job_id)


def is_shutdown_requested(job_id: int | None = None) -> bool:
    return _default_runner.is_shutdown_requested(job_id)


def checkpoint(job_id: int) -> None:
    _default_runner.checkpoint(job_id)


def retry(job_id: int) -> int | None:
    return _default_runner.retry(job_id)


def ensure_worker_started() -> None:
    bootstrap_handlers()
    _default_runner.validate_registry(EXPECTED_HANDLER_KINDS)
    _default_runner.start()


def wake() -> None:
    _default_runner.wake()


def request_stop(reason: str = "shutdown") -> None:
    _default_runner.request_stop(reason)


def join(timeout: float | None = None) -> bool:
    return _default_runner.join(timeout)


__all__ = [
    "EXPECTED_HANDLER_KINDS",
    "HandlerRegistry",
    "HandlerSpec",
    "JobCancelled",
    "JobContext",
    "JobRunner",
    "JobShutdownRequested",
    "JOB_LANES",
    "ALL_LANES",
    "LANE_LABELS",
    "lane_summary",
    "paused_lanes",
    "set_paused",
    "MAX_PARALLEL_JOBS",
    "cancel",
    "bootstrap_handlers",
    "checkpoint",
    "enqueue",
    "ensure_worker_started",
    "get",
    "get_latest",
    "has_active",
    "has_active_for",
    "is_cancelled",
    "is_shutdown_requested",
    "join",
    "lane_for",
    "list_jobs",
    "register",
    "registered_kinds",
    "request_stop",
    "retry",
    "runner",
    "wake",
]
