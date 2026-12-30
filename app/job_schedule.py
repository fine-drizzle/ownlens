"""When background work runs (scheduled nightly tasks or instant catch-up).

Answers "when does the server work" in two ways that fit a desktop library
(the third, per-queue pause, lives in ``jobs.set_paused``):

* **Nightly tasks** — at a start time the user picks, once a day: rescan the
  folders (periodic library scan) and bring the indexes that already exist up
  to date with whatever the scan found (the "missing" run).
  A scan already chains pose, faces and video sampling by their own settings,
  so this only adds the opt-in indexes on top.
* **Manual** — the per-index build buttons, unchanged.

"Missing" is deliberately narrow: an index is topped up only if it has been
built before (at least one item done).  The opt-in axes are opt-in because
each one multiplies the per-image model work; a scheduler that quietly built
them would undo that decision at 3 a.m.

A nightly run the app was not awake for is caught up only within
``CATCH_UP`` of its start time — opening the laptop at noon must not start a
full rescan in the user's face.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import re
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from . import db, jobs
from .i18n import tr

_log = logging.getLogger(__name__)

SETTINGS_KEY = "jobs.schedule"
LAST_RUN_KEY = "jobs.nightly_last_run"
CATCH_UP = _dt.timedelta(hours=6)
TICK_SECONDS = 30.0


class NightlySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    start: str = "03:00"          # local time, HH:MM
    scan: bool = True             # rescan every folder
    missing: bool = True          # top up the indexes that already exist

    @field_validator("start")
    @classmethod
    def hh_mm(cls, value):
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(value).strip())
        if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
            raise ValueError(tr("start 必須是 HH:MM(00:00–23:59)"))
        return f"{int(m.group(1)):02d}:{m.group(2)}"

    def start_time(self) -> _dt.time:
        hour, minute = self.start.split(":")
        return _dt.time(int(hour), int(minute))


class ScheduleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nightly: NightlySettings = NightlySettings()
    # When to process newly scanned files (three-way setting replacing nightly toggle + OCR auto toggle):
    #   instant — top up existing indexes right after scanning; nightly — wait for the nightly schedule; manual — only on button click.
    # None = legacy config without an explicit mode; infer from nightly.enabled (and OCR keeps reading ocr.auto).
    mode: Literal["instant", "nightly", "manual"] | None = None

    def effective_mode(self) -> str:
        return self.mode or ("nightly" if self.nightly.enabled else "manual")


def load() -> ScheduleSettings:
    raw = db.get_setting(SETTINGS_KEY)
    if not raw:
        return ScheduleSettings()
    try:
        return ScheduleSettings.model_validate(json.loads(raw))
    except Exception:
        return ScheduleSettings()


def save(settings: ScheduleSettings) -> ScheduleSettings:
    # Once mode is chosen, it controls whether nightly runs are enabled; legacy callers sending only nightly remain unchanged.
    if settings.mode is not None:
        settings = settings.model_copy(update={
            "nightly": settings.nightly.model_copy(update={"enabled": settings.mode == "nightly"})})
    db.set_setting(SETTINGS_KEY, settings.model_dump_json())
    return settings


def last_run() -> _dt.datetime | None:
    raw = db.get_setting(LAST_RUN_KEY)
    try:
        return _dt.datetime.fromisoformat(raw) if raw else None
    except ValueError:
        return None


def slot_for(now: _dt.datetime, nightly: NightlySettings) -> _dt.datetime:
    """The most recent start time at or before ``now``."""
    start = _dt.datetime.combine(now.date(), nightly.start_time())
    return start if start <= now else start - _dt.timedelta(days=1)


def is_due(now: _dt.datetime, nightly: NightlySettings,
           previous: _dt.datetime | None) -> bool:
    if not nightly.enabled:
        return False
    slot = slot_for(now, nightly)
    if now - slot >= CATCH_UP:
        return False
    return previous is None or previous < slot


def next_run(now: _dt.datetime, nightly: NightlySettings) -> _dt.datetime | None:
    if not nightly.enabled:
        return None
    if is_due(now, nightly, last_run()):
        return now
    return slot_for(now, nightly) + _dt.timedelta(days=1)


# ---------- what a nightly run does ----------

def _built(done: int, pending: int) -> bool:
    return done > 0 and pending > 0


def missing_indexes() -> list[dict]:
    """Indexes that exist but lag behind the library: [{key, label, pending, start}].

    ``start`` enqueues the top-up and returns a job id or None.  Every source
    is asked on its own; one that errors (a feature switched off, an old
    library) is skipped rather than failing the whole run.
    """
    out: list[dict] = []

    def add(key, label, pending, start):
        out.append({"key": key, "label": label, "pending": int(pending), "start": start})

    try:
        from . import ocr, ocr_index
        st = ocr_index.status()
        done = st["images"]["done"] + st["frames"]["done"]
        pending = st["images"]["pending"] + st["frames"]["pending"]
        if ocr.is_downloaded() and _built(done, pending):
            add("ocr", tr("圖中文字"), pending, ocr_index.start_index)
    except Exception as exc:
        _log.debug("nightly: ocr skipped: %s", exc)
    try:
        from . import nudenet, nudenet_index
        st = nudenet_index.status()
        done = st["images"]["done"] + st["frames"]["done"]
        pending = st["images"]["pending"] + st["frames"]["pending"] + st["scenes"]["pending"]
        if nudenet.is_downloaded() and _built(done, pending):
            add("nudenet", tr("裸露判定"), pending, lambda: nudenet_index.start_index(frames=True))
    except Exception as exc:
        _log.debug("nightly: nudenet skipped: %s", exc)
    try:
        from . import face
        st = face.status()
        if st["enabled"] and st["indexed"] < st["total"]:
            add("face", tr("人臉辨識"), st["total"] - st["indexed"], face.start_index)
    except Exception as exc:
        _log.debug("nightly: face skipped: %s", exc)
    try:
        from . import indexer, models
        # Top up each enabled semantic model (missing vectors after model switches or cancellation).
        # Enabling a model is already an explicit user choice, so do not require it to have been built before.
        for key in models.enabled_models():
            pending = indexer.pending_embeddings(key)
            if pending > 0:
                add(f"model:{key}", tr("語意索引:{name}", name=key), pending,
                    lambda key=key: (None if jobs.has_active_for("backfill_model", "model", key)
                                     else indexer.start_model_backfill(key)))
    except Exception as exc:
        _log.debug("nightly: semantic models skipped: %s", exc)
    try:
        from . import indexer, visual_model
        key = visual_model.active_key()   # None = DINO disabled
        if key is not None:
            pending = indexer.pending_embeddings(key)
            if pending > 0:
                add("visual", tr("相似影像(DINO)"), pending,
                    lambda key=key: indexer.start_visual_backfill(key))
    except Exception as exc:
        _log.debug("nightly: visual skipped: %s", exc)
    try:
        from . import pose
        st = pose.status()
        done = st["images"]["done"] + st["frames"]["done"]
        pending = st["images"]["pending"] + st["frames"]["pending"]
        # Do not back up if the model is not downloaded: never start downloads silently overnight (same as OCR / NudeNet).
        if pose.model_ready() and _built(done, pending):
            add("pose", tr("姿態"), pending, pose.start_index)
    except Exception as exc:
        _log.debug("nightly: pose skipped: %s", exc)
    try:
        from . import chapters, video
        st = chapters.status()
        # Chapters require no model or decoding, only stored frame vectors; backfill even if never built (older videos lack them).
        if video.is_enabled() and st["pending"] > 0:
            add("chapters", tr("影片章節"), st["pending"], chapters.start_backfill)
    except Exception as exc:
        _log.debug("nightly: chapters skipped: %s", exc)
    try:
        from . import indexer, regions, sam2_seg
        st = regions.status()
        axes = [key for key, row in (st.get("spaces") or {}).items()
                if key != regions.AXIS_INTERACTION
                and _built(int(row.get("indexed") or 0), int(row.get("pending") or 0))
                and (key not in regions.SAM2_AXES or sam2_seg.is_downloaded())]
        if axes:
            pending = sum(int(st["spaces"][a].get("pending") or 0) for a in axes)
            # Bind axes as a default arg: the video block below also assigns `axes`, and late
            # closure binding would pass video-frame axes here (an empty list means "all").
            add("regions", tr("視覺軸:{names}", names=tr("、").join(
                st["spaces"][a].get("label", a) for a in axes)),
                pending, lambda axes=axes: indexer.start_regions_backfill(axes=axes))
    except Exception as exc:
        _log.debug("nightly: regions skipped: %s", exc)
    try:
        from . import indexer, regions, sam2_seg, video
        if video.is_enabled():
            st = regions.video_frame_status()
            axes = [key for key, row in (st.get("spaces") or {}).items()
                    if _built(int(row.get("indexed") or 0), int(row.get("pending") or 0))
                    and (key not in regions.VIDEO_FRAME_SAM2_AXES or sam2_seg.is_downloaded())]
            if axes:
                pending = sum(int(st["spaces"][a].get("pending") or 0) for a in axes)
                add("video_axes", tr("影片幀的視覺軸"), pending,
                    lambda axes=axes: indexer.start_video_axes_backfill(axes=axes))
    except Exception as exc:
        _log.debug("nightly: video axes skipped: %s", exc)
    return out


def run_nightly(settings: NightlySettings | None = None,
                now: _dt.datetime | None = None) -> dict:
    """Do tonight's work now.  Returns what was queued."""
    nightly = settings or load().nightly
    queued: list[dict] = []
    if nightly.scan:
        from . import indexer
        job_id = indexer.start_scan()
        queued.append({"key": "scan", "label": tr("掃描資料夾"), "job_id": job_id})
    if nightly.missing:
        for item in missing_indexes():
            try:
                job_id = item["start"]()
            except Exception as exc:
                _log.warning("nightly: %s did not start: %s", item["key"], exc)
                job_id = None
            queued.append({"key": item["key"], "label": item["label"],
                           "pending": item["pending"], "job_id": job_id})
    stamp = (now or _dt.datetime.now()).isoformat(timespec="seconds")
    db.set_setting(LAST_RUN_KEY, stamp)
    return {"ran_at": stamp, "queued": queued}


def status(now: _dt.datetime | None = None) -> dict:
    now = now or _dt.datetime.now()
    settings = load()
    upcoming = next_run(now, settings.nightly)
    previous = last_run()
    return {"nightly": settings.nightly.model_dump(),
            "mode": settings.effective_mode(),
            "last_run": previous.isoformat(timespec="seconds") if previous else None,
            "next_run": upcoming.isoformat(timespec="seconds") if upcoming else None,
            "missing": [{k: v for k, v in item.items() if k != "start"}
                        for item in missing_indexes()],
            "lanes": jobs.lane_summary()}


def ocr_follows_new_files() -> bool | None:
    """Once a mode is chosen, new-file OCR only chains after scans in "instant" mode; None = unset, fall back to ocr.auto."""
    settings = load()
    return None if settings.mode is None else settings.mode == "instant"


def after_scan() -> list[dict]:
    """Instant processing mode: top up existing indexes right after scanning (same missing set as nightly, without waiting)."""
    if load().mode != "instant":
        return []
    started = []
    for item in missing_indexes():
        try:
            job_id = item["start"]()
        except Exception as exc:
            _log.warning("after scan: %s did not start: %s", item["key"], exc)
            job_id = None
        started.append({"key": item["key"], "job_id": job_id})
    return started


# ---------- the clock ----------

_thread: threading.Thread | None = None
_stop = threading.Event()


def tick(now: _dt.datetime | None = None) -> dict | None:
    now = now or _dt.datetime.now()
    settings = load()
    if not is_due(now, settings.nightly, last_run()):
        return None
    _log.info("nightly tasks starting (%s)", settings.nightly.start)
    return run_nightly(settings.nightly, now)


def _loop() -> None:
    while not _stop.wait(TICK_SECONDS):
        try:
            tick()
        except Exception:
            _log.exception("nightly scheduler tick failed")
    close = getattr(db, "close_current_thread", None)
    if close is not None:
        close()


def start() -> None:
    global _thread
    if _thread is not None and _thread.is_alive():
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, daemon=True, name="lis-nightly")
    _thread.start()


def stop(timeout: float = 2.0) -> None:
    _stop.set()
    if _thread is not None:
        _thread.join(timeout)
