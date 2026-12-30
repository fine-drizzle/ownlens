"""Background reconciliation for moment bookmarks: full-size backups and searchable frames.

Design invariants:
  * Bookmarked moments must be searchable — equivalent to extracting one extra
    frame at the user-selected timestamp via the same frame_capture path as the
    sampler (reference=False), making it indistinguishable from sampled frames.
    If an existing searchable frame is within SNAP_SEC, reuse it instead of
    duplicating. Because search groups results to one card per video
    (search._merge_hits), extra frames improve segment accuracy without adding
    duplicate results.
  * Store a full-size backup copy in db.MOMENT_DIR instead of triggering a
    download on bookmark, preserving the moment even if the source video is
    later modified or deleted.

This module is a **reconciler**: instead of tracking "last completed step",
every run derives what to add or clean up directly from current DB state, so
bookmark edits, video re-indexing (cleared frames), or interrupted runs all
converge on the next pass.

Triggers: after bookmark save/move/delete (video_bookmarks._changed), after
video indexing finishes, and on startup when work is pending.
Runs on the video lane so it does not contend for leases with video indexing
and pauses alongside video jobs.
"""
from __future__ import annotations

import logging

from . import db, jobs, video_bookmarks

KIND = "moment_sync"
_log = logging.getLogger(__name__)


def plan() -> dict:
    """What is out of line right now. Cheap: one stat per bookmarked video, a few small queries."""
    from . import frame_capture, models
    live = video_bookmarks.live_moments()
    keeps = [m for m in live
             if not video_bookmarks.keep_path(m["video_id"], m["ts_ms"], m["source_signature"]).is_file()]

    indexed = {r["id"] for r in db.query("SELECT id FROM videos WHERE indexed_at IS NOT NULL AND missing=0")}
    primary = models.primary_model()
    by_video: dict[int, list[float]] = {}
    for m in live:
        by_video.setdefault(m["video_id"], []).append(m["ts"])
    frames_needed: list[tuple[int, float]] = []
    for vid, times in by_video.items():
        if vid not in indexed:
            continue        # Not yet indexed: sampler resume relies on MAX(ts), so do not insert frames early
        rows = db.query(f"SELECT f.ts, {db.not_reference_frame('f')} AS searchable FROM video_frames f "
                        "WHERE f.video_id=? AND f.model=?", (vid, primary))
        searchable = [float(r["ts"]) for r in rows if r["searchable"]]
        for ts in sorted(set(times)):
            if not any(abs(f - ts) <= frame_capture.SNAP_SEC for f in searchable):
                frames_needed.append((vid, ts))

    demote: list[tuple[int, float]] = []
    gone: list[tuple[int, float]] = []
    for r in db.query("SELECT m.video_id, m.ts, EXISTS(SELECT 1 FROM video_frames f WHERE "
                      "f.video_id=m.video_id AND f.ts=m.ts) AS present FROM moment_frames m"):
        vid, ts = int(r["video_id"]), float(r["ts"])
        if not r["present"]:
            gone.append((vid, ts))      # Video was re-indexed or source changed; frame row is already gone
        elif not any(abs(t - ts) <= frame_capture.SNAP_SEC for t in by_video.get(vid, ())):
            demote.append((vid, ts))
    return {"keeps": keeps, "frames": frames_needed, "demote": demote, "gone": gone}


def _pending(p: dict) -> bool:
    return any(p[k] for k in ("keeps", "frames", "demote", "gone"))


def schedule() -> int | None:
    """Queue one pass unless one is already waiting (a running pass may have read the
    state before this change, so only a *queued* one makes another unnecessary)."""
    if db.query("SELECT 1 FROM jobs WHERE kind=? AND state='queued' LIMIT 1", (KIND,)):
        return None
    return jobs.enqueue(KIND, {})


def schedule_if_needed() -> int | None:
    try:
        if not _pending(plan()):
            return None
    except Exception:       # Best-effort startup check; unexpected errors must not block startup
        _log.exception("moment sync check failed")
        return None
    return schedule()


def run_job(context: jobs.JobContext) -> None:
    from . import frame_capture, video as video_mod
    progress = context.report_progress
    context.checkpoint()
    p = plan()
    state = {"phase": "keeps", "done": 0, "total": len(p["keeps"]) + len(p["frames"]) + len(p["demote"]),
             "keeps": 0, "frames": 0, "demoted": 0, "errors": []}
    progress(dict(state))

    def note(err: str) -> None:
        state["errors"] = (state["errors"] + [err])[-10:]

    # 1. Full-size backups first: cheap (one ffmpeg call), and source files can change at any time.
    for m in p["keeps"]:
        context.checkpoint()
        try:
            if video_bookmarks.ensure_keep(m["video_id"], m["ts_ms"], m["source_signature"]):
                state["keeps"] += 1
        except Exception as exc:
            note(f"keep {m['video_id']}@{m['ts_ms']}: {exc}")
        state["done"] += 1
        progress(dict(state))

    # 2. Searchable frames (runs models). Skip entirely when video indexing is off; a later run will catch up.
    state["phase"] = "frames"
    if p["frames"] and video_mod.is_enabled():
        for vid, ts in p["frames"]:
            context.checkpoint()
            try:
                result = frame_capture.capture(vid, ts, reference=False)
                state["frames"] += int(bool(result.get("created")))
                for err in result.get("errors") or []:
                    note(f"frame {vid}@{ts}: {err}")
            except frame_capture.FrameCaptureError as exc:
                note(f"frame {vid}@{ts}: {exc.code}")
            state["done"] += 1
            progress(dict(state))
    else:
        state["done"] += len(p["frames"])

    # 3. Supplemental frames no longer matched by any bookmark: demote to reference frames (do not delete directly while slots may hold them).
    state["phase"] = "cleanup"
    for vid, ts in p["demote"]:
        context.checkpoint()
        if frame_capture.demote(vid, ts):
            state["demoted"] += 1
        state["done"] += 1
    if p["gone"]:
        with db.transaction():
            db.executemany("DELETE FROM moment_frames WHERE video_id=? AND ts=?", p["gone"])
    video_bookmarks.prune_orphan_keeps()
    state["phase"] = "done"
    progress(dict(state))
