"""On-demand reference frame capture: analyze the paused video frame on the spot
for use as a single-search reference only.

Composition search only reads existing indexes (see composition.py), and on long
videos the sampling interval can be tens of seconds — snapping to the nearest
sampled frame would land on a completely different shot (the same reason
`search._frame_exists` refuses to snap). Instead, if no sampled frame exists at
the requested second, this module extracts and indexes one using the **same**
functions as the sampler (CLIP embedding, pose, `regions.index_video_frame_axes`
for scene/exposure/clothing plus overall DINO, and faces), making it
indistinguishable at query time.

By default it is **reference-only** (not returned in normal searches): it is
recorded in `reference_frames` and excluded by `db.not_reference_frame` across
all candidate matrices. The frontend calls release() when a slot drops it; any
orphaned frame (closed tab, cleared browser storage) is reaped by sweep() after
STALE_DAYS days — drafts still pointing to it will show an invalidated-reference
prompt to re-select.

Two prerequisites:
  * The video must already be indexed (`videos.indexed_at` set). Sampler resume
    tracks `MAX(ts)`, so inserting a frame near the end of a partially indexed
    video would cause resume to skip the gap in between.
  * Acquires the video's write lease; waits briefly if a background job is
    writing, then returns `video_busy` rather than hanging the HTTP request.

Moment bookmarks (`app/moment_sync.py`) also go through here with
`reference=False`: those frames **are** searchable and recorded in
`moment_frames`. When a bookmark is moved or deleted, demote() downgrades the
frame back to reference-only instead of deleting it immediately, since a search
slot may still hold it.

NudeNet does not run here: new frames remain pending until the next NudeNet
index pass. Video nudity uses the most explicit frame across the video, so the
frame does not affect classification until then.
"""
import json
import math

import numpy as np

from . import db, models
from .i18n import tr

# Reuse an existing sampled frame if within this window (~2-3 frames, visually identical)
# to avoid re-running all models needlessly.
SNAP_SEC = 0.1
LEASE_TIMEOUT_SEC = 20.0
STALE_DAYS = 7


class FrameCaptureError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _nearest(video_id: int, ts: float, model: str, *, exact: bool = False) -> float | None:
    rows = db.query(
        "SELECT ts FROM video_frames WHERE video_id=? AND model=? "
        "ORDER BY ABS(ts-?) LIMIT 1", (video_id, model, ts))
    if rows and (float(rows[0]["ts"]) == ts if exact else abs(float(rows[0]["ts"]) - ts) <= SNAP_SEC):
        return float(rows[0]["ts"])
    return None


def _frame_axes() -> tuple[str, ...]:
    """Axes computed by the sampler, plus the SAM2 silhouette variant for any
    axis the user has switched to SAM2 — match whichever variant queries read."""
    from . import regions
    axes = list(regions.VIDEO_FRAME_AXES)
    for axis, sam2 in ((regions.AXIS_SCENE, regions.AXIS_SCENE_SAM2),
                       (regions.AXIS_CLOTHING, regions.AXIS_CLOTHING_SAM2),
                       (regions.AXIS_EXPOSURE, regions.AXIS_EXPOSURE_SAM2)):
        if regions.selected_recipe(axis) == regions.RECIPE_SAM2:
            axes.append(sam2)
    return tuple(axes)


def is_reference(video_id: int, ts: float) -> bool:
    return bool(db.query("SELECT 1 FROM reference_frames WHERE video_id=? AND ts=?",
                         (int(video_id), float(ts))))


def _promote(video_id: int, ts: float) -> None:
    """Promote a reference-only frame to a moment-bookmark frame: searchable from now on and spared by release()."""
    with db.transaction():
        db.execute("DELETE FROM reference_frames WHERE video_id=? AND ts=?", (video_id, ts))
        db.execute("INSERT OR IGNORE INTO moment_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video_id, ts, db.now()))
    _invalidate()


def _snapped(video_id: int, near: float, reference: bool) -> dict:
    if not reference and is_reference(video_id, near):
        _promote(video_id, near)
    return {"ts": near, "created": False, "reference": is_reference(video_id, near),
            "errors": []}


def capture(video_id: int, ts: float, *, reference: bool = True, exact: bool = False) -> dict:
    """Ensure (video_id, ts) has a usable reference frame. Returns {ts, created, reference, errors}:
    `ts` is the actual frame timestamp (millisecond precision or snapped existing frame),
    `created` indicates whether a new frame was extracted, and `reference` indicates
    whether it is reference-only (should be released when done) rather than a sampled frame.

    `reference=False` is for moment bookmarks: new frames are recorded in `moment_frames`
    and are searchable; any snapped existing reference frame is promoted as well."""
    from . import video as video_mod
    video_id = int(video_id)
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        raise FrameCaptureError("reference_invalid", tr("影片時間位置無效。"))
    if not math.isfinite(ts) or ts < 0:
        raise FrameCaptureError("reference_invalid", tr("影片時間位置無效。"))
    if not video_mod.is_enabled():
        raise FrameCaptureError("video_disabled", tr("影片索引未啟用。"))
    rows = db.query("SELECT path, duration, indexed_at FROM videos WHERE id=? AND missing=0",
                    (video_id,))
    if not rows:
        raise FrameCaptureError("reference_missing", tr("找不到這支影片。"))
    video = rows[0]
    if not video["indexed_at"]:
        raise FrameCaptureError("video_unindexed",
                                tr("這支影片還沒建完索引;完成之後才能用任意一幀當參考。"))
    if video["duration"]:
        # The last frame ends slightly before duration; step back slightly when paused at the exact end.
        ts = min(ts, max(0.0, float(video["duration"]) - 0.05))
    ts = round(ts, 3)
    sweep()
    primary = models.primary_model()
    near = _nearest(video_id, ts, primary, exact=exact)
    if near is not None:
        return _snapped(video_id, near, reference)

    from .infrastructure.resources import artifact_leases
    from .infrastructure.resources.artifact_leases import ArtifactLeaseTimeout
    try:
        lease = artifact_leases.manager.acquire_video_write(video_id,
                                                            timeout=LEASE_TIMEOUT_SEC)
    except ArtifactLeaseTimeout:
        raise FrameCaptureError("video_busy", tr("這支影片正在背景處理中,稍後再試一次。"))
    with lease:
        # While waiting for the lease, another request may have created the same frame or reindexed the video.
        near = _nearest(video_id, ts, primary, exact=exact)
        if near is not None:
            return _snapped(video_id, near, reference)
        return _index_one(video_id, ts, video["path"], primary, reference=reference)


def _index_one(video_id: int, ts: float, path: str, primary: str, *,
               reference: bool = True) -> dict:
    from . import face, pose, regions, search, video as video_mod, visual_model
    cfg = video_mod.config()
    try:
        img = video_mod.extract_frame_at(path, ts, int(cfg["frame_max_side"]))
        vec = models.embed_images(primary, [img])[0].astype(np.float32)
    except Exception:
        # Do not leak local paths or model-loading tracebacks to the UI.
        raise FrameCaptureError("frame_unreadable", tr("這一幀無法擷取,或模型還沒載入完成。"))
    errors: list[str] = []
    thumb = img.copy()
    side = int(cfg["thumb_max_side"])
    thumb.thumbnail((side, side))
    db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    thumb.save(db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg", "JPEG", quality=85)
    # Write the marker before the embedding so any matrix rebuilt mid-write already sees it as reference-only.
    with db.transaction():
        db.execute(f"INSERT OR REPLACE INTO {'reference_frames' if reference else 'moment_frames'}"
                   "(video_id, ts, created_at) VALUES (?,?,?)", (video_id, ts, db.now()))
        db.execute(
            "INSERT OR REPLACE INTO video_frames(video_id, ts, model, vector, thumb, sharpness) "
            "VALUES (?,?,?,?,1,?)",
            (video_id, ts, primary, vec.tobytes(), video_mod.frame_sharpness(img)))
    # Same order as the sampler: pose first, since scene masks people and clothing/exposure need pose instances.
    try:
        pose.index_video_frame(video_id, ts, img)
    except Exception as exc:
        errors.append(tr("姿態:{err}", err=exc))
    try:
        regions.index_video_frame_axes(video_id, ts, img, visual_model.active_key(),
                                       axes=_frame_axes())
    except Exception as exc:
        errors.append(tr("場景/衣著:{err}", err=exc))
    if face.is_enabled():
        try:
            # Face backfill reads the thumbnail (face.run_index_job); mirror that so both paths match.
            found = face.detect_and_embed(thumb)
            with db.transaction():
                db.execute("DELETE FROM video_faces WHERE video_id=? AND ts=?", (video_id, ts))
                db.executemany(
                    "INSERT INTO video_faces (video_id, ts, face_idx, bbox, landmarks, "
                    "embedding, det_score) VALUES (?,?,?,?,?,?,?)",
                    [(video_id, ts, idx, json.dumps(item["bbox"]), json.dumps(item["landmarks"]),
                      np.asarray(item["embedding"], dtype=np.float32).tobytes(),
                      item["det_score"]) for idx, item in enumerate(found)])
                db.execute("INSERT OR REPLACE INTO video_face_scans(video_id, ts, scanned_at) "
                           "VALUES (?,?,?)", (video_id, ts, db.now()))
        except Exception as exc:
            errors.append(tr("人臉:{err}", err=exc))
        face.invalidate_similarity_cache()
    search.invalidate_video_cache()
    pose.invalidate_cache()
    return {"ts": ts, "created": True, "reference": reference, "errors": errors}


def _forget(video_id: int, ts: float) -> None:
    """Delete a reference frame and all rows derived from it. Caller must hold the video write lease."""
    from . import nudenet_index, regions
    with db.transaction():
        # Instance-level vectors reference video_pose_instances.id without cascade, so remove them first.
        regions.forget_video_frame_instances(video_id, ts)
        db.execute("DELETE FROM nudenet_persons WHERE scope=? AND media_id=? AND ts=?",
                   (nudenet_index.SCOPE_FRAME, video_id, ts))
        db.execute("DELETE FROM nudenet_scenes WHERE scope=? AND media_id=? AND ts=?",
                   (nudenet_index.SCENE_FRAME, video_id, ts))
        for table in ("video_pose_instances", "video_pose_scans", "video_frame_regions",
                      "video_axis_scans", "video_faces", "video_face_scans",
                      "video_frames", "reference_frames", "moment_frames"):
            db.execute(f"DELETE FROM {table} WHERE video_id=? AND ts=?", (video_id, ts))
    try:
        (db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg").unlink(missing_ok=True)
    except OSError:
        pass


def _invalidate() -> None:
    from . import face, pose, search
    search.invalidate_video_cache()
    pose.invalidate_cache()
    face.invalidate_similarity_cache()


def release(video_id: int, ts: float) -> bool:
    """Delete a reference frame once no slot uses it. No-op for sampled frames so
    the frontend can call this unconditionally. Returns whether it was deleted;
    returns False immediately if a background job holds the lease (left for sweep())."""
    from .infrastructure.resources import artifact_leases
    from .infrastructure.resources.artifact_leases import ArtifactLeaseTimeout
    video_id, ts = int(video_id), float(ts)
    if not is_reference(video_id, ts):
        return False
    try:
        lease = artifact_leases.manager.acquire_video_write(video_id, timeout=2.0)
    except ArtifactLeaseTimeout:
        return False
    with lease:
        if not is_reference(video_id, ts):
            return False
        _forget(video_id, ts)
    _invalidate()
    return True


def demote(video_id: int, ts: float) -> bool:
    """Downgrade an orphaned moment-bookmark frame back to reference-only. It drops
    out of search immediately while remaining usable in any slot that holds it until
    release()/sweep() cleans it up. Returns False if the lease is busy."""
    from .infrastructure.resources import artifact_leases
    from .infrastructure.resources.artifact_leases import ArtifactLeaseTimeout
    video_id, ts = int(video_id), float(ts)
    try:
        lease = artifact_leases.manager.acquire_video_write(video_id, timeout=2.0)
    except ArtifactLeaseTimeout:
        return False
    with lease:
        with db.transaction():
            if not db.query("SELECT 1 FROM moment_frames WHERE video_id=? AND ts=?", (video_id, ts)):
                return False
            db.execute("DELETE FROM moment_frames WHERE video_id=? AND ts=?", (video_id, ts))
            if db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=?", (video_id, ts)):
                db.execute("INSERT OR REPLACE INTO reference_frames(video_id, ts, created_at) "
                           "VALUES (?,?,?)", (video_id, ts, db.now()))
    _invalidate()
    return True


def sweep(days: float = STALE_DAYS) -> int:
    """Reap unreleased reference frames older than `days` days. Runs opportunistically
    on each capture() (cheap scan of a small table); busy leases are retried next time."""
    from datetime import datetime, timedelta, timezone
    # Same UTC ISO format as db.now() so lexical comparison matches chronological order.
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    rows = db.query("SELECT video_id, ts, created_at FROM reference_frames")
    removed = 0
    for r in rows:
        if str(r["created_at"]) < cutoff and release(r["video_id"], r["ts"]):
            removed += 1
    return removed
