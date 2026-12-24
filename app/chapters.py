"""影片章節 — turning a video's sampled frames into a browsable map
(legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md 階段 5, layer 1).

A 42-minute video is currently a flat list of frames. What the user wants is
"what happens in here" — a handful of chapters, each with one representative
still, any of which can become the next query.

**This layer is deliberately free.** It re-reads the frame embeddings the video
index already stored and cuts where consecutive frames stop looking alike. No
extra decoding, no extra model, no pyscenedetect (removed 2026-07-12 for
exactly that reason, see video.py's docstring — do not walk that back).

**And it is deliberately not called "場景".** At the default sampling density a
one-hour video contributes about one frame per minute, so a boundary derived
from that sequence is only ever accurate to ±one sampling interval. Every
chapter therefore carries `accuracy_sec`, and the UI must say so. The precise
version (ffmpeg's own `scdet`, one full decode, opt-in per video) is a second
layer that writes `source='ffmpeg'` rows into the same table.

The cut rule is **relative, not absolute**: the indexer already drops frames
that are more than `dedup_cosine` (0.97) similar to their predecessor, so an
absolute threshold would either cut everywhere or nowhere depending on the
content. A boundary is a similarity that is unusually low *for this video* —
median minus k·MAD — which is scale-free and survives a shaky handheld clip and
a static interview alike.
"""
import numpy as np

from . import db, jobs, models
from .i18n import tr

SOURCE_FRAMES = "frames"          # 章節: derived from sampled frame embeddings
SOURCE_FFMPEG = "ffmpeg"          # 精準場景: a full decode, opt-in (not built yet)

# A chapter shorter than this is noise, not a chapter. Boundaries compete for
# room: the strongest cut wins and weaker ones nearby are dropped.
MIN_CHAPTER_SEC = 20.0
# How far below the video's own median similarity a gap must fall to count as a
# cut, in robust standard deviations.
ROBUST_K = 2.0
# …and never cut where the two frames still look this much alike, however
# uniform the rest of the video is.
MAX_CUT_SIMILARITY = 0.85
# A boundary must also be at least this far below the video's typical
# frame-to-frame similarity. Without it, a video whose gaps are all but
# identical has MAD 0, the robust cutoff collapses onto the median, and every
# gap a hair below average becomes a "boundary".
MIN_DROP = 0.05
_MAD_TO_SIGMA = 1.4826


def frame_rows(video_id: int, model: str) -> list:
    return db.query(
        "SELECT ts, vector FROM video_frames f WHERE video_id=? AND model=? "
        f"AND {db.not_reference_frame('f')} ORDER BY ts",
        (video_id, model))


def _matrix(rows: list) -> tuple[np.ndarray, np.ndarray]:
    ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
    vecs = np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
    return ts, vecs


def boundary_indices(sims: np.ndarray, ts: np.ndarray,
                     duration: float) -> list[int]:
    """Indices i meaning "a new chapter starts at frame i+1".

    Candidates are similarities far below this video's median (robust z-score,
    so one wild transition cannot drag the threshold with it). They are then
    accepted strongest-first, each one only if it leaves at least
    MIN_CHAPTER_SEC of room on both sides and away from every boundary already
    accepted — otherwise a fast-cut sequence would shatter into confetti.
    """
    if sims.size == 0:
        return []
    median = float(np.median(sims))
    mad = float(np.median(np.abs(sims - median)))
    cutoff = min(median - ROBUST_K * _MAD_TO_SIGMA * mad, median - MIN_DROP)
    candidates = [i for i in range(sims.size)
                  if sims[i] < cutoff and sims[i] < MAX_CUT_SIMILARITY]

    accepted: list[int] = []
    times: list[float] = []
    start, end = float(ts[0]), float(duration)
    for i in sorted(candidates, key=lambda i: float(sims[i])):
        cut = (float(ts[i]) + float(ts[i + 1])) / 2.0
        if cut - start < MIN_CHAPTER_SEC or end - cut < MIN_CHAPTER_SEC:
            continue
        if any(abs(cut - other) < MIN_CHAPTER_SEC for other in times):
            continue
        accepted.append(i)
        times.append(cut)
    return sorted(accepted)


def _keyframe(vecs: np.ndarray, ts: np.ndarray) -> float:
    """The most representative frame of a chapter: the medoid, i.e. the frame
    closest to everything else in it. A first or middle frame would just as
    often land on the transition into the chapter."""
    if len(ts) == 1:
        return float(ts[0])
    sims = vecs @ vecs.T
    return float(ts[int(np.argmax(sims.sum(axis=1)))])


def derive(video_id: int, duration: float | None, model: str) -> list[dict]:
    """Chapters for one video, without touching the database.

    Returns [] when there is nothing to divide: no frames, or a video too short
    to hold even one full chapter. One chapter covering the whole video *is* a
    real answer (a single continuous take) and is returned as such.
    """
    rows = frame_rows(video_id, model)
    if not rows:
        return []
    ts, vecs = _matrix(rows)
    end = float(duration) if duration and duration > float(ts[-1]) else float(ts[-1])
    start = float(ts[0])
    # A single sampled frame with no known duration has no span at all. That is
    # still one chapter — returning nothing would leave the video looking
    # unprocessed and put it back in the backfill queue on every run.
    end = max(end, start)
    gaps = np.diff(ts)
    default_accuracy = float(np.median(gaps)) if gaps.size else max(end - start, 0.0)

    sims = np.array([float(vecs[i] @ vecs[i + 1]) for i in range(len(rows) - 1)],
                    dtype=np.float64)
    cuts = boundary_indices(sims, ts, end)

    chapters, first = [], 0
    for idx, cut in enumerate([*cuts, len(rows) - 1]):
        last = cut
        chapter_start = start if first == 0 else (float(ts[first - 1]) + float(ts[first])) / 2.0
        chapter_end = end if last == len(rows) - 1 else (float(ts[last]) + float(ts[last + 1])) / 2.0
        boundary_uncertainty = []
        if first > 0:
            boundary_uncertainty.append(float(ts[first]) - float(ts[first - 1]))
        if last < len(rows) - 1:
            boundary_uncertainty.append(float(ts[last + 1]) - float(ts[last]))
        accuracy = max(boundary_uncertainty) if boundary_uncertainty else default_accuracy
        chapters.append({
            "idx": idx,
            "start_ts": round(chapter_start, 3),
            "end_ts": round(chapter_end, 3),
            "keyframe_ts": _keyframe(vecs[first:last + 1], ts[first:last + 1]),
            "frame_count": last - first + 1,
            "boundary_score": None if first == 0 else round(1.0 - float(sims[first - 1]), 4),
            "accuracy_sec": round(accuracy, 3),
            "model": model,
        })
        first = last + 1
    return chapters


def store(video_id: int, source: str, rows: list[dict], *, lease_owner=None) -> int:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(video_id, owner=lease_owner) as lease:
        return _store(video_id, source, rows)


def _store(video_id: int, source: str, rows: list[dict]) -> int:
    """Replace this video's chapters for one source. The two sources are
    independent: rebuilding the free layer must never delete a precise one the
    user paid a full decode for."""
    db.execute("DELETE FROM video_shots WHERE video_id=? AND source=?", (video_id, source))
    if not rows:
        return 0
    db.executemany(
        "INSERT INTO video_shots(video_id, source, idx, start_ts, end_ts, keyframe_ts, "
        "frame_count, boundary_score, accuracy_sec, model, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [(video_id, source, r["idx"], r["start_ts"], r["end_ts"], r["keyframe_ts"],
          r["frame_count"], r["boundary_score"], r["accuracy_sec"], r["model"], db.now())
         for r in rows])
    return len(rows)


def build(video_id: int, model: str | None = None, *, lease_owner=None, checkpoint=None) -> int:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(video_id, owner=lease_owner, checkpoint=checkpoint) as lease:
        return _build(video_id, model, lease_owner=lease.owner)


def _build(video_id: int, model: str | None = None, lease_owner=None) -> int:
    """Derive + store the free layer for one video. Returns the chapter count."""
    key = model or models.primary_model()
    row = db.query("SELECT duration FROM videos WHERE id=?", (video_id,))
    duration = float(row[0]["duration"]) if row and row[0]["duration"] else None
    return store(video_id, SOURCE_FRAMES, derive(video_id, duration, key),
                 lease_owner=lease_owner)


def chapters(video_id: int, source: str | None = None) -> dict:
    """The video's chapter list for the UI.

    Prefers the precise layer when it exists, falls back to the free one, and
    always says which it is returning plus how accurate the boundaries are —
    the caller must not present a ±60s boundary as an exact timestamp.
    """
    have = {r["source"] for r in db.query(
        "SELECT DISTINCT source FROM video_shots WHERE video_id=?", (video_id,))}
    if source is None:
        source = SOURCE_FFMPEG if SOURCE_FFMPEG in have else SOURCE_FRAMES
    rows = db.query(
        "SELECT idx, start_ts, end_ts, keyframe_ts, frame_count, boundary_score, "
        "accuracy_sec, model FROM video_shots WHERE video_id=? AND source=? ORDER BY idx",
        (video_id, source))
    items = [{"idx": r["idx"], "start_ts": r["start_ts"], "end_ts": r["end_ts"],
              "keyframe_ts": r["keyframe_ts"], "frame_count": r["frame_count"],
              "boundary_score": r["boundary_score"],
              "accuracy_sec": (float(r["accuracy_sec"])
                               if r["accuracy_sec"] is not None else None)} for r in rows]
    accuracies = [item["accuracy_sec"] for item in items
                  if item["accuracy_sec"] is not None]
    accuracy = max(accuracies) if accuracies else None
    return {
        "video_id": video_id, "source": source, "total": len(items), "items": items,
        "accuracy_sec": accuracy,
        "precise": source == SOURCE_FFMPEG,
        "available_sources": sorted(have),
        "message": None if items else tr("這支影片還沒有章節(需要先完成影片索引)。"),
    }


def purge(video_id: int | None = None, source: str | None = None, *, lease_owner=None) -> None:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(video_id, owner=lease_owner) as lease:
        return _purge(video_id, source)


def _purge(video_id: int | None = None, source: str | None = None) -> None:
    where, params = [], []
    if video_id is not None:
        where.append("video_id=?")
        params.append(video_id)
    if source is not None:
        where.append("source=?")
        params.append(source)
    sql = "DELETE FROM video_shots"
    if where:
        sql += " WHERE " + " AND ".join(where)
    db.execute(sql, tuple(params))


# ---------- backfill (videos indexed before chapters existed) ----------

def pending_video_ids(model: str) -> list[int]:
    return [int(r["id"]) for r in db.query(
        """SELECT v.id FROM videos v
           WHERE v.missing=0 AND v.indexed_at IS NOT NULL
             AND EXISTS (SELECT 1 FROM video_frames f
                         WHERE f.video_id=v.id AND f.model=?)
             AND NOT EXISTS (SELECT 1 FROM video_shots s
                             WHERE s.video_id=v.id AND s.source=?)
           ORDER BY v.id""", (model, SOURCE_FRAMES))]


def status(model: str | None = None) -> dict:
    """{done, pending}: videos with / still without free-layer chapters."""
    key = model or models.primary_model()
    done = db.query(
        "SELECT COUNT(DISTINCT video_id) AS n FROM video_shots WHERE source=?",
        (SOURCE_FRAMES,))[0]["n"]
    return {"done": int(done), "pending": len(pending_video_ids(key))}


def start_backfill() -> int | None:
    if jobs.has_active("backfill_chapters"):
        return None
    return jobs.enqueue("backfill_chapters", {"model": models.primary_model()})


def run_chapters_backfill_job(context: jobs.JobContext) -> None:
    """Derive chapters for every already-indexed video. Pure post-processing —
    no decoding and no model — so it is fast enough to run over a whole library
    in one go, but still cancellable like every other job."""
    context.checkpoint()
    progress_cb = context.report_progress
    key = context.payload.get("model") or models.primary_model()
    ids = pending_video_ids(key)
    progress = {"phase": "chapters", "total": len(ids), "done": 0,
                "chapters": 0, "errors": []}
    progress_cb(progress)
    for video_id in ids:
        context.checkpoint()
        try:
            progress["chapters"] += build(video_id, key, checkpoint=context.checkpoint)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            progress["errors"].append(f"video {video_id}: {exc}")
        progress["done"] += 1
        progress_cb(progress)
