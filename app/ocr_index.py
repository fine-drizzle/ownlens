"""In-image text (OCR) index and text search — one row per photo in ocr_texts / ocr_fts.

What the index stores and why:

  ocr_texts — per photo: the model key, the source signature ("size:mtime")
              it was read from, every recognised line with its confidence and
              4-corner box (normalised to the oriented image), and
              ``search_text``: the lines NFKC-normalised, casefolded, with
              whitespace removed inside each line and one newline between
              lines.  A photo with no text still gets a row (empty lines) —
              "looked, found nothing" is a result, not a pending item.
  ocr_fts   — FTS5 trigram over ``search_text`` (external content, kept in
              sync by triggers in db.SCHEMA).

Matching rules (``match``):

* The query is normalised the same way and split on whitespace; every term
  must appear (AND).  Whitespace inside OCR output is unreliable — "Taipei
  Station" and "TaipeiStation" represent the same sign — which is why it is
  removed on both sides.
* A term never matches across two lines: the newline separator is not
  something a user can type.
* No simplified/traditional folding: variant characters (such as distinct
  Unicode code points for the same CJK word) are treated as different here.
* Ranking, when the text is the only signal: for each term, the confidence of
  the best line containing it; a photo scores the weakest of those.  High
  confidence reads come first, which is what "is this really the word I
  typed" needs.

Sampled video frames get the same treatment in ocr_frame_texts / ocr_frame_fts,
keyed by (video_id, ts) and read under the per-video artifact write lease.  A
video matches when any of its frames does; the matching frames become its
hit segments.  New photos and newly sampled frames are read automatically once
the model has been downloaded (``auto_enabled``); the first download stays an
explicit click.
"""
from __future__ import annotations

import json
import time
import unicodedata

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from PIL import Image

from . import db, image_io, jobs, licenses, ocr, util
from .i18n import tr
from .infrastructure.resources import artifact_leases

router = APIRouter(prefix="/api/ocr", tags=["ocr"])

JOB_KIND = "ocr_index"
MAX_QUERY_CHARS = 200
MATCHED_LINES_SHOWN = 3
FRAME_MAX_SIDE = 1280          # text needs more pixels than the thumbnails the other axes read
AUTO_KEY = "ocr.auto"
FRAME_GAP_SEC = 4.0            # matched frames closer than this form one segment


# ---------- normalisation ----------

def normalize_line(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def search_text(lines: list[dict]) -> str:
    return "\n".join(n for n in (normalize_line(line["text"]) for line in lines) if n)


def query_terms(text: str | None) -> list[str]:
    if not text:
        return []
    terms = unicodedata.normalize("NFKC", text[:MAX_QUERY_CHARS]).casefold().split()
    return list(dict.fromkeys(t for t in terms if t))


def source_sig(size, mtime) -> str:
    return f"{size}:{mtime}"


# ---------- storage ----------

def store(image_id: int, sig: str, lines: list[dict] | None, error: str | None) -> None:
    lines = lines or []
    # UPSERT, not INSERT OR REPLACE: the implicit delete of REPLACE does not
    # fire ocr_texts_ad, and the FTS index would keep the old text.
    db.execute(
        "INSERT INTO ocr_texts(image_id, model, source_sig, lines, search_text, error, indexed_at) "
        "VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT(image_id) DO UPDATE SET model=excluded.model, source_sig=excluded.source_sig, "
        "lines=excluded.lines, search_text=excluded.search_text, error=excluded.error, "
        "indexed_at=excluded.indexed_at",
        (int(image_id), ocr.MODEL["key"], sig, json.dumps(lines, ensure_ascii=False),
         search_text(lines), error, db.now()))


def store_frame(video_id: int, ts: float, lines: list[dict] | None, error: str | None) -> None:
    lines = lines or []
    db.execute(
        "INSERT INTO ocr_frame_texts(video_id, ts, model, lines, search_text, error, indexed_at) "
        "VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT(video_id, ts) DO UPDATE SET model=excluded.model, lines=excluded.lines, "
        "search_text=excluded.search_text, error=excluded.error, indexed_at=excluded.indexed_at",
        (int(video_id), float(ts), ocr.MODEL["key"], json.dumps(lines, ensure_ascii=False),
         search_text(lines), error, db.now()))


def auto_enabled() -> bool:
    from . import job_schedule
    follows = job_schedule.ocr_follows_new_files()
    if follows is not None:
        return follows
    return db.get_setting(AUTO_KEY, "1") != "0"


def set_auto(enabled: bool) -> None:
    db.set_setting(AUTO_KEY, "1" if enabled else "0")


def image_text(image_id: int) -> dict | None:
    rows = db.query("SELECT * FROM ocr_texts WHERE image_id=?", (int(image_id),))
    if not rows:
        return None
    r = rows[0]
    return {"image_id": int(image_id), "model": r["model"], "indexed_at": r["indexed_at"],
            "error": r["error"], "stale": r["model"] != ocr.MODEL["key"],
            "lines": json.loads(r["lines"] or "[]")}


# ---------- matching ----------

def _term_ids(term: str, fts: str = "ocr_fts", table: str = "ocr_texts",
              key: str = "image_id") -> set[int]:
    if "%" in term or "_" in term or "\\" in term:
        # LIKE wildcards in the term itself: instr() is exact (and unindexed).
        rows = db.query(f"SELECT {key} k FROM {table} WHERE instr(search_text, ?) > 0", (term,))
        return {int(r["k"]) for r in rows}
    rows = db.query(f"SELECT rowid FROM {fts} WHERE search_text LIKE ?", (f"%{term}%",))
    return {int(r["rowid"]) for r in rows}


def _intersect(terms: list[str], **tables) -> set[int]:
    ids: set[int] | None = None
    for term in sorted(terms, key=len, reverse=True):      # longest first: most selective
        found = _term_ids(term, **tables)
        ids = found if ids is None else ids & found
        if not ids:
            return set()
    return ids or set()


def _score_lines(raw_lines: str | None, terms: list[str]) -> dict | None:
    lines = [(line["text"], normalize_line(line["text"]), float(line["score"]))
             for line in json.loads(raw_lines or "[]")]
    best: list[float] = []
    shown: list[str] = []
    for term in terms:
        hits = [(raw, score) for raw, norm, score in lines if term in norm]
        if not hits:
            return None
        best.append(max(score for _, score in hits))
        shown.extend(raw for raw, _ in hits if raw not in shown)
    return {"score": round(min(best), 4), "lines": shown[:MATCHED_LINES_SHOWN]}


def match(text: str | None) -> dict[int, dict] | None:
    """Photos whose recognised text contains every term of ``text``.

    Returns None when the query has no terms (no filter), else
    ``{image_id: {"score": float, "lines": [matched line texts]}}``."""
    terms = query_terms(text)
    if not terms:
        return None
    out: dict[int, dict] = {}
    for r in util.query_in_chunks(
        "SELECT image_id, lines FROM ocr_texts WHERE image_id IN ({holes})",
        sorted(_intersect(terms)),
    ):
        hit = _score_lines(r["lines"], terms)
        if hit:
            out[int(r["image_id"])] = hit
    return out


def match_frames(text: str | None) -> dict[tuple[int, float], dict] | None:
    """Sampled video frames whose text contains every term; ``{(video_id, ts): hit}``.
    Only frames that still exist (video_frames) and are not reference-only count."""
    terms = query_terms(text)
    if not terms:
        return None
    out: dict[tuple[int, float], dict] = {}
    for r in util.query_in_chunks(
        f"SELECT o.video_id, o.ts, o.lines FROM ocr_frame_texts o "
        f"JOIN videos v ON v.id = o.video_id AND v.missing = 0 "
        f"WHERE o.id IN ({{holes}}) "
        f"AND EXISTS (SELECT 1 FROM video_frames f WHERE f.video_id = o.video_id AND f.ts = o.ts) "
        f"AND {db.not_reference_frame('o')}",
        sorted(_intersect(terms, fts="ocr_frame_fts", table="ocr_frame_texts", key="id")),
    ):
        hit = _score_lines(r["lines"], terms)
        if hit:
            out[(int(r["video_id"]), float(r["ts"]))] = hit
    return out


def video_hits(frame_hits: dict[tuple[int, float], dict]) -> dict[int, dict]:
    """Frame hits → per video ``{"score", "lines", "rep_ts", "segments"}`` in the
    shape the player timeline already reads (start / end / score / rep_ts)."""
    by_video: dict[int, list[tuple[float, dict]]] = {}
    for (vid, ts), hit in frame_hits.items():
        by_video.setdefault(vid, []).append((ts, hit))
    out: dict[int, dict] = {}
    for vid, frames in by_video.items():
        frames.sort()
        groups: list[list[tuple[float, dict]]] = [[frames[0]]]
        for frame in frames[1:]:
            if frame[0] - groups[-1][-1][0] <= FRAME_GAP_SEC:
                groups[-1].append(frame)
            else:
                groups.append([frame])
        segments = []
        for group in groups:
            top_ts, top = max(group, key=lambda f: f[1]["score"])
            segments.append({"start": round(group[0][0], 2),
                             "end": round(group[-1][0] + min(FRAME_GAP_SEC, 2.0), 2),
                             "score": top["score"], "rep_ts": float(top_ts)})
        segments.sort(key=lambda g: -g["score"])
        best = max(frames, key=lambda f: f[1]["score"])
        out[vid] = {"score": best[1]["score"], "lines": best[1]["lines"],
                    "rep_ts": segments[0]["rep_ts"], "segments": segments}
    return out


# ---------- the index job ----------

def pending_images(limit: int | None = None) -> list:
    """Photos never read, read by another model, or changed on disk since.

    Compared in Python rather than SQL: the signature holds a REAL mtime,
    and SQL's text form of a float need not match Python's."""
    rows = db.query("""SELECT i.id, i.path, i.size, i.mtime, i.width, i.height, o.model, o.source_sig FROM images i
                       LEFT JOIN ocr_texts o ON o.image_id = i.id
                       WHERE i.missing = 0 ORDER BY i.id""")
    out = [r for r in rows
           if (r["model"], r["source_sig"]) != (ocr.MODEL["key"], source_sig(r["size"], r["mtime"]))]
    return out[:limit] if limit else out


def pending_frames(limit: int | None = None) -> list:
    """Sampled frames never read, or read by another model.  A frame is
    (video_id, ts); reference-only frames and frames of missing videos are
    left out.  Ordered by video so one video's frames are read together."""
    sql = f"""SELECT DISTINCT f.video_id, f.ts, v.path FROM video_frames f
             JOIN videos v ON v.id = f.video_id
             LEFT JOIN ocr_frame_texts o ON o.video_id = f.video_id AND o.ts = f.ts
             WHERE v.missing = 0 AND {db.not_reference_frame("f")}
               AND (o.id IS NULL OR o.model != ?)
             ORDER BY f.video_id, f.ts"""
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql, (ocr.MODEL["key"],))


def run_index_job(context: jobs.JobContext) -> None:
    """Read every pending photo, then (payload ``frames``, default on) every
    pending sampled video frame.  Resumable: each item is committed on its
    own, and a cancellation or shutdown is raised through ``JobContext``."""
    progress = context.report_progress
    checkpoint = context.checkpoint
    want_frames = bool((getattr(context, "payload", None) or {}).get("frames", True))
    started = time.time()
    state = {"phase": "load", "done": 0, "total": 0, "with_text": 0, "errors": [], "provider": None,
             "images": 0, "frames": 0}
    checkpoint()
    progress(dict(state))

    if not ocr.is_downloaded():
        state["phase"] = "download"
        progress(dict(state))

        def download_progress(info):
            checkpoint()
            progress({**state, "download": info})

        ocr.download(download_progress)
        checkpoint()

    images = pending_images()
    # GPU detection is slow whenever the input size changes, so equal-sized
    # photos (one camera, one screenshot size) are read back to back.
    images.sort(key=lambda r: (r["width"] or 0, r["height"] or 0, r["id"]))
    frames = pending_frames() if want_frames else []
    state["total"] = len(images) + len(frames)
    state["images_total"], state["frames_total"] = len(images), len(frames)
    if not state["total"]:
        state["phase"] = "done"
        progress(dict(state))
        return
    checkpoint()
    ocr.load()
    checkpoint()
    state["provider"] = ocr.provider()
    state["phase"] = "images"
    reported = 0.0

    def report(force: bool = False) -> None:
        nonlocal reported
        if not force and time.time() - reported < 2:
            return
        reported = time.time()
        elapsed = reported - started
        rate = state["done"] / elapsed if elapsed > 0 else 0
        state["pct"] = int(state["done"] / state["total"] * 100) if state["total"] else 100
        state["eta_s"] = int((state["total"] - state["done"]) / rate) if rate else None
        progress({**state, "errors": state["errors"][-5:]})

    def _process_image(chunk, cur_state):
        row = chunk[0]
        sig = source_sig(row["size"], row["mtime"])
        try:
            with Image.open(row["path"]) as src:
                rgb = image_io.oriented_rgb(src)
            lines = ocr.read_text(rgb)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:                        # one bad file must not sink the run
            checkpoint()
            store(int(row["id"]), sig, None, f"{type(exc).__name__}: {exc}"[:300])
            cur_state["errors"].append(f"image {row['id']}: {exc}")
        else:
            checkpoint()
            store(int(row["id"]), sig, lines, None)
            if lines:
                cur_state["with_text"] += 1
        cur_state["images"] += 1

    util.run_resumable_batch_job(
        context, images, 1, _process_image,
        phase="images", progress=state, on_progress=lambda _s: report(),
    )

    if frames:
        from . import video as video_mod
        state["phase"] = "frames"
        report(force=True)

        def _process_frame(chunk, cur_state):
            row = chunk[0]
            video_id, ts = int(row["video_id"]), float(row["ts"])
            try:
                # The candidate list is a snapshot: take the per-video writer lease,
                # then confirm the frame is still pending before decoding it.
                with artifact_leases.write(video_id, checkpoint=checkpoint):
                    checkpoint()
                    fresh = db.query(
                        f"""SELECT v.path FROM video_frames f JOIN videos v ON v.id = f.video_id
                            LEFT JOIN ocr_frame_texts o ON o.video_id = f.video_id AND o.ts = f.ts
                            WHERE f.video_id = ? AND f.ts = ? AND v.missing = 0
                              AND (o.id IS NULL OR o.model != ?) AND {db.not_reference_frame("f")}
                            LIMIT 1""", (video_id, ts, ocr.MODEL["key"]))
                    if fresh:
                        try:
                            rgb = video_mod.extract_frame_at(fresh[0]["path"], ts, FRAME_MAX_SIDE).convert("RGB")
                            lines = ocr.read_text(rgb)
                        except (jobs.JobCancelled, jobs.JobShutdownRequested):
                            raise
                        except Exception as exc:
                            checkpoint()
                            store_frame(video_id, ts, None, f"{type(exc).__name__}: {exc}"[:300])
                            cur_state["errors"].append(f"video {video_id}@{ts:.2f}: {exc}")
                        else:
                            checkpoint()
                            store_frame(video_id, ts, lines, None)
                            if lines:
                                cur_state["with_text"] += 1
            except (jobs.JobCancelled, jobs.JobShutdownRequested):
                raise
            except Exception as exc:
                cur_state["errors"].append(f"video {video_id}@{ts:.2f}: {exc}")
            cur_state["frames"] += 1

        util.run_resumable_batch_job(
            context, frames, 1, _process_frame,
            phase="frames", progress=state, on_progress=lambda _s: report(),
        )

    if frames:
        from . import search
        search.invalidate_video_cache()
    state["phase"] = "done"
    state["seconds"] = round(time.time() - started, 1)
    report(force=True)


def start_index(frames: bool = True) -> int | None:
    if jobs.has_active(JOB_KIND):
        return None
    return jobs.enqueue(JOB_KIND, {"frames": bool(frames)})


def enqueue_if_auto() -> int | None:
    """Read what is new, if the user left automatic reading on and the model is
    already on disk (a first download is never started behind their back)."""
    if not auto_enabled() or not ocr.is_downloaded():
        return None
    if not pending_images(1) and not pending_frames(1):
        return None
    return start_index()


# ---------- status & API ----------

def status() -> dict:
    eligible = db.query("SELECT COUNT(*) n FROM images WHERE missing=0")[0]["n"]
    pending = len(pending_images())
    counts = db.query("""SELECT COUNT(*) n,
                                SUM(CASE WHEN o.search_text != '' THEN 1 ELSE 0 END) with_text,
                                SUM(CASE WHEN o.error IS NOT NULL THEN 1 ELSE 0 END) errors
                         FROM ocr_texts o JOIN images i ON i.id = o.image_id
                         WHERE i.missing = 0 AND o.model = ?""", (ocr.MODEL["key"],))[0]
    frames_eligible = db.query(
        f"""SELECT COUNT(*) n FROM (SELECT DISTINCT f.video_id, f.ts FROM video_frames f
                JOIN videos v ON v.id = f.video_id
                WHERE v.missing = 0 AND {db.not_reference_frame("f")})""")[0]["n"]
    frames_pending = len(pending_frames())
    frame_counts = db.query(
        f"""SELECT SUM(CASE WHEN o.search_text != '' THEN 1 ELSE 0 END) with_text,
                   SUM(CASE WHEN o.error IS NOT NULL THEN 1 ELSE 0 END) errors
            FROM ocr_frame_texts o JOIN videos v ON v.id = o.video_id
            WHERE v.missing = 0 AND o.model = ?
              AND EXISTS (SELECT 1 FROM video_frames f WHERE f.video_id = o.video_id AND f.ts = o.ts)
              AND {db.not_reference_frame("o")}""", (ocr.MODEL["key"],))[0]
    model = licenses.localized_spec({k: v for k, v in ocr.MODEL.items() if k != "license"})
    return {
        "downloaded": ocr.is_downloaded(), "provider": ocr.provider(), "model": model,
        "license": licenses.localized(ocr.MODEL["license"]),
        "auto": auto_enabled(),
        "images": {"eligible": int(eligible), "done": int(eligible - pending), "pending": int(pending),
                   "with_text": int(counts["with_text"] or 0), "errors": int(counts["errors"] or 0)},
        "frames": {"eligible": int(frames_eligible), "done": int(frames_eligible - frames_pending),
                   "pending": int(frames_pending), "with_text": int(frame_counts["with_text"] or 0),
                   "errors": int(frame_counts["errors"] or 0)},
        "job": jobs.get_latest(JOB_KIND),
    }


class IndexIn(BaseModel):
    frames: bool = True


class AutoIn(BaseModel):
    enabled: bool


@router.get("/status")
def api_status():
    return status()


@router.post("/index")
def api_index(body: IndexIn | None = None):
    job_id = start_index(frames=body.frames if body else True)
    if job_id is None:
        raise HTTPException(409, tr("文字辨識索引已在進行中"))
    return {"job_id": job_id}


@router.post("/index/cancel")
def api_index_cancel():
    job = jobs.get_latest(JOB_KIND)
    if not job or job["state"] not in ("queued", "running"):
        raise HTTPException(409, tr("沒有進行中的文字辨識索引"))
    jobs.cancel(int(job["id"]))
    return {"ok": True}


@router.put("/auto")
def api_auto(body: AutoIn):
    set_auto(body.enabled)
    return {"auto": auto_enabled()}


@router.post("/unload")
def api_unload():
    ocr.unload()
    return {"ok": True}


@router.get("/images/{image_id}")
def api_image(image_id: int):
    out = image_text(image_id)
    if out is None:
        raise HTTPException(404, tr("這張照片還沒跑文字辨識"))
    return out
