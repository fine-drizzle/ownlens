"""Human-selected moments, independent of frame sampling and album membership."""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from pathlib import Path
import stat
import subprocess
import threading

from . import db, util
from .i18n import tr


def moment_feature(bookmark_id: int, model_id: str | None = None) -> dict | None:
    """A moment's preference feature is its searchable frame."""
    from . import models
    from .frame_capture import SNAP_SEC

    model_id = model_id or models.primary_model()
    rows = db.query(
        "SELECT video_id, ts_ms FROM video_bookmarks WHERE id=? AND use_for_recommendation=1",
        (bookmark_id,),
    )
    if not rows:
        return None
    video_id, ts = int(rows[0]["video_id"]), rows[0]["ts_ms"] / 1000.0
    frames = db.query(
        f"SELECT f.ts, f.vector FROM video_frames f WHERE f.video_id=? AND f.model=? "
        f"AND {db.not_reference_frame('f')} AND ABS(f.ts - ?) <= ? ORDER BY ABS(f.ts - ?) LIMIT 1",
        (video_id, model_id, ts, SNAP_SEC + 1e-6, ts),
    )
    if not frames:
        return None
    return {
        "vector": frames[0]["vector"],
        "model_id": model_id,
        "requested_ts": ts,
        "actual_ts": float(frames[0]["ts"]),
    }


class BookmarkConflict(ValueError):
    """A stale editor or source must reload before changing a human choice."""


def _fields(item: dict) -> dict:
    item["anchor_ms"] = item["ts_ms"]
    item["kind"] = "clip" if item["start_ms"] is not None else "point"
    item["use_for_recommendation"] = bool(item["use_for_recommendation"])
    item["preference_status"] = ("stale" if item.get("stale") else
        "saved_only" if not item["use_for_recommendation"] else "pending")
    if item["preference_status"] == "pending" and item.get("id"):
        feature = moment_feature(item["id"])
        if feature:
            item.update(preference_status="ready", actual_ts=feature["actual_ts"],
                        model_id=feature["model_id"])
    return item


def _video(video_id: int):
    rows = db.query("SELECT id, path, duration, missing FROM videos WHERE id=?", (video_id,))
    if not rows:
        raise LookupError("video not found")
    return rows[0]


def _signature(video) -> str | None:
    """Fingerprint the current original file, independent of playback derivatives.

    The videos table is refreshed by library scans, which may lag behind edits
    made outside the app. Read the original path on each operation so moments
    cannot silently attach to a replacement file before the next scan.
    """
    path = Path(video["path"])
    try:
        source_stat = path.stat()
        if not stat.S_ISREG(source_stat.st_mode):
            return None
    except OSError:
        return None
    return json.dumps([source_stat.st_size, source_stat.st_mtime_ns], separators=(",", ":"))


def list_bookmarks(video_id: int) -> dict:
    video = _video(video_id)
    signature = _signature(video)
    items = [dict(row) for row in db.query(
        "SELECT id, ts_ms, start_ms, end_ms, revision, use_for_recommendation, label, source_signature, created_at FROM video_bookmarks "
        "WHERE video_id=? ORDER BY ts_ms, id", (video_id,))]
    for item in items:
        item["ts"] = item["ts_ms"] / 1000.0
        source_signature = item["source_signature"]
        item["stale"] = bool(video["missing"]) or signature is None or source_signature != signature
        item["unavailable"] = signature is None
        _fields(item)
        item["list_count"] = db.query("SELECT COUNT(*) n FROM replay_list_items WHERE bookmark_id=?", (item["id"],))[0]["n"]
    return {"video_id": video_id, "items": items,
            "source_signature": signature,
            "missing": bool(video["missing"]) or signature is None}


_LIST_COLUMNS = ("b.id, b.video_id, b.ts_ms, b.start_ms, b.end_ms, b.revision, b.use_for_recommendation, "
                 "b.label, b.source_signature, b.created_at, "
                 "v.path, v.duration, v.width, v.height, v.mtime, v.missing")


def list_all(q: str = "", sort: str = "recent", limit: int = 200, offset: int = 0,
             content: bool = False) -> dict:
    """Include unavailable saved choices so users can repair or remove them.

    With ``content=True`` (the Moments page search box, focused on searching
    saved frames), ``q`` matches both labels/filenames and the saved frame's
    visual content (``search.moment_frame_z``, on the same scale as general
    search). Label/filename matches come first, followed by visual matches
    ordered by similarity; ``sort`` is ignored and the response sets
    ``"sort": "relevance"``."""
    q = (q or "").strip()
    limit, offset = max(1, min(int(limit), 500)), max(0, int(offset))
    if q and content:
        return _list_by_content(q, limit, offset)
    where, args = ["NOT EXISTS (SELECT 1 FROM minor_video_blocks mb WHERE mb.video_id=v.id AND mb.allowed=0)"], []
    if q:
        like = "%" + q.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        where.append("(b.label LIKE ? ESCAPE '!' OR v.path LIKE ? ESCAPE '!')")
        args += [like, like]
    order = "v.path, b.ts_ms, b.id" if sort == "video" else "b.created_at DESC, b.id DESC"
    sql_where = " AND ".join(where)
    total = db.query(f"SELECT COUNT(*) n FROM video_bookmarks b JOIN videos v ON v.id=b.video_id "
                     f"WHERE {sql_where}", tuple(args))[0]["n"]
    rows = db.query(
        f"SELECT {_LIST_COLUMNS} "
        f"FROM video_bookmarks b JOIN videos v ON v.id=b.video_id WHERE {sql_where} "
        f"ORDER BY {order} LIMIT ? OFFSET ?", (*args, limit, offset))
    return {"items": _list_items(rows), "total": total, "offset": offset,
            "sort": "video" if sort == "video" else "recent"}


# Label/filename matches rank first; remaining items rank by visual similarity.
# Visual matching uses the stricter "clear match" threshold (search.TEXT_Z_HARD)
# because saved moments often share similar frames from the same video, where
# the softer threshold would match nearly everything. Fall back to TEXT_Z_SOFT
# only when nothing clears TEXT_Z_HARD so visual search does not come up empty.
def _list_by_content(q: str, limit: int, offset: int) -> dict:
    from . import search
    warnings: list[str] = []
    try:
        frame_z = search.moment_frame_z(q)
    except Exception:       # e.g. model not loaded yet: keep label/filename search working
        frame_z = {}
        warnings.append(tr("畫面搜尋暫時無法使用，只比對了名稱和檔名。"))
    by_video: dict[int, list[tuple[float, float]]] = {}
    for (vid, ts), z in frame_z.items():
        by_video.setdefault(vid, []).append((ts, z))
    needle = q.casefold()
    scored = []
    for row in db.query(f"SELECT {_LIST_COLUMNS} FROM video_bookmarks b "
                        "JOIN videos v ON v.id=b.video_id "
                        "WHERE NOT EXISTS (SELECT 1 FROM minor_video_blocks mb WHERE mb.video_id=v.id AND mb.allowed=0) "
                        "ORDER BY b.created_at DESC, b.id DESC"):
        ts = row["ts_ms"] / 1000.0
        z = max((fz for fts, fz in by_video.get(row["video_id"], ())
                 if abs(fts - ts) <= search.MOMENT_SNAP_SEC + 1e-6), default=None)
        named = needle in (row["label"] or "").casefold() or needle in row["path"].casefold()
        scored.append((row, named, z))
    cut = (search.TEXT_Z_HARD if any(z is not None and z >= search.TEXT_Z_HARD for _r, _n, z in scored)
           else search.TEXT_Z_SOFT)
    ranked = [((0 if named else 1, -(z if z is not None else -math.inf)), row, named, z)
              for row, named, z in scored if named or (z is not None and z >= cut)]
    ranked.sort(key=lambda entry: entry[0])
    page = ranked[offset:offset + limit]
    items = _list_items([row for _key, row, _named, _z in page])
    for item, (_key, _row, named, z) in zip(items, page):
        item["match"] = {"name": named, "picture": z is not None and z >= cut,
                         "z": round(z, 3) if z is not None else None}
    return {"items": items, "total": len(ranked), "offset": offset, "sort": "relevance",
            "warnings": warnings}


def _list_items(rows) -> list[dict]:
    signatures: dict[int, str | None] = {}
    items = []
    for row in rows:
        vid = row["video_id"]
        if vid not in signatures:
            signatures[vid] = _signature(row)
        items.append(_fields({
            "id": row["id"], "video_id": vid, "ts": row["ts_ms"] / 1000.0, "ts_ms": row["ts_ms"],
            "label": row["label"], "created_at": row["created_at"],
            "start_ms": row["start_ms"], "end_ms": row["end_ms"], "revision": row["revision"],
            "use_for_recommendation": row["use_for_recommendation"],
            "stale": bool(row["missing"]) or signatures[vid] is None or row["source_signature"] != signatures[vid],
            "unavailable": bool(row["missing"]) or signatures[vid] is None,
            "video": {"video_id": vid, "type": "video",
                      "name": util.basename(row["path"]),
                      "duration": row["duration"], "width": row["width"], "height": row["height"],
                      "mtime": row["mtime"]},
        }))
    return items


def live_moments() -> list[dict]:
    """Moments whose original is present and unchanged, newest first (taste signals).
    A moment on a replaced original no longer points at what the user chose."""
    signatures: dict[int, str | None] = {}
    out = []
    for row in db.query("SELECT b.id, b.video_id, b.ts_ms, b.revision, b.use_for_recommendation, b.source_signature, v.path FROM video_bookmarks b "
                        "JOIN videos v ON v.id=b.video_id AND v.missing=0 "
                        "ORDER BY b.created_at DESC, b.id DESC"):
        vid = row["video_id"]
        if vid not in signatures:
            signatures[vid] = _signature(row)
        if signatures[vid] is not None and signatures[vid] == row["source_signature"]:
            out.append({"id": row["id"], "video_id": vid, "ts": row["ts_ms"] / 1000.0,
                        "ts_ms": row["ts_ms"], "revision": row["revision"], "use_for_recommendation": bool(row["use_for_recommendation"]),
                        "source_signature": row["source_signature"]})
    return out


def cover_times() -> dict[int, float]:
    """Default video card cover: the most recently bookmarked moment. Videos without bookmarks are omitted."""
    out: dict[int, float] = {}
    for moment in live_moments():          # newest first: the first one per video wins
        out.setdefault(moment["video_id"], moment["ts"])
    return out


def moment_times() -> dict[int, list[float]]:
    """Every live moment per video, for preferring them as a search hit's representative frame."""
    out: dict[int, list[float]] = {}
    for moment in live_moments():
        out.setdefault(moment["video_id"], []).append(moment["ts"])
    return out


def _changed() -> None:
    """A moment was saved, moved or removed: its full-size copy and its searchable
    frame are brought in line by a background pass (app/moment_sync.py)."""
    from . import moment_sync
    moment_sync.schedule()


def save(video_id: int, ts: float, label: str = "", expected_signature: str | None = None) -> dict:
    video = _video(video_id)
    signature = _signature(video)
    if video["missing"] or signature is None:
        raise ValueError("video is unavailable")
    if expected_signature is not None and expected_signature != signature:
        raise ValueError("original video changed; reopen the player before saving a moment")
    _check_ts(video, ts)
    label = label.strip()
    if len(label) > 200:
        raise ValueError("moment name must be at most 200 characters")
    ts_ms, stamp = round(ts * 1000), db.now()
    with db.transaction():
        existing = db.query("SELECT id FROM video_bookmarks WHERE video_id=? AND ts_ms=? "
                            "AND source_signature=?", (video_id, ts_ms, signature))
        if existing:
            bookmark_id = existing[0]["id"]
            # One-click saving an existing moment preserves its optional name.
            if label:
                db.execute("UPDATE video_bookmarks SET label=?, updated_at=?, revision=revision+1 WHERE id=?",
                           (label, stamp, bookmark_id))
        else:
            bookmark_id = db.execute(
                "INSERT INTO video_bookmarks(video_id,ts_ms,label,source_signature,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?)", (video_id, ts_ms, label, signature, stamp, stamp))
    if not existing:
        _changed()
    return {"id": bookmark_id, "video_id": video_id, "ts": ts_ms / 1000.0,
            "created": not bool(existing), **_fields(dict(db.query(
                "SELECT ts_ms,start_ms,end_ms,revision,use_for_recommendation FROM video_bookmarks WHERE id=?", (bookmark_id,))[0]))}


def _check_ts(video, ts: float) -> None:
    if not math.isfinite(ts) or ts < 0 or (video["duration"] is not None and ts > video["duration"]):
        raise ValueError("timestamp must be within the original video")


_UNSET = object()


def update(video_id: int, bookmark_id: int, label: str | None = None, ts: float | None = None,
           expected_signature: str | None = None, start_ms=_UNSET, end_ms=_UNSET,
           revision: int | None = None, use_for_recommendation=_UNSET) -> dict:
    """Rename and/or move one moment. Moving is a fine adjustment of the same human choice,
    so it keeps the id and name; it is only allowed while the original is unchanged."""
    if label is not None:
        label = label.strip()
        if len(label) > 200:
            raise ValueError("moment name must be at most 200 characters")
    rows = db.query("SELECT * FROM video_bookmarks WHERE id=? AND video_id=?",
                    (bookmark_id, video_id))
    if not rows:
        raise LookupError("moment not found")
    row = rows[0]
    if revision is not None and (type(revision) is not int or revision != row["revision"]):
        raise BookmarkConflict("moment was edited elsewhere; reload before saving")
    range_edit = start_ms is not _UNSET or end_ms is not _UNSET
    intent_edit = use_for_recommendation is not _UNSET
    if (range_edit or intent_edit) and revision is None:
        raise BookmarkConflict("revision is required; reload the moment before saving")
    if range_edit and (start_ms is _UNSET or end_ms is _UNSET):
        raise ValueError("provide both start_ms and end_ms, or clear both")
    if intent_edit and type(use_for_recommendation) is not bool:
        raise ValueError("use_for_recommendation must be true or false")
    ts_ms = row["ts_ms"]
    if ts is not None or range_edit or (intent_edit and use_for_recommendation):
        video = _video(video_id)
        signature = _signature(video)
        if video["missing"] or signature is None:
            raise ValueError("video is unavailable")
        if row["source_signature"] != signature or (
                expected_signature is not None and expected_signature != signature):
            error = BookmarkConflict if range_edit or intent_edit else ValueError
            raise error("original video changed; reopen the player before editing a moment")
        if ts is not None:
            _check_ts(video, ts)
            ts_ms = round(ts * 1000)
        if ts is not None and db.query("SELECT id FROM video_bookmarks WHERE video_id=? AND ts_ms=? AND source_signature=? "
                    "AND id<>?", (video_id, ts_ms, signature, bookmark_id)):
            raise ValueError("another moment is already saved at that time")
        lo, hi = (start_ms, end_ms) if range_edit else (row["start_ms"], row["end_ms"])
        if (lo is None) != (hi is None):
            raise ValueError("provide both range boundaries or clear both")
        if lo is not None:
            duration = video["duration"]
            if (type(lo) is not int or type(hi) is not int or duration is None or
                    not 0 <= lo <= ts_ms <= hi <= duration * 1000 or lo >= hi):
                raise ValueError("clip must satisfy 0 <= start <= anchor <= end <= duration and start < end")
    sets, args = ["updated_at=?", "revision=revision+1"], [db.now()]
    if label is not None:
        sets.append("label=?"); args.append(label)
    if ts is not None:
        sets.append("ts_ms=?"); args.append(ts_ms)
    if range_edit:
        sets.extend(["start_ms=?", "end_ms=?"]); args.extend([start_ms, end_ms])
    if intent_edit:
        sets.append("use_for_recommendation=?"); args.append(int(use_for_recommendation))
    with db.transaction():
        cur = db.get_conn().execute(f"UPDATE video_bookmarks SET {','.join(sets)} WHERE id=? AND video_id=? AND revision=?",
                                  (*args, bookmark_id, video_id, row["revision"]))
        if cur.rowcount != 1:
            raise BookmarkConflict("moment was edited elsewhere; reload before saving")
    if ts is not None:
        _prune_moment_images(video_id)
        _changed()
    from . import lucky
    lucky.invalidate_profile_cache()
    return next(item for item in list_bookmarks(video_id)["items"] if item["id"] == bookmark_id)


def rename(video_id: int, bookmark_id: int, label: str) -> None:
    update(video_id, bookmark_id, label=label)


def source_preview(video_id: int, bookmark_id: int) -> dict:
    from . import video as video_mod
    rows = db.query("SELECT * FROM video_bookmarks WHERE id=? AND video_id=?", (bookmark_id, video_id))
    if not rows:
        raise LookupError("moment not found")
    chosen = rows[0]
    source = _video(video_id)
    signature = _signature(source)
    if source["missing"] or signature is None:
        raise ValueError("original video is unavailable")
    info = video_mod.probe(source["path"])
    duration = info.get("duration") if info else None
    if not duration or chosen["ts_ms"] > duration * 1000:
        raise ValueError("saved anchor is outside the replacement video; save a new moment instead")
    if _signature(source) != signature:
        raise BookmarkConflict("original changed while preparing the preview; try again")
    from urllib.parse import quote
    return {"revision": chosen["revision"], "source_signature": signature, "duration": duration,
            "ts_ms": chosen["ts_ms"], "preview_url":
            f"/api/videos/{video_id}/bookmarks/{bookmark_id}/source-preview/image?source_signature={quote(signature, safe='')}"}


def source_preview_image(video_id: int, bookmark_id: int, expected_signature: str) -> bytes:
    current = source_preview(video_id, bookmark_id)
    if current["source_signature"] != expected_signature:
        raise BookmarkConflict("original changed since preview; reopen it")
    source = _video(video_id)
    ts = min(current["ts_ms"] / 1000, max(0., current["duration"] - .05))
    data = _extract_jpeg(source["path"], ts, 640, 3)
    if _signature(source) != expected_signature:
        raise BookmarkConflict("original changed during preview; reopen it")
    return data


def rebind(video_id: int, bookmark_id: int, revision: int, expected_signature: str) -> dict:
    current = source_preview(video_id, bookmark_id)
    if current["revision"] != revision or current["source_signature"] != expected_signature:
        raise BookmarkConflict("source or moment changed since preview; reopen it")
    with db.transaction():
        if _signature(_video(video_id)) != expected_signature:
            raise BookmarkConflict("original changed since preview; reopen it")
        cursor = db.get_conn().execute("""UPDATE video_bookmarks SET source_signature=?, start_ms=NULL,
            end_ms=NULL, use_for_recommendation=0, revision=revision+1, updated_at=?
            WHERE video_id=? AND id=? AND revision=?""", (expected_signature, db.now(), video_id, bookmark_id, revision))
        if cursor.rowcount != 1:
            raise BookmarkConflict("moment was edited elsewhere; reopen preview")
    _prune_moment_images(video_id)
    _changed()
    from . import lucky
    lucky.invalidate_profile_cache()
    return next(item for item in list_bookmarks(video_id)["items"] if item["id"] == bookmark_id)


def remove(video_id: int, bookmark_id: int) -> dict:
    token = secrets.token_urlsafe(32)
    with db.transaction():
        rows = db.query("SELECT * FROM video_bookmarks WHERE id=? AND video_id=?", (bookmark_id, video_id))
        if not rows:
            raise LookupError("moment not found")
        lists = []
        for row in db.query("SELECT list_id FROM replay_list_items WHERE bookmark_id=?", (bookmark_id,)):
            list_id = row["list_id"]
            ids = [r["bookmark_id"] for r in db.query(
                "SELECT bookmark_id FROM replay_list_items WHERE list_id=? ORDER BY position", (list_id,))]
            db.execute("UPDATE replay_lists SET revision=revision+1,updated_at=? WHERE id=?", (db.now(), list_id))
            revision = db.query("SELECT revision FROM replay_lists WHERE id=?", (list_id,))[0]["revision"]
            lists.append({"id": list_id, "ids": ids, "revision": revision})
        db.execute("DELETE FROM video_bookmarks WHERE id=? AND video_id=?", (bookmark_id, video_id))
        db.execute("DELETE FROM moment_delete_undo WHERE expires_at<?", (time.time(),))
        db.execute("INSERT INTO moment_delete_undo(token,video_id,expires_at,payload) VALUES (?,?,?,?)",
                   (token, video_id, time.time() + 300, json.dumps({"moment": dict(rows[0]), "lists": lists})))
    _prune_moment_images(video_id)
    _changed()
    return {"ok": True, "undo_token": token}


def restore_removed(video_id: int, token: str) -> dict:
    """Restore the human choice and ordered memberships as one transaction."""
    with db.transaction():
        undo = db.query("SELECT * FROM moment_delete_undo WHERE token=? AND video_id=?", (token, video_id))
        if not undo or undo[0]["expires_at"] < time.time():
            raise BookmarkConflict("復原已失效，請重新整理收藏")
        saved = json.loads(undo[0]["payload"])
        moment = saved["moment"]
        video = _video(video_id)
        if video["missing"] or _signature(video) != moment["source_signature"]:
            raise BookmarkConflict("原影片已變更，無法復原這個收藏")
        if db.query("SELECT id FROM video_bookmarks WHERE id=? OR (video_id=? AND ts_ms=? AND source_signature=?)",
                    (moment["id"], video_id, moment["ts_ms"], moment["source_signature"])):
            raise BookmarkConflict("已有新的收藏，無法覆蓋復原")
        for group in saved["lists"]:
            rows = db.query("SELECT revision FROM replay_lists WHERE id=?", (group["id"],))
            remaining = [r["bookmark_id"] for r in db.query(
                "SELECT bookmark_id FROM replay_list_items WHERE list_id=? ORDER BY position", (group["id"],))]
            if not rows or rows[0]["revision"] != group["revision"] or remaining != [i for i in group["ids"] if i != moment["id"]]:
                raise BookmarkConflict("回味清單已變更，無法覆蓋復原")
        moment["revision"] += 1
        columns = ("id", "video_id", "ts_ms", "label", "source_signature", "created_at", "updated_at",
                   "start_ms", "end_ms", "revision", "use_for_recommendation")
        db.execute(f"INSERT INTO video_bookmarks({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                   tuple(moment[column] for column in columns))
        for group in saved["lists"]:
            db.execute("DELETE FROM replay_list_items WHERE list_id=?", (group["id"],))
            for position, bookmark_id in enumerate(group["ids"]):
                db.execute("INSERT INTO replay_list_items(list_id,bookmark_id,position) VALUES (?,?,?)",
                           (group["id"], bookmark_id, position))
            db.execute("UPDATE replay_lists SET revision=revision+1,updated_at=? WHERE id=?", (db.now(), group["id"]))
        db.execute("DELETE FROM moment_delete_undo WHERE token=?", (token,))
    _changed()
    return next(item for item in list_bookmarks(video_id)["items"] if item["id"] == moment["id"])


# ---------- Exact-moment images ----------
# /api/video-thumb resolves to the nearest *indexed* frame, which can be many
# seconds away from a moment the user chose by hand (and never changes while
# they nudge it frame by frame). Moments get their own exact extraction, cached
# under the original's fingerprint: re-indexing does not invalidate them, and a
# replaced original simply gets new file names.
_MOMENT_SLOTS = threading.BoundedSemaphore(2)   # timeline clusters and list prefetch fan out


def _moment_dir() -> Path:
    return db.VIDEO_THUMB_DIR / "moments"


def _moment_source(video_id: int, ts_ms: int):
    video = _video(video_id)
    signature = _signature(video)
    if video["missing"] or signature is None:
        raise ValueError("video is unavailable")
    saved = db.query("SELECT source_signature FROM video_bookmarks WHERE video_id=? AND ts_ms=?", (video_id, ts_ms))
    if saved and not any(r["source_signature"] == signature for r in saved):
        raise BookmarkConflict("original video changed; this is not the saved moment")
    ts = ts_ms / 1000.0
    _check_ts(video, ts)
    if video["duration"]:
        # The last decodable frame sits a hair before the reported duration.
        ts = min(ts, max(0.0, float(video["duration"]) - 0.05))
    return video, signature, ts


def _extract_jpeg(path: str, ts: float, max_side: int | None, quality: int) -> bytes:
    from . import video as video_mod
    cmd = [video_mod.ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           "-ss", f"{max(0.0, ts):.3f}", "-i", str(path), "-frames:v", "1", "-an",
           *video_mod._scale_args(max_side),
           "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", str(quality), "pipe:1"]
    with _MOMENT_SLOTS:
        proc = subprocess.run(cmd, capture_output=True, timeout=30, creationflags=video_mod._NO_WINDOW)
    data = proc.stdout or b""
    if proc.returncode != 0 or not data.startswith(b"\xff\xd8"):
        raise ValueError("this moment could not be extracted")
    return data


# Full-size copies ("keeps") live in db.MOMENT_DIR, named by the fingerprint the
# moment was saved against -- not the current one -- so they stay findable after the
# original is edited or deleted, which is exactly when they matter. They are written
# by the background pass right after saving; nothing is downloaded to the user.
_UNSAFE = set(r'\/:*?"<>|')


def _tag(signature: str) -> str:
    return hashlib.sha1(signature.encode()).hexdigest()[:10]


def keep_path(video_id: int, ts_ms: int, signature: str) -> Path:
    return db.MOMENT_DIR / f"{video_id}_{ts_ms}_{_tag(signature)}.jpg"


def _write_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
    try:
        temp.write_bytes(data)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def ensure_keep(video_id: int, ts_ms: int, signature: str) -> Path | None:
    """The full-size copy of one moment, extracting it while the original still matches.
    None when there is no copy and the original no longer is the one the moment was saved on."""
    target = keep_path(video_id, ts_ms, signature)
    if target.is_file():
        return target
    try:
        video, current, ts = _moment_source(video_id, ts_ms)
    except (LookupError, ValueError):
        return None
    if current != signature:
        return None
    _write_atomic(target, _extract_jpeg(video["path"], ts, None, 2))
    return target


def _keeps_at(video_id: int, ts_ms: int) -> list[Path]:
    """Existing copies of moments saved at this time, newest moment first."""
    rows = db.query("SELECT source_signature FROM video_bookmarks WHERE video_id=? AND ts_ms=? "
                    "ORDER BY created_at DESC, id DESC", (video_id, ts_ms))
    return [path for path in (keep_path(video_id, ts_ms, r["source_signature"]) for r in rows)
            if path.is_file()]


def _thumb_from(source: Path, max_side: int) -> bytes:
    import io
    from PIL import Image
    with Image.open(source) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        out = io.BytesIO()
        img.save(out, "JPEG", quality=85)
        return out.getvalue()


def moment_thumbnail(video_id: int, ts_ms: int) -> Path:
    from . import video as video_mod
    side = int(video_mod.config()["thumb_max_side"])
    try:
        video, signature, ts = _moment_source(video_id, ts_ms)
    except ValueError:
        video = signature = None
    saved_here = signature is not None and bool(db.query(
        "SELECT 1 FROM video_bookmarks WHERE video_id=? AND ts_ms=? AND source_signature=?",
        (video_id, ts_ms, signature)))
    if not saved_here:
        # Original gone, or replaced by a file this moment was not saved on: the
        # full-size copy is the only thing that still shows what the user chose.
        keeps = _keeps_at(video_id, ts_ms)
        if keeps:
            target = _moment_dir() / f"{video_id}_{ts_ms}_{keeps[0].stem.rsplit('_', 1)[-1]}.jpg"
            if not target.is_file():
                _write_atomic(target, _thumb_from(keeps[0], side))
            return target
        if signature is None:
            raise ValueError("video is unavailable")
        if db.query("SELECT 1 FROM video_bookmarks WHERE video_id=? AND ts_ms=?", (video_id, ts_ms)):
            # Saved on an earlier version of the file and no copy: the replacement's
            # frame at this time would be a different picture under the moment's name.
            raise ValueError("original video changed")
        # No moment here at all (the player previews a time while nudging, before saving).
    target = _moment_dir() / f"{video_id}_{ts_ms}_{_tag(signature)}.jpg"
    if target.is_file():
        return target
    keep = keep_path(video_id, ts_ms, signature)
    data = _thumb_from(keep, side) if keep.is_file() else _extract_jpeg(video["path"], ts, side, 4)
    _write_atomic(target, data)
    return target


def _safe_name_part(text: str) -> str:
    return " ".join(
        "".join(
            " " if (c in _UNSAFE or c == ";" or ord(c) < 32 or ord(c) == 127) else c
            for c in (text or "")
        ).split()
    )


def _frame_name(video_path: str, ts_ms: int, label: str = "") -> str:
    minutes, rest = divmod(int(ts_ms), 60_000)
    stem = _safe_name_part(Path(video_path).stem) or "moment"
    name = f"{stem} {minutes:02d}m{rest // 1000:02d}s{rest % 1000:03d}"
    label = _safe_name_part(label)
    if label:
        name += f" {label[:60]}"
    return name + ".jpg"


def moment_frame(video_id: int, ts_ms: int) -> tuple[bytes, str]:
    """The exact frame at full resolution: the saved copy when there is one."""
    video = _video(video_id)
    keeps = _keeps_at(video_id, ts_ms)
    if keeps:
        return keeps[0].read_bytes(), _frame_name(video["path"], ts_ms)
    video, _signature_unused, ts = _moment_source(video_id, ts_ms)
    return _extract_jpeg(video["path"], ts, None, 2), _frame_name(video["path"], ts_ms)


def export(ids: list[int]) -> tuple[list[tuple[str, Path]], int]:
    """Files for the chosen moments as (name in the archive, saved copy), plus how many
    could not be exported (no copy and the original changed or is gone)."""
    wanted = sorted({int(i) for i in ids})
    if not wanted:
        return [], 0
    rows = util.query_in_chunks(
        "SELECT b.id, b.video_id, b.ts_ms, b.label, b.source_signature, v.path "
        "FROM video_bookmarks b JOIN videos v ON v.id=b.video_id "
        "WHERE b.id IN ({holes}) "
        "AND NOT EXISTS (SELECT 1 FROM minor_video_blocks mb WHERE mb.video_id=v.id AND mb.allowed=0)",
        wanted,
    )
    rows.sort(key=lambda r: (r["path"], r["ts_ms"], r["id"]))
    files: list[tuple[str, Path]] = []
    used: set[str] = set()
    skipped = len(wanted) - len(rows)
    for row in rows:
        try:
            source = ensure_keep(row["video_id"], row["ts_ms"], row["source_signature"])
        except ValueError:
            source = None
        if source is None:
            skipped += 1
            continue
        name = _frame_name(row["path"], row["ts_ms"], row["label"])
        stem, n = name[:-4], 2
        while name.lower() in used:
            name, n = f"{stem} ({n}).jpg", n + 1
        used.add(name.lower())
        files.append((name, source))
    return files, skipped


def _prune_moment_images(video_id: int) -> None:
    """Drop cached thumbnails and full-size copies that no longer match a saved moment."""
    rows = db.query("SELECT ts_ms, source_signature FROM video_bookmarks WHERE video_id=?", (video_id,))
    keep_ts = {row["ts_ms"] for row in rows}
    keep_names = {keep_path(video_id, row["ts_ms"], row["source_signature"]).name for row in rows}
    for path in _moment_dir().glob(f"{video_id}_*.jpg"):
        try:
            if int(path.name.split("_")[1]) not in keep_ts:
                path.unlink(missing_ok=True)
        except (IndexError, ValueError, OSError):
            continue
    for path in db.MOMENT_DIR.glob(f"{video_id}_*.jpg"):
        if path.name not in keep_names:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue


def prune_orphan_keeps() -> int:
    """Copies whose moment no longer exists at all (e.g. the video row was deleted)."""
    names = {keep_path(r["video_id"], r["ts_ms"], r["source_signature"]).name
             for r in db.query("SELECT video_id, ts_ms, source_signature FROM video_bookmarks")}
    removed = 0
    for path in db.MOMENT_DIR.glob("*.jpg"):
        if path.name not in names:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed
