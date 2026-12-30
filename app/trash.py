"""App-managed trash: deleted originals are moved to ``data/trash/`` where they
can be listed and restored, and only sent to the OS Recycle Bin after the
retention period expires.

Responsibility split with ``app/maintenance.py``: that module only cleans
derived data (thumbnails, vectors, scores) and **never touches user originals**.
This module is the only place that moves original files, keeping cache cleanup
safe from accidental data loss.

Why move instead of calling ``send2trash`` directly:
  - Windows Recycle Bin has no reliable programmatic restore API; once sent
    there, users must restore files manually. Since deletions here are batched,
    lacking undo/restore would leave no safety net.
  - Keeping files in ``data/trash/`` enables retention windows and one-click
    restore-all.

Why emptying still uses ``send2trash`` instead of ``unlink``: these are user
photos. The app retention period is the first safety net; the OS Recycle Bin
remains the last line of defense even after the user clicks Empty.
"""
import logging
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import send2trash

from . import db, util
from .i18n import tr

# Retention period in days. Expired items are purged on startup or when opening trash.
RETENTION_DAYS = 30
_log = logging.getLogger(__name__)


def _trash_dir() -> Path:
    """Re-read ``db.TRASH_DIR`` each time so tests can monkeypatch it safely."""
    d = db.TRASH_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _parse_ts(raw: str) -> datetime:
    """``db.now()`` writes timezone-aware ISO strings; treat naive legacy or
    manual timestamps as UTC so subtraction with ``datetime.now(timezone.utc)``
    never raises."""
    try:
        ts = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        # Treat unparseable timestamps as "just now" so bad data never purges
        # user photos early.
        return datetime.now(timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts


def _days_left(deleted_at: str, now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    remaining = (_parse_ts(deleted_at) + timedelta(days=RETENTION_DAYS)) - now
    # Round up: 0.3 days left displays as 1 day; 0 means eligible for purge today.
    return max(0, math.ceil(remaining.total_seconds() / 86400.0))


def _media_availability_changed() -> None:
    """Refresh derived data that depends on which media are present."""
    from . import collection_recommender, face, pose, search as search_mod

    search_mod.invalidate_embedding_cache()
    search_mod.invalidate_video_cache()
    pose.invalidate_cache()
    face.invalidate_similarity_cache()
    try:
        collection_recommender.reconcile_all(follow_up=True)
    except Exception:
        # The media move is already committed and still needs an undo response.
        _log.exception("could not schedule album recommendations after a trash change")


# ---------- Moving to trash ----------

# Photos and videos share one code path, differing only in table name. Keep the
# difference in a lookup table instead of duplicating move/rollback logic.
#
# Derived files such as ``data/transcodes/{id}.mp4`` are intentionally kept when
# a video is trashed so an immediate restore does not require re-transcoding.
# Cleaning derived artifacts belongs to ``app/maintenance.py``.
_KINDS = {
    "image": {"table": "images", "noun": "照片"},
    "video": {"table": "videos", "noun": "影片"},
}


def _trash_media(kind: str, media_ids: list[int], include_undo: bool) -> dict:
    """Move original files into trash. Returns ``{"trashed": [...], "failed": [...]}``.

    Missing IDs are skipped (not treated as errors), matching legacy ``/api/trash``
    behavior when the frontend submits a batch containing already-removed items.
    """
    table = _KINDS[kind]["table"]
    trashed: list[int] = []
    failed: list[dict] = []
    undo_items: list[dict] = []
    dest_dir = _trash_dir()
    for media_id in media_ids:
        rows = db.query(f"SELECT path, size FROM {table} WHERE id=?", (media_id,))
        if not rows:
            continue
        src = Path(rows[0]["path"])
        try:
            if not src.is_file():
                raise FileNotFoundError(tr("檔案不存在:{path}", path=src))
            # UUID prefix prevents collisions between same-named files from
            # different folders; keeping the original filename makes files
            # recognizable when browsing data/trash/ directly.
            stored_name = f"{uuid4().hex[:12]}__{src.name}"
            stored = dest_dir / stored_name
            shutil.move(str(src), str(stored))
            try:
                with db.transaction():
                    item_id = db.execute(
                        "INSERT INTO trash_items(kind, ref_id, original_path, stored_name, "
                        "size, deleted_at) VALUES (?,?,?,?,?,?)",
                        (kind, media_id, str(src), stored_name, rows[0]["size"], db.now()))
                    db.execute(f"UPDATE {table} SET missing=1 WHERE id=?", (media_id,))
            except Exception as db_exc:
                try:
                    shutil.move(str(stored), str(src))
                except Exception as rollback_exc:
                    raise RuntimeError(
                        tr("資料庫更新失敗,且檔案無法移回原位；檔案仍在 {path}: {reason}",
                           path=stored, reason=rollback_exc)) from db_exc
                raise
            trashed.append(media_id)
            if include_undo:
                undo_items.append({"id": item_id, "stored_name": stored_name, "kind": kind, "ref_id": media_id})
        except Exception as exc:
            failed.append({"id": media_id, "error": str(exc)})
    if trashed:
        _media_availability_changed()
    result = {"trashed": trashed, "failed": failed}
    if include_undo:
        result["undo_items"] = undo_items
    return result


def trash_images(image_ids: list[int], *, include_undo: bool = False) -> dict:
    return _trash_media("image", image_ids, include_undo)


def trash_videos(video_ids: list[int], *, include_undo: bool = False) -> dict:
    return _trash_media("video", video_ids, include_undo)


# ---------- Listing ----------

def _video_durations(video_ids: list[int]) -> dict[int, float]:
    """{video_id: seconds}, fetched in one batched query."""
    if not video_ids:
        return {}
    unique_ids = list(dict.fromkeys(int(v) for v in video_ids))
    return {
        r["id"]: r["duration"]
        for r in util.query_in_chunks("SELECT id, duration FROM videos WHERE id IN ({holes})", unique_ids)
    }


def list_items() -> dict:
    """Trash contents, newest first.

    Also prunes DB rows whose file was manually deleted from ``data/trash/``:
    those entries cannot be restored or emptied and would only produce failing
    buttons in the UI.
    """
    dest_dir = _trash_dir()
    rows = db.query(
        "SELECT id, kind, ref_id, original_path, stored_name, size, deleted_at "
        "FROM trash_items ORDER BY deleted_at DESC, id DESC")
    items: list[dict] = []
    orphaned: list[int] = []
    total_size = 0
    durations = _video_durations([r["ref_id"] for r in rows if r["kind"] == "video"])
    for r in rows:
        if not (dest_dir / r["stored_name"]).is_file():
            orphaned.append(r["id"])
            continue
        size = r["size"]
        total_size += int(size or 0)
        items.append({
            "id": r["id"],
            "kind": r["kind"],
            "ref_id": r["ref_id"],
            "name": util.basename(r["original_path"]),
            "original_path": r["original_path"],
            "size": size,
            # Videos only (None for photos). Used for the duration badge on cards;
            # the frontend picks the thumbnail endpoint from ``kind``.
            "duration": durations.get(r["ref_id"]) if r["kind"] == "video" else None,
            "deleted_at": r["deleted_at"],
            "days_left": _days_left(r["deleted_at"]),
        })
    for chunk in util.in_batches(orphaned):
        db.execute(f"DELETE FROM trash_items WHERE id IN ({','.join('?' * len(chunk))})",
                   tuple(chunk))
    return {"items": items, "total": len(items), "total_size": total_size,
            "retention_days": RETENTION_DAYS}


# ---------- Restoring ----------

def _restore_one(row) -> None:
    """Restore a single item; raises ``ValueError`` with a user-facing message on failure."""
    dest_dir = _trash_dir()
    stored = dest_dir / row["stored_name"]
    original = Path(row["original_path"])
    if not stored.is_file():
        # File is already gone from trash: drop the stale row instead of failing repeatedly.
        db.execute("DELETE FROM trash_items WHERE id=? AND stored_name=?",
                   (row["id"], row["stored_name"]))
        raise ValueError(tr("回收桶裡已經找不到這個檔案,項目已從清單移除"))
    if not original.parent.is_dir():
        raise ValueError(tr("原資料夾已不存在:{path}", path=original.parent))
    if original.exists():
        # Never overwrite: a file at the original path may be newer user data.
        raise ValueError(tr("原位置已經有檔案了,沒有覆蓋:{path}", path=original))
    table = _KINDS[row["kind"]]["table"] if row["kind"] in _KINDS else None
    if table is None:
        raise ValueError(tr("不認得的項目種類:{kind}", kind=row['kind']))
    shutil.move(str(stored), str(original))
    try:
        with db.transaction():
            db.execute(f"UPDATE {table} SET missing=0 WHERE id=?", (row["ref_id"],))
            db.execute("DELETE FROM trash_items WHERE id=? AND stored_name=?",
                       (row["id"], row["stored_name"]))
    except Exception as db_exc:
        try:
            shutil.move(str(original), str(stored))
        except Exception as rollback_exc:
            raise RuntimeError(
                tr("資料庫更新失敗,且檔案無法移回 App 回收桶；檔案仍在 {path}: {reason}",
                   path=original, reason=rollback_exc)) from db_exc
        raise


def restore(ids: list[int], expected_names: dict[int, str] | None = None) -> dict:
    restored: list[int] = []
    failed: list[dict] = []
    for item_id in ids:
        rows = db.query(
            "SELECT id, kind, ref_id, original_path, stored_name FROM trash_items WHERE id=?",
            (item_id,))
        if not rows or (expected_names is not None and rows[0]["stored_name"] != expected_names.get(item_id)):
            error = {"id": item_id, "error": tr("回收桶裡沒有這個項目")}
            if expected_names is not None:
                error["retryable"] = False
            failed.append(error)
            continue
        try:
            _restore_one(rows[0])
            restored.append(item_id)
        except Exception as exc:
            failed.append({"id": item_id, "error": str(exc)})
    if restored:
        _media_availability_changed()
    return {"restored": restored, "failed": failed}


def restore_all() -> dict:
    ids = [r["id"] for r in db.query("SELECT id FROM trash_items ORDER BY id")]
    return restore(ids)


# ---------- Emptying and expiration ----------

def _drop_rows(rows) -> int:
    """Send each item's file to the OS Recycle Bin, then delete its DB row.

    Rows whose file cannot be sent (locked, permission error) are kept for the
    next attempt so orphaned files never accumulate in ``data/trash/``.
    """
    dest_dir = _trash_dir()
    removed = 0
    for r in rows:
        path = dest_dir / r["stored_name"]
        try:
            if path.is_file():
                send2trash.send2trash(str(path))
        except Exception:
            continue
        db.execute("DELETE FROM trash_items WHERE id=?", (r["id"],))
        removed += 1
    return removed


def empty() -> dict:
    rows = db.query("SELECT id, stored_name FROM trash_items")
    return {"removed": _drop_rows(rows)}


def purge_expired() -> int:
    """Purge items older than ``RETENTION_DAYS`` and return the count removed.

    Runs both at startup (so space is reclaimed even if the user never opens
    trash) and whenever the trash view is opened (so expired items never appear).
    """
    now = datetime.now(timezone.utc)
    rows = [r for r in db.query("SELECT id, stored_name, deleted_at FROM trash_items")
            if _parse_ts(r["deleted_at"]) + timedelta(days=RETENTION_DAYS) <= now]
    if not rows:
        return 0
    return _drop_rows(rows)
