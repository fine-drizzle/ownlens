"""Manual media upload domain logic (Google Photos Web / Immich style).

Handles target directory resolution, upload preferences, filename sanitization,
extension/size classification, content validation, exact duplicate skipping,
atomic placement (with optional YYYY/MM date folders), and deferred collection
linking once background ``scan_index`` indexes the uploaded files.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

from . import db, hashing, i18n, indexer, video

_log = logging.getLogger(__name__)

MAX_IMAGE_UPLOAD_BYTES = 100 * 1024 * 1024        # 100 MB
MAX_VIDEO_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024   # 4 GB
MIN_FREE_DISK_HEADROOM = 16 * 1024 * 1024         # 16 MB

UPLOAD_DIR_SETTING = "upload_dir_id"
ORGANIZE_BY_DATE_SETTING = "upload_organize_by_date"
SKIP_DUPLICATES_SETTING = "upload_skip_duplicates"

WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})

_FORBIDDEN_CHARS_RE = re.compile(r'[\x00-\x1f<>:"/\\|?*]')
_MAX_STEM_LEN = 120

_PLACE_LOCK = threading.Lock()
# Maps content_hash -> (media_kind, path_str) for recently placed uploads
# before scan_index has persisted them into images/videos.
_RECENT_HASHES: dict[str, tuple[str, str]] = {}


class UploadError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def clear_recent_cache() -> None:
    with _PLACE_LOCK:
        _RECENT_HASHES.clear()


def default_upload_dir() -> Path:
    """Read db.UPLOAD_DIR dynamically so tests can monkeypatch it."""
    return db.UPLOAD_DIR


def _bool_setting(key: str, default: bool = True) -> bool:
    raw = db.get_setting(key)
    if raw is None:
        return default
    return raw == "1"


def organize_by_date_default() -> bool:
    return _bool_setting(ORGANIZE_BY_DATE_SETTING, True)


def skip_duplicates_default() -> bool:
    return _bool_setting(SKIP_DUPLICATES_SETTING, True)


def get_default_directory_id() -> int | None:
    raw = db.get_setting(UPLOAD_DIR_SETTING)
    if not raw or not str(raw).isdigit():
        return None
    dir_id = int(raw)
    rows = db.query("SELECT id FROM directories WHERE id=?", (dir_id,))
    return dir_id if rows else None


def set_default_directory_id(directory_id: int | None) -> int | None:
    if directory_id is None:
        db.set_setting(UPLOAD_DIR_SETTING, "")
        return None
    rows = db.query("SELECT id, path FROM directories WHERE id=?", (directory_id,))
    if not rows:
        raise UploadError(404, i18n.tr("找不到指定的資料夾。"))
    p = Path(rows[0]["path"])
    if not p.is_dir():
        raise UploadError(400, i18n.tr("目標資料夾目前無法存取：{path}", path=p))
    db.set_setting(UPLOAD_DIR_SETTING, str(directory_id))
    return directory_id


def clear_default_if_matches(directory_id: int) -> None:
    raw = db.get_setting(UPLOAD_DIR_SETTING)
    if raw and str(raw).isdigit() and int(raw) == directory_id:
        db.set_setting(UPLOAD_DIR_SETTING, "")


def _builtin_dir_id() -> int | None:
    try:
        resolved = str(default_upload_dir().resolve())
    except OSError:
        resolved = str(default_upload_dir())
    rows = db.query("SELECT id FROM directories WHERE path=?", (resolved,))
    return int(rows[0]["id"]) if rows else None


def _free_bytes_for(target: Path) -> int | None:
    probe = target
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            return None
        probe = parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return None


def check_free_space(target_root: Path, expected_bytes: int = 0) -> None:
    free = _free_bytes_for(target_root)
    if free is None:
        return
    needed = max(0, expected_bytes) + MIN_FREE_DISK_HEADROOM
    if free < needed:
        raise UploadError(507, i18n.tr("磁碟剩餘空間不足，無法儲存上傳檔案。"))


def get_upload_config() -> dict:
    builtin = default_upload_dir()
    try:
        builtin_resolved = builtin.resolve()
    except OSError:
        builtin_resolved = builtin
    default_id = get_default_directory_id()
    active_target = builtin_resolved
    if default_id is not None:
        rows = db.query("SELECT path FROM directories WHERE id=?", (default_id,))
        if rows:
            active_target = Path(rows[0]["path"])
    videos_on = video.is_enabled()
    return {
        "default_directory_id": default_id,
        "builtin_dir_path": str(builtin_resolved),
        "builtin_dir_id": _builtin_dir_id(),
        "directories": indexer.list_directories(),
        "organize_by_date": organize_by_date_default(),
        "skip_duplicates": skip_duplicates_default(),
        "videos_enabled": videos_on,
        "image_exts": sorted(indexer.IMAGE_EXTS),
        "video_exts": sorted(video.VIDEO_EXTS) if videos_on else [],
        "max_image_bytes": MAX_IMAGE_UPLOAD_BYTES,
        "max_video_bytes": MAX_VIDEO_UPLOAD_BYTES,
        "free_bytes": _free_bytes_for(active_target),
    }


def update_upload_config(
    *,
    directory_id: int | None = None,
    set_directory: bool = False,
    organize_by_date: bool | None = None,
    skip_duplicates: bool | None = None,
) -> dict:
    if set_directory:
        set_default_directory_id(directory_id)
    if organize_by_date is not None:
        db.set_setting(ORGANIZE_BY_DATE_SETTING, "1" if organize_by_date else "0")
    if skip_duplicates is not None:
        db.set_setting(SKIP_DUPLICATES_SETTING, "1" if skip_duplicates else "0")
    return get_upload_config()


def sanitize_filename(raw_name: str) -> tuple[str, str]:
    """Return ``(safe_stem, lower_ext)`` stripping any directory or invalid chars."""
    name = (raw_name or "").replace("\x00", "")
    # Handle both POSIX and Windows separators regardless of host OS.
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name or name in (".", ".."):
        return "upload", ""
    p = Path(name)
    ext = _FORBIDDEN_CHARS_RE.sub("", p.suffix.lower()).strip().rstrip(".")
    stem = _FORBIDDEN_CHARS_RE.sub("_", p.stem).strip(" .")
    if not stem:
        stem = "upload"
    if stem.upper() in WINDOWS_RESERVED_NAMES:
        stem = f"_{stem}"
    stem = stem[:_MAX_STEM_LEN].rstrip(" .") or "upload"
    if stem.upper() in WINDOWS_RESERVED_NAMES:
        stem = f"_{stem}"
    return stem, ext


def classify_extension(ext: str) -> tuple[str, int]:
    """Return ``(media_kind, max_bytes)`` or raise UploadError(400)."""
    norm = (ext or "").lower()
    if norm in indexer.IMAGE_EXTS:
        return "image", MAX_IMAGE_UPLOAD_BYTES
    if norm in video.VIDEO_EXTS:
        if not video.is_enabled():
            raise UploadError(400, i18n.tr("影片功能尚未啟用，請先到設定開啟影片支援。"))
        return "video", MAX_VIDEO_UPLOAD_BYTES
    raise UploadError(
        400,
        i18n.tr("不支援的檔案格式：{ext}", ext=norm or i18n.tr("無副檔名")),
    )


def resolve_target_directory(
    directory_id: int | None = None,
    *,
    use_builtin: bool = False,
) -> tuple[int, Path]:
    chosen_id = (
        directory_id
        if directory_id is not None
        else (None if use_builtin else get_default_directory_id())
    )
    if chosen_id is not None:
        rows = db.query("SELECT id, path FROM directories WHERE id=?", (chosen_id,))
        if not rows:
            raise UploadError(404, i18n.tr("找不到指定的資料夾。"))
        p = Path(rows[0]["path"])
        if not p.is_dir():
            raise UploadError(400, i18n.tr("目標資料夾目前無法存取：{path}", path=p))
        return int(rows[0]["id"]), p.resolve()
    builtin = default_upload_dir()
    builtin.mkdir(parents=True, exist_ok=True)
    resolved = builtin.resolve()
    resolved_str = str(resolved)
    db.execute(
        "INSERT OR IGNORE INTO directories(path, added_at) VALUES (?,?)",
        (resolved_str, db.now()),
    )
    rows = db.query("SELECT id FROM directories WHERE path=?", (resolved_str,))
    return int(rows[0]["id"]), resolved


def validate_collection_target(collection_id: int | None) -> dict | None:
    if collection_id is None:
        return None
    rows = db.query(
        "SELECT id, name, rule FROM collections WHERE id=?",
        (collection_id,),
    )
    if not rows:
        raise UploadError(404, i18n.tr("找不到指定的相簿。"))
    row = dict(rows[0])
    if row.get("rule"):
        raise UploadError(
            409,
            i18n.tr("智慧相簿的內容由規則決定，不能直接上傳到此相簿。"),
        )
    return row


def _find_existing_duplicate_unlocked(media: str, content_hash: str, size: int) -> dict | None:
    if media == "image":
        rows = db.query(
            "SELECT id, path FROM images WHERE content_hash=? AND missing=0 LIMIT 1",
            (content_hash,),
        )
        if rows:
            return {"id": int(rows[0]["id"]), "path": rows[0]["path"], "pending": False}
    elif media == "video":
        rows = db.query(
            "SELECT id, path FROM videos WHERE size=? AND missing=0",
            (size,),
        )
        for r in rows:
            p = Path(r["path"])
            if not p.is_file():
                continue
            try:
                if hashing.content_hash(p) == content_hash:
                    return {"id": int(r["id"]), "path": r["path"], "pending": False}
            except OSError:
                continue
    recent = _RECENT_HASHES.get(content_hash)
    if recent is not None:
        recent_media, recent_path = recent
        if recent_media == media and Path(recent_path).is_file():
            return {"id": None, "path": recent_path, "pending": True}
        _RECENT_HASHES.pop(content_hash, None)
    return None


def find_existing_duplicate(media: str, content_hash: str, size: int) -> dict | None:
    with _PLACE_LOCK:
        return _find_existing_duplicate_unlocked(media, content_hash, size)


def validate_and_inspect_temp(tmp_path: Path, media: str) -> dict:
    if media == "image":
        try:
            with Image.open(tmp_path) as img:
                taken_at = hashing.extract_taken_at(img)
                img.load()
                width, height = img.size
        except Exception:
            raise UploadError(
                400,
                i18n.tr("無法讀取這個圖片檔，可能已損毀或不是支援的格式。"),
            )
        return {
            "width": int(width),
            "height": int(height),
            "duration": None,
            "taken_at": taken_at,
        }
    info = video.probe(str(tmp_path))
    if info is None:
        raise UploadError(
            400,
            i18n.tr("無法讀取這個影片檔，可能已損毀或不是支援的格式。"),
        )
    return {
        "width": info.get("width"),
        "height": info.get("height"),
        "duration": info.get("duration"),
        "taken_at": None,
    }


def _sane_last_modified_sec(last_modified_ms: int | None) -> float | None:
    if last_modified_ms is None:
        return None
    try:
        ms = float(last_modified_ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ms) or ms <= 0:
        return None
    max_ms = (time.time() + 86400.0) * 1000.0
    if ms > max_ms:
        return None
    return ms / 1000.0


def _pick_date_subdir(taken_at: str | None, last_modified_ms: int | None) -> tuple[str, str]:
    if taken_at:
        try:
            dt = datetime.fromisoformat(taken_at)
            return f"{dt.year:04d}", f"{dt.month:02d}"
        except ValueError:
            pass
    sec = _sane_last_modified_sec(last_modified_ms)
    if sec is not None:
        dt = datetime.fromtimestamp(sec)
        return f"{dt.year:04d}", f"{dt.month:02d}"
    now = datetime.now()
    return f"{now.year:04d}", f"{now.month:02d}"


def _place_file_unlocked(
    tmp_path: Path,
    target_root: Path,
    stem: str,
    ext: str,
    *,
    organize_by_date: bool,
    taken_at: str | None,
    last_modified_ms: int | None,
) -> Path:
    root_resolved = target_root.resolve()
    if organize_by_date:
        year, month = _pick_date_subdir(taken_at, last_modified_ms)
        dest_dir = root_resolved / year / month
    else:
        dest_dir = root_resolved
    dest_dir.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        candidate_name = f"{stem}{ext}" if index == 0 else f"{stem} ({index}){ext}"
        dest = dest_dir / candidate_name
        if not dest.exists():
            break
        index += 1
    dest_resolved = dest.resolve()
    if not dest_resolved.is_relative_to(root_resolved):
        raise UploadError(400, i18n.tr("無效的檔案名稱。"))
    os.replace(tmp_path, dest_resolved)
    sec = _sane_last_modified_sec(last_modified_ms)
    if sec is not None:
        try:
            os.utime(dest_resolved, (sec, sec))
        except OSError:
            pass
    return dest_resolved


def place_file(
    tmp_path: Path,
    target_root: Path,
    stem: str,
    ext: str,
    *,
    organize_by_date: bool,
    taken_at: str | None,
    last_modified_ms: int | None,
) -> Path:
    with _PLACE_LOCK:
        return _place_file_unlocked(
            tmp_path,
            target_root,
            stem,
            ext,
            organize_by_date=organize_by_date,
            taken_at=taken_at,
            last_modified_ms=last_modified_ms,
        )


def link_existing_to_collection(collection_id: int, media: str, media_id: int) -> bool:
    if media == "video":
        added = db.execute_rowcount(
            "INSERT OR IGNORE INTO collection_video_items(collection_id, video_id, added_at) "
            "VALUES (?,?,?)",
            (collection_id, media_id, db.now()),
        ) > 0
    else:
        added = db.execute_rowcount(
            "INSERT OR IGNORE INTO collection_items(collection_id, image_id, added_at) "
            "VALUES (?,?,?)",
            (collection_id, media_id, db.now()),
        ) > 0
    if added:
        try:
            from . import collection_recommender
            collection_recommender.reconcile_all(follow_up=True)
        except Exception:
            _log.exception("could not schedule album recommendations after upload link")
    return added


def queue_collection_link(path: Path, collection_id: int) -> None:
    db.execute(
        "INSERT OR IGNORE INTO pending_upload_collections(path, collection_id, created_at) "
        "VALUES (?,?,?)",
        (str(path), collection_id, db.now()),
    )


def apply_pending_collections() -> int:
    """Attach newly indexed uploaded files to their requested manual albums."""
    rows = db.query("SELECT path, collection_id FROM pending_upload_collections")
    if not rows:
        return 0
    linked = 0
    now = db.now()
    for row in rows:
        raw_path = row["path"]
        collection_id = int(row["collection_id"])
        img = db.query(
            """SELECT i.id, i.indexed_at,
                      EXISTS (SELECT 1 FROM minor_blocks mb
                              WHERE mb.image_id=i.id AND mb.allowed=0) AS blocked
               FROM images i
               WHERE i.path=? AND i.missing=0
               LIMIT 1""",
            (raw_path,),
        )
        if img:
            if img[0]["blocked"]:
                db.execute(
                    "DELETE FROM pending_upload_collections WHERE path=? AND collection_id=?",
                    (raw_path, collection_id),
                )
                continue
            if img[0]["indexed_at"] is not None:
                linked += int(
                    db.execute_rowcount(
                        "INSERT OR IGNORE INTO collection_items"
                        "(collection_id, image_id, added_at) VALUES (?,?,?)",
                        (collection_id, int(img[0]["id"]), now),
                    ) > 0
                )
                db.execute(
                    "DELETE FROM pending_upload_collections WHERE path=? AND collection_id=?",
                    (raw_path, collection_id),
                )
                continue
            # Keep pending until indexed_at is populated.
            continue

        vid = db.query(
            """SELECT v.id,
                      EXISTS (SELECT 1 FROM minor_video_blocks mv
                              WHERE mv.video_id=v.id AND mv.allowed=0) AS blocked
               FROM videos v
               WHERE v.path=? AND v.missing=0
               LIMIT 1""",
            (raw_path,),
        )
        if vid:
            if not vid[0]["blocked"]:
                linked += int(
                    db.execute_rowcount(
                        "INSERT OR IGNORE INTO collection_video_items"
                        "(collection_id, video_id, added_at) VALUES (?,?,?)",
                        (collection_id, int(vid[0]["id"]), now),
                    ) > 0
                )
            db.execute(
                "DELETE FROM pending_upload_collections WHERE path=? AND collection_id=?",
                (raw_path, collection_id),
            )
            continue

        # Blocked files are flipped to missing=1 so they disappear from the
        # active queries above; also drop stale entries whose file is gone.
        blocked_img = db.query(
            """SELECT 1 FROM images i
               JOIN minor_blocks mb ON mb.image_id=i.id AND mb.allowed=0
               WHERE i.path=? LIMIT 1""",
            (raw_path,),
        )
        blocked_vid = db.query(
            """SELECT 1 FROM videos v
               JOIN minor_video_blocks mv ON mv.video_id=v.id AND mv.allowed=0
               WHERE v.path=? LIMIT 1""",
            (raw_path,),
        )
        if blocked_img or blocked_vid or not Path(raw_path).is_file():
            db.execute(
                "DELETE FROM pending_upload_collections WHERE path=? AND collection_id=?",
                (raw_path, collection_id),
            )
    return linked


def finalize_uploaded_temp(
    *,
    tmp_path: Path,
    target_root: Path,
    directory_id: int,
    stem: str,
    ext: str,
    media: str,
    size: int,
    content_hash: str,
    collection_id: int | None,
    organize_by_date: bool,
    skip_duplicates: bool,
    last_modified_ms: int | None,
    auto_index: bool,
) -> dict:
    # Validate outside the placement lock so slow Pillow/ffmpeg probes don't stall
    # unrelated uploads.
    info = validate_and_inspect_temp(tmp_path, media)
    with _PLACE_LOCK:
        if skip_duplicates:
            existing = _find_existing_duplicate_unlocked(media, content_hash, size)
            if existing is not None:
                added_to_collection = False
                if collection_id is not None:
                    if existing["id"] is not None:
                        added_to_collection = link_existing_to_collection(
                            collection_id, media, existing["id"]
                        )
                    else:
                        queue_collection_link(Path(existing["path"]), collection_id)
                        added_to_collection = True
                return {
                    "ok": True,
                    "status": "duplicate",
                    "media": media,
                    "filename": Path(existing["path"]).name,
                    "path": existing["path"],
                    "existing_id": existing["id"],
                    "directory_id": directory_id,
                    "content_hash": content_hash,
                    "size": size,
                    "width": info["width"],
                    "height": info["height"],
                    "duration": info["duration"],
                    "added_to_collection": added_to_collection,
                    "job_id": None,
                }
        dest = _place_file_unlocked(
            tmp_path,
            target_root,
            stem,
            ext,
            organize_by_date=organize_by_date,
            taken_at=info["taken_at"],
            last_modified_ms=last_modified_ms,
        )
        _RECENT_HASHES[content_hash] = (media, str(dest))

    collection_pending = False
    if collection_id is not None:
        queue_collection_link(dest, collection_id)
        collection_pending = True

    job_id = indexer.request_scan() if auto_index else None
    return {
        "ok": True,
        "status": "uploaded",
        "media": media,
        "filename": dest.name,
        "path": str(dest),
        "existing_id": None,
        "directory_id": directory_id,
        "content_hash": content_hash,
        "size": size,
        "width": info["width"],
        "height": info["height"],
        "duration": info["duration"],
        "taken_at": info["taken_at"],
        "collection_pending": collection_pending,
        "job_id": job_id,
    }
