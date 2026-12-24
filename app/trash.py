"""App 自己管的回收桶:刪掉的原檔先搬到 ``data/trash/``,可以列、可以還原,
過了保留期才真的交給系統資源回收筒。

跟 ``app/maintenance.py`` 的分工要很清楚:那個模組只清衍生資料(縮圖、向量、
分數),**永遠不碰使用者的原檔**;這個模組是唯一會移動原檔的地方。兩件事混在
一起會讓「清快取」這種看起來無害的動作變得有危險,所以刻意分成兩個檔案。

為什麼是 move 而不是直接 ``send2trash``:
  - Windows 資源回收筒沒有可靠的程式化還原介面,丟進去就等於還原要靠使用者自己
    去桌面上找。既然這個 app 的刪除是批次的(選 30 張一次丟),沒有「還原」就
    等於沒有安全網。
  - 搬到自己的目錄後,才有辦法做保留天數與「一鍵全部還原」。

為什麼清空時還是走 ``send2trash`` 而不是 ``unlink``:這是使用者的照片。App 的
保留期只是第一道網子,最後一道仍然應該是作業系統的資源回收筒 —— 就算使用者
在這裡按了「清空」,他還有一次反悔的機會。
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

# 保留天數。超過就在下一次「啟動」或「打開回收桶」時被清掉。
RETENTION_DAYS = 30
_log = logging.getLogger(__name__)


def _trash_dir() -> Path:
    """每次都重讀 ``db.TRASH_DIR``:測試會 monkeypatch 它,模組層的常數會失效。"""
    d = db.TRASH_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def _parse_ts(raw: str) -> datetime:
    """``db.now()`` 寫的是帶時區的 ISO;舊資料或人工塞的值可能沒有時區,
    當成 UTC 處理,免得跟 ``datetime.now(timezone.utc)`` 相減時炸掉。"""
    try:
        ts = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        # 解析不出來的時間戳當成「剛剛」——寧可晚一點過期,也不要因為一個壞
        # 欄位就把使用者的照片提早送走。
        return datetime.now(timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts


def _days_left(deleted_at: str, now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    remaining = (_parse_ts(deleted_at) + timedelta(days=RETENTION_DAYS)) - now
    # 無條件進位:剩 0.3 天要顯示「1 天」,顯示 0 應該只代表「今天就會被清掉」。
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


# ---------- 丟進回收桶 ----------

# 照片與影片共用同一條路徑,差別只有「查哪一張表」。所以差別寫成一張對照表,
# 而不是把整個搬檔流程複製第二份 —— 複製出來的那份遲早會跟原本的不一樣,
# 而這裡不一樣的代價是使用者的原檔。
#
# 影片被丟進回收桶時,``data/transcodes/{id}.mp4`` 這種衍生檔**刻意留著**:
# 它重算得回來,但留著能讓「丟錯了、馬上還原」不必重轉一次檔。真的要清是
# ``app/maintenance.py`` 的事,那裡才是負責衍生資料的地方。
_KINDS = {
    "image": {"table": "images", "noun": "照片"},
    "video": {"table": "videos", "noun": "影片"},
}


def _trash_media(kind: str, media_ids: list[int], include_undo: bool) -> dict:
    """把原檔搬進回收桶。回傳 ``{"trashed": [...], "failed": [...]}``。

    找不到的 id 直接跳過(不算失敗)——沿用舊 ``/api/trash`` 的行為:
    前端常常送一批 id,其中某些已經在別處被移除了,那不是錯誤。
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
            # uuid 前綴避免不同資料夾的同名檔在回收桶裡撞在一起;保留原檔名是
            # 為了讓使用者就算資料庫壞了,直接翻 data/trash/ 也認得出是哪個檔。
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


# ---------- 列表 ----------

def _video_durations(video_ids: list[int]) -> dict[int, float]:
    """{video_id: 秒數}。一次查完,不要在列表迴圈裡逐筆打資料庫。"""
    if not video_ids:
        return {}
    unique_ids = list(dict.fromkeys(int(v) for v in video_ids))
    return {
        r["id"]: r["duration"]
        for r in util.query_in_chunks("SELECT id, duration FROM videos WHERE id IN ({holes})", unique_ids)
    }


def list_items() -> dict:
    """回收桶內容,新到舊。

    順便修掉「檔案被人手動從 data/trash/ 刪掉,但資料庫還記著」的狀態:那一列
    已經沒有任何用處(還原不了、清空也沒東西可清),留著只會讓使用者一直看到
    一個按了就失敗的項目。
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
            # 只有影片有;照片是 None。前端靠 kind 決定縮圖要打哪一支 API,
            # duration 只是卡片上的長度徽章。
            "duration": durations.get(r["ref_id"]) if r["kind"] == "video" else None,
            "deleted_at": r["deleted_at"],
            "days_left": _days_left(r["deleted_at"]),
        })
    for chunk in util.in_batches(orphaned):
        db.execute(f"DELETE FROM trash_items WHERE id IN ({','.join('?' * len(chunk))})",
                   tuple(chunk))
    return {"items": items, "total": len(items), "total_size": total_size,
            "retention_days": RETENTION_DAYS}


# ---------- 還原 ----------

def _restore_one(row) -> None:
    """還原單一項目;失敗時丟 ``ValueError``,訊息會原封不動送到前端。"""
    dest_dir = _trash_dir()
    stored = dest_dir / row["stored_name"]
    original = Path(row["original_path"])
    if not stored.is_file():
        # 檔案已經不在回收桶裡:留著這一列只會一直失敗,直接清掉。
        db.execute("DELETE FROM trash_items WHERE id=? AND stored_name=?",
                   (row["id"], row["stored_name"]))
        raise ValueError(tr("回收桶裡已經找不到這個檔案,項目已從清單移除"))
    if not original.parent.is_dir():
        raise ValueError(tr("原資料夾已不存在:{path}", path=original.parent))
    if original.exists():
        # 絕不覆蓋:那個位置現在的檔案有可能是使用者後來放的新檔。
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


# ---------- 清空與到期 ----------

def _drop_rows(rows) -> int:
    """把這些項目的檔案送進系統資源回收筒,再刪列。

    送不進去(檔案被鎖住、權限不足)就把那一列留著,下次再試 —— 刪了列卻留著
    檔案,等於在 data/trash/ 裡養出一堆沒人認得的孤兒檔。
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
    """清掉超過 ``RETENTION_DAYS`` 的項目,回傳清掉幾個。

    在啟動時與每次打開回收桶時各跑一次:啟動時跑,是為了讓長期不開回收桶的人
    也會真的釋放空間;打開時跑,是為了讓使用者看到的清單不會有已經過期的項目。
    """
    now = datetime.now(timezone.utc)
    rows = [r for r in db.query("SELECT id, stored_name, deleted_at FROM trash_items")
            if _parse_ts(r["deleted_at"]) + timedelta(days=RETENTION_DAYS) <= now]
    if not rows:
        return 0
    return _drop_rows(rows)
