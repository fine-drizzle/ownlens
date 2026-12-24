"""Replay lists reference human bookmarks; membership never trains a model."""
from . import db, video_bookmarks


def list_all():
    return {"items": [get(r["id"], include_items=False) for r in
                       db.query("SELECT id FROM replay_lists ORDER BY updated_at DESC,id DESC")]}


def get(list_id: int, include_items=True):
    rows = db.query("SELECT * FROM replay_lists WHERE id=?", (list_id,))
    if not rows:
        raise LookupError("replay list not found")
    result = dict(rows[0])
    result["bookmark_ids"] = [r["bookmark_id"] for r in db.query(
        "SELECT rli.bookmark_id FROM replay_list_items rli "
        "JOIN video_bookmarks b ON b.id = rli.bookmark_id "
        "WHERE rli.list_id=? "
        "AND NOT EXISTS (SELECT 1 FROM minor_video_blocks mb WHERE mb.video_id=b.video_id AND mb.allowed=0) "
        "ORDER BY rli.position", (list_id,))]
    if include_items:
        # Resolve live records on every read, not hidden media/timestamp copies.
        by_id = {}
        per_video = {}
        for bookmark_id in result["bookmark_ids"]:
            row = db.query("SELECT video_id FROM video_bookmarks WHERE id=?", (bookmark_id,))
            if row:
                vid = row[0]["video_id"]
                if vid not in per_video:
                    per_video[vid] = ({b["id"]: b for b in video_bookmarks.list_bookmarks(vid)["items"]},
                        db.query("SELECT path,duration,width,height,mtime FROM videos WHERE id=?", (vid,)))
                bookmarks, videos = per_video[vid]
                if bookmark_id not in bookmarks or not videos:
                    continue
                item, video = bookmarks[bookmark_id], videos[0]
                item.update(video_id=vid, video={"video_id": vid, "type": "video",
                    "name": video["path"].replace("\\", "/").rsplit("/", 1)[-1],
                    **{key: video[key] for key in ("duration", "width", "height", "mtime")}})
                by_id[bookmark_id] = item
        result["items"] = [by_id[i] for i in result["bookmark_ids"] if i in by_id]
    return result


def save(name, bookmark_ids, list_id=None, revision=None):
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 200:
        raise ValueError("list name must contain 1 to 200 characters")
    if (not isinstance(bookmark_ids, list) or len(bookmark_ids) > 1000 or
            any(type(i) is not int or i <= 0 for i in bookmark_ids) or
            len(set(bookmark_ids)) != len(bookmark_ids)):
        raise ValueError("provide at most 1000 unique bookmark IDs")
    with db.transaction():
        for bookmark_id in bookmark_ids:
            if not db.query("SELECT 1 FROM video_bookmarks WHERE id=?", (bookmark_id,)):
                raise ValueError("a bookmark was removed; reload the queue")
        stamp = db.now()
        if list_id is None:
            list_id = db.execute("INSERT INTO replay_lists(name,created_at,updated_at) VALUES (?,?,?)",
                                 (name.strip(), stamp, stamp))
        else:
            get(list_id, include_items=False)
            if revision is None or db.execute_rowcount(
                "UPDATE replay_lists SET name=?,revision=revision+1,updated_at=? WHERE id=? AND revision=?",
                (name.strip(), stamp, list_id, revision)) != 1:
                raise video_bookmarks.BookmarkConflict("list was edited elsewhere; reload before saving")
            db.execute("DELETE FROM replay_list_items WHERE list_id=?", (list_id,))
        for pos, bookmark_id in enumerate(bookmark_ids):
            db.execute("INSERT INTO replay_list_items(list_id,bookmark_id,position) VALUES (?,?,?)",
                       (list_id, bookmark_id, pos))
    return get(list_id)


def remove(list_id):
    get(list_id, include_items=False)
    db.execute("DELETE FROM replay_lists WHERE id=?", (list_id,))
    return {"ok": True}
