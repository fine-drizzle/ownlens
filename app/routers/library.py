"""Library folders, stats, image content, filter presets, minor guard, and Lucky feed routes."""

import json
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import (
    collections,
    db,
    face,
    i18n,
    indexer,
    lucky,
    minor_guard,
    pose,
    search as search_mod,
    taste_sources,
    uploads,
)

router = APIRouter()


class DirIn(BaseModel):
    path: str


@router.get("/api/dirs")
def list_dirs():
    return indexer.list_directories()


def _native_pick_directory() -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        path = filedialog.askdirectory(parent=root, title=i18n.tr("選擇要加入索引的資料夾"))
    finally:
        root.destroy()
    return path or None


_PICK_DIR_LOCK = threading.Lock()


@router.post("/api/dirs/pick")
def pick_dir(request: Request):
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, i18n.tr("只能在執行這個程式的電腦上開啟資料夾選擇視窗"))
    with _PICK_DIR_LOCK:
        try:
            path = _native_pick_directory()
        except Exception as exc:
            raise HTTPException(
                500,
                i18n.tr("無法開啟資料夾選擇視窗,請改用手動輸入路徑:{reason}", reason=exc),
            )
    return {"path": path}


@router.post("/api/dirs")
def add_dir(body: DirIn):
    p = Path(body.path).expanduser()
    if not p.is_dir():
        raise HTTPException(400, f"not a directory: {p}")
    try:
        db.execute(
            "INSERT INTO directories(path, added_at) VALUES (?,?)",
            (str(p.resolve()), db.now()),
        )
    except Exception:
        raise HTTPException(409, "directory already added")
    return {"ok": True}


@router.delete("/api/dirs/{dir_id}")
def remove_dir(dir_id: int):
    db.execute("DELETE FROM directories WHERE id=?", (dir_id,))
    uploads.clear_default_if_matches(dir_id)
    search_mod.invalidate_embedding_cache()
    search_mod.invalidate_video_cache()
    pose.invalidate_cache()
    face.invalidate_similarity_cache()
    return {"ok": True}


@router.post("/api/index/start")
def index_start():
    job_id = indexer.start_scan()
    if job_id is None:
        raise HTTPException(409, "indexing already running")
    return {"ok": True, "job_id": job_id}


@router.get("/api/stats")
def stats():
    return indexer.library_stats()


@router.get("/api/images/{image_id}")
def image_detail(image_id: int):
    rows = db.query("SELECT * FROM images WHERE id=?", (image_id,))
    if not rows or minor_guard.is_blocked(image_id):
        raise HTTPException(404, "image not found")
    img = rows[0]
    labeled = {
        r["tag_id"]: r["value"]
        for r in db.query("SELECT tag_id, value FROM labels WHERE image_id=?", (image_id,))
    }
    scores = {
        r["tag_id"]: r["score"]
        for r in db.query("SELECT tag_id, score FROM scores WHERE image_id=?", (image_id,))
    }

    confirmed, suggested, pending = [], [], []
    for t in db.query(
        "SELECT id, name, parent_id, feature_space, kind FROM tags ORDER BY name"
    ):
        tid = t["id"]
        entry = {
            "tag_id": tid,
            "name": t["name"],
            "kind": t["kind"],
            "feature_space": t["feature_space"],
            "label": labeled.get(tid),
            "score": scores.get(tid),
        }
        if tid in labeled:
            confirmed.append(entry)
        elif tid in scores and scores[tid] >= 0.8:
            suggested.append(entry)
        elif tid in scores and 0.4 <= scores[tid] <= 0.7:
            pending.append(entry)
    return {
        "id": img["id"],
        "path": img["path"],
        "width": img["width"],
        "height": img["height"],
        "size": img["size"],
        "rating": img["rating"],
        "taken_at": img["taken_at"],
        "mtime": img["mtime"],
        "confirmed": confirmed,
        "suggested": suggested,
        "pending": pending,
        "pose": pose.image_pose_summary(image_id),
        "face": face.image_face_summary(image_id) if face.is_enabled() else None,
    }


@router.get("/api/thumb/{image_id}")
def thumb(image_id: int):
    if minor_guard.is_blocked(image_id):
        raise HTTPException(404, "thumbnail not found")
    status = db.query(
        """SELECT state FROM artifact_status
           WHERE entity_type='image' AND entity_id=?
             AND artifact='thumbnail' AND model=''""",
        (image_id,),
    )
    if status and status[0]["state"] != "ready":
        raise HTTPException(404, "thumbnail not ready")
    p = indexer.thumb_path(image_id)
    if not p.is_file():
        raise HTTPException(404, "thumbnail not found")
    return FileResponse(
        p,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, no-store, max-age=0", "Pragma": "no-cache"},
    )


@router.get("/api/file/{image_id}")
def full_file(image_id: int):
    rows = db.query("SELECT path FROM images WHERE id=?", (image_id,))
    if (
        not rows
        or minor_guard.is_blocked(image_id)
        or not Path(rows[0]["path"]).is_file()
    ):
        raise HTTPException(404, "file not found")
    return FileResponse(
        rows[0]["path"],
        headers={"Cache-Control": "private, no-store, max-age=0", "Pragma": "no-cache"},
    )


@router.get("/api/minor-guard")
def minor_guard_status(items: bool = False):
    out = minor_guard.summary()
    if items:
        out["items"] = minor_guard.blocked_items()
        out["video_items"] = minor_guard.blocked_video_items()
    return out


@router.post("/api/minor-guard/videos/{video_id}/allow")
def minor_guard_allow_video(video_id: int):
    if not minor_guard.allow_video(video_id):
        raise HTTPException(404, "not blocked")
    return {"ok": True, "video_id": video_id}


@router.post("/api/minor-guard/{image_id}/allow")
def minor_guard_allow(image_id: int):
    if not minor_guard.allow(image_id):
        raise HTTPException(404, "not blocked")
    return {"ok": True, "image_id": image_id}


@router.get("/api/filter-presets")
def get_filter_presets():
    return json.loads(db.get_setting("filter_presets", "[]"))


class FilterPresetIn(BaseModel):
    name: str
    config: dict


@router.post("/api/filter-presets")
def save_filter_preset(body: FilterPresetIn):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "empty preset name")
    presets = [
        p
        for p in json.loads(db.get_setting("filter_presets", "[]"))
        if p.get("name") != name
    ]
    presets.append({"name": name, "config": body.config})
    db.set_setting("filter_presets", json.dumps(presets, ensure_ascii=False))
    return {"ok": True, "count": len(presets)}


@router.delete("/api/filter-presets/{name}")
def delete_filter_preset(name: str):
    presets = [
        p
        for p in json.loads(db.get_setting("filter_presets", "[]"))
        if p.get("name") != name
    ]
    db.set_setting("filter_presets", json.dumps(presets, ensure_ascii=False))
    return {"ok": True}


@router.get("/api/homepage")
def homepage(limit: int = 24):
    return collections.homepage(limit=min(limit, 100))


@router.get("/api/explore/recent")
def explore_recent(limit: int = 18):
    return collections.explore_recent(limit=min(limit, 60))


@router.get("/api/explore/tag-covers")
def explore_tag_covers(ids: str = ""):
    parsed = []
    for part in ids.split(","):
        part = part.strip()
        if part.isdigit():
            parsed.append(int(part))
    return collections.explore_tag_covers(parsed)


@router.get("/api/lucky")
def lucky_page(
    limit: int = 24, seed: int | None = None, media: str = "all", exclude: str = ""
):
    skip = []
    for token in exclude.split(","):
        kind, _, raw = token.strip().partition(":")
        if kind in ("image", "video") and raw.isdigit():
            skip.append((kind, int(raw)))
    return lucky.lucky_page(limit=limit, seed=seed, media=media, exclude=skip)


@router.get("/api/lucky/sources")
def get_lucky_sources():
    return taste_sources.get_sources()


@router.put("/api/lucky/sources")
def update_lucky_sources(body: dict):
    try:
        return taste_sources.update_sources(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
