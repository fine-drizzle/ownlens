"""Video bookmarks (moments), replay lists, moment exports, and moment sync routes."""

import tempfile
import zipfile
from datetime import date
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, StrictBool, StrictInt
from starlette.background import BackgroundTask

from .. import i18n, moment_sync, replay_lists, video_bookmarks

router = APIRouter()


class VideoBookmarkIn(BaseModel):
    ts: float
    label: str = ""
    source_signature: str | None = None


class VideoBookmarkPatchIn(BaseModel):
    label: str | None = None
    ts: float | None = None
    source_signature: str | None = None
    start_ms: StrictInt | None = None
    end_ms: StrictInt | None = None
    revision: StrictInt | None = None
    use_for_recommendation: StrictBool | None = None


class ReplayListIn(BaseModel):
    name: str
    bookmark_ids: list[StrictInt]
    revision: StrictInt | None = None


class MomentUndoIn(BaseModel):
    token: str


class MomentRebindIn(BaseModel):
    revision: StrictInt
    source_signature: str


class MomentExportIn(BaseModel):
    ids: list[int]


def _bookmark_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except video_bookmarks.BookmarkConflict as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


def _attachment(name: str) -> str:
    ascii_name = (
        name.encode("ascii", "replace").decode().replace("?", "_").replace('"', "_")
    )
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"


@router.get("/api/video-bookmarks")
def list_all_video_bookmarks(
    q: str = "", sort: str = "recent", limit: int = 200,
    offset: int = 0, content: bool = False,
):
    return video_bookmarks.list_all(
        q=q, sort=sort, limit=limit, offset=offset, content=content
    )


@router.post("/api/video-bookmarks/export")
def export_video_bookmarks(body: MomentExportIn):
    if not body.ids or len(body.ids) > 5000:
        raise HTTPException(400, "choose between 1 and 5000 moments")
    files, skipped = video_bookmarks.export(body.ids)
    if not files:
        raise HTTPException(409, "none of these moments can be exported")
    headers = {
        "Cache-Control": "private, no-store",
        "X-Moments-Skipped": str(skipped),
        "Access-Control-Expose-Headers": "X-Moments-Skipped",
    }
    if len(files) == 1:
        name, source = files[0]
        return FileResponse(
            source,
            media_type="image/jpeg",
            headers={**headers, "Content-Disposition": _attachment(name)},
        )
    handle = tempfile.NamedTemporaryFile(
        prefix="lis-moments-", suffix=".zip", delete=False
    )
    handle.close()
    zip_path = Path(handle.name)
    try:
        with zipfile.ZipFile(
            zip_path, "w", compression=zipfile.ZIP_STORED
        ) as archive:
            for name, source in files:
                archive.write(source, arcname=name)
    except Exception:
        zip_path.unlink(missing_ok=True)
        raise
    name = f"{i18n.tr('時刻收藏')} {date.today().isoformat()}.zip"
    return FileResponse(
        zip_path,
        media_type="application/zip",
        headers={**headers, "Content-Disposition": _attachment(name)},
        background=BackgroundTask(lambda: zip_path.unlink(missing_ok=True)),
    )


@router.get("/api/replay-lists")
def get_replay_lists():
    return replay_lists.list_all()


@router.get("/api/replay-lists/{list_id}")
def get_replay_list(list_id: int):
    return _bookmark_call(replay_lists.get, list_id)


@router.post("/api/replay-lists")
def save_replay_list(body: ReplayListIn):
    return _bookmark_call(replay_lists.save, body.name, body.bookmark_ids)


@router.put("/api/replay-lists/{list_id}")
def update_replay_list(list_id: int, body: ReplayListIn):
    return _bookmark_call(
        replay_lists.save, body.name, body.bookmark_ids, list_id, body.revision
    )


@router.delete("/api/replay-lists/{list_id}")
def remove_replay_list(list_id: int):
    return _bookmark_call(replay_lists.remove, list_id)


@router.get("/api/videos/{video_id}/bookmarks")
def get_video_bookmarks(video_id: int):
    return _bookmark_call(video_bookmarks.list_bookmarks, video_id)


@router.post("/api/videos/{video_id}/bookmarks")
def save_video_bookmark(video_id: int, body: VideoBookmarkIn):
    return _bookmark_call(
        video_bookmarks.save, video_id, body.ts, body.label, body.source_signature
    )


@router.post("/api/videos/{video_id}/bookmarks/restore")
def restore_video_bookmark(video_id: int, body: MomentUndoIn):
    return _bookmark_call(video_bookmarks.restore_removed, video_id, body.token)


@router.patch("/api/videos/{video_id}/bookmarks/{bookmark_id}")
def update_video_bookmark(
    video_id: int, bookmark_id: int, body: VideoBookmarkPatchIn
):
    extras = {
        k: v
        for k, v in body.model_dump(exclude_unset=True).items()
        if k in {"start_ms", "end_ms", "revision", "use_for_recommendation"}
    }
    return {
        "ok": True,
        **_bookmark_call(
            video_bookmarks.update,
            video_id,
            bookmark_id,
            body.label,
            body.ts,
            body.source_signature,
            **extras,
        ),
    }


@router.delete("/api/videos/{video_id}/bookmarks/{bookmark_id}")
def delete_video_bookmark(video_id: int, bookmark_id: int):
    return _bookmark_call(video_bookmarks.remove, video_id, bookmark_id)


@router.get("/api/videos/{video_id}/bookmarks/{bookmark_id}/source-preview")
def video_bookmark_source_preview(video_id: int, bookmark_id: int):
    return _bookmark_call(video_bookmarks.source_preview, video_id, bookmark_id)


@router.get("/api/videos/{video_id}/bookmarks/{bookmark_id}/source-preview/image")
def video_bookmark_source_preview_image(
    video_id: int, bookmark_id: int, source_signature: str
):
    data = _bookmark_call(
        video_bookmarks.source_preview_image, video_id, bookmark_id, source_signature
    )
    return Response(
        data, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"}
    )


@router.post("/api/videos/{video_id}/bookmarks/{bookmark_id}/rebind")
def rebind_video_bookmark(video_id: int, bookmark_id: int, body: MomentRebindIn):
    return _bookmark_call(
        video_bookmarks.rebind,
        video_id,
        bookmark_id,
        body.revision,
        body.source_signature,
    )


@router.get("/api/videos/{video_id}/moment-thumb/{ts_ms}")
def video_moment_thumb(video_id: int, ts_ms: int):
    path = _bookmark_call(video_bookmarks.moment_thumbnail, video_id, ts_ms)
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"}
    )


@router.get("/api/videos/{video_id}/moment-frame/{ts_ms}")
def video_moment_frame(video_id: int, ts_ms: int):
    data, name = _bookmark_call(video_bookmarks.moment_frame, video_id, ts_ms)
    return Response(
        data,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": _attachment(name),
        },
    )


@router.get("/api/moments/sync/status")
def moment_sync_status():
    p = moment_sync.plan()
    todo = {(m["video_id"], m["ts_ms"]) for m in p["keeps"]} | {
        (v, round(t * 1000)) for v, t in p["frames"]
    }
    return {"total": len(video_bookmarks.live_moments()), "pending": len(todo)}


@router.post("/api/moments/sync")
def moment_sync_start():
    return {"ok": True, "job_id": moment_sync.schedule()}
