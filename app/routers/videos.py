"""Video library, indexing, playback streaming, chapters, axes backfill, and frame-label routes."""

import os
import subprocess
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .. import (
    chapters,
    classifiers,
    db,
    i18n,
    indexer,
    jobs,
    labels,
    models,
    regions,
    sam2_seg,
    video,
    visual_model,
)
from ..infrastructure.media_response import prepare_leased_response
from ..infrastructure.resources import artifact_leases
from ._shared import (
    apply_exclusive_frames,
    attachment_header,
    validate_frame_label_target,
    video_artifact_operation,
)

router = APIRouter()

_VIDEO_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".wmv": "video/x-ms-wmv",
    ".ts": "video/mp2t",
    ".flv": "video/x-flv",
}


class PresetIn(BaseModel):
    preset: str | None = None


class VideoAxesBackfillIn(BaseModel):
    axes: list[str] | None = None


class VideoLabelAllIn(BaseModel):
    tag_id: int
    value: int


@router.get("/api/videos/axes/status")
def video_axes_status():
    state = regions.video_frame_status()
    state["job"] = jobs.get_latest("backfill_video_axes")
    return state


@router.post("/api/videos/axes/backfill")
def video_axes_backfill(body: VideoAxesBackfillIn | None = None):
    if not video.is_enabled():
        raise HTTPException(409, i18n.tr("影片功能目前關閉"))
    wanted = [
        a
        for a in ((body.axes if body else None) or list(regions.VIDEO_FRAME_AXES))
        if a in regions.VIDEO_REQUESTABLE_AXES
    ]
    if any(a in regions.VIDEO_FRAME_SAM2_AXES for a in wanted) and not sam2_seg.is_downloaded():
        raise HTTPException(
            409,
            i18n.tr(
                "SAM2 權重尚未下載(約 {mb} MB)",
                mb=sam2_seg.MODEL["approx_download_mb"],
            ),
        )
    model_free = [a for a in wanted if a in regions.DINO_FREE_AXES]
    if visual_model.active_key() is None:
        if not model_free:
            raise HTTPException(409, i18n.tr("DINOv2 目前關閉，請先啟用 base。"))
        wanted = model_free
    job_id = indexer.start_video_axes_backfill(wanted)
    if job_id is None:
        raise HTTPException(
            409, i18n.tr("影片幀的視覺軸索引已在執行中,或沒有待補的幀")
        )
    return {"ok": True, "job_id": job_id, "axes": wanted}


@router.get("/api/videos/chapters/status")
def video_chapters_status():
    return chapters.status()


@router.post("/api/videos/chapters/backfill")
def video_chapters_backfill():
    job_id = chapters.start_backfill()
    if job_id is None:
        raise HTTPException(409, i18n.tr("章節建立已在執行中"))
    return {"ok": True, "job_id": job_id}


@router.get("/api/videos")
def get_videos():
    if not video.is_enabled():
        return {
            "enabled": False,
            "default_preset": video.default_preset(),
            "presets": list(video.config()["presets"].keys()),
            "sampling_profiles": video.sampling_profiles(),
        }
    return {
        "enabled": True,
        "default_preset": video.default_preset(),
        "presets": list(video.config()["presets"].keys()),
        "sampling_profiles": video.sampling_profiles(),
        "videos": video.list_videos(),
    }


@router.post("/api/videos/enable")
def videos_enable():
    db.set_setting("videos_enabled", "1")
    job_id = indexer.start_scan()
    return {"ok": True, "scan_job": job_id}


@router.post("/api/videos/disable")
def videos_disable():
    db.set_setting("videos_enabled", "0")
    return {"ok": True}


@router.post("/api/videos/preset")
def set_default_preset(body: PresetIn):
    if body.preset and body.preset in video.config()["presets"]:
        db.set_setting("video_default_preset", body.preset)
    return {"ok": True, "default_preset": video.default_preset()}


@router.post("/api/videos/index-all")
def video_index_all(body: PresetIn):
    primary = models.primary_model()
    rows = db.query(
        """SELECT v.id FROM videos v WHERE v.missing=0
           AND NOT EXISTS (SELECT 1 FROM video_frames f
                           WHERE f.video_id=v.id AND f.model=?)
           ORDER BY v.id""",
        (primary,),
    )
    enqueued = []
    for r in rows:
        job_id = video.start_index(r["id"], body.preset)
        if job_id is not None:
            enqueued.append(job_id)
    return {"ok": True, "enqueued": len(enqueued)}


def _video_work_active() -> bool:
    return any(
        jobs.has_active(kind)
        for kind in ("video_index", "video_remux", "video_transcode")
    )


def _video_rebuild_all(body: PresetIn, *, lease_owner):
    if _video_work_active():
        raise HTTPException(
            409, i18n.tr("請先等目前的影片工作完成，再重建全部索引")
        )
    video.purge_video_derived(None, lease_owner=lease_owner)
    rows = db.query("SELECT id FROM videos WHERE missing=0 ORDER BY id")
    enqueued = []
    for row in rows:
        job_id = video.start_index(row["id"], body.preset)
        if job_id is not None:
            enqueued.append(job_id)
    return {"ok": True, "enqueued": len(enqueued)}


@router.post("/api/videos/rebuild-all")
async def video_rebuild_all(body: PresetIn):
    return await video_artifact_operation(None, _video_rebuild_all, body)


@router.post("/api/videos/{video_id}/label-all")
def label_all_frames(video_id: int, body: VideoLabelAllIn):
    if body.value not in (1, -1, 0):
        raise HTTPException(400, "value must be 1, -1 or 0")
    validate_frame_label_target(video_id, body.tag_id)
    primary = models.primary_model()
    rows = db.query(
        "SELECT DISTINCT ts FROM video_frames WHERE video_id=? AND model=?",
        (video_id, primary),
    )
    n = labels.frame_batch_record(
        [(video_id, r["ts"]) for r in rows],
        body.tag_id,
        body.value,
        source="video_all",
    )
    classifiers.maybe_auto_retrain(body.tag_id)
    if body.value == 1:
        apply_exclusive_frames([(video_id, r["ts"]) for r in rows], body.tag_id)
    return {"ok": True, "count": n}


@router.get("/api/videos/{video_id}/frame-labels")
def get_frame_labels(video_id: int, tag_id: int | None = None):
    if not db.query("SELECT 1 FROM videos WHERE id=?", (video_id,)):
        raise HTTPException(404, "video not found")
    if tag_id is not None:
        rows = db.query(
            "SELECT ts, tag_id, value, source FROM frame_labels WHERE video_id=? AND tag_id=?",
            (video_id, tag_id),
        )
    else:
        rows = db.query(
            "SELECT ts, tag_id, value, source FROM frame_labels WHERE video_id=?",
            (video_id,),
        )
    return [
        {
            "ts": r["ts"],
            "tag_id": r["tag_id"],
            "value": r["value"],
            "source": r["source"],
        }
        for r in rows
    ]


@router.get("/api/videos/{video_id}/frames")
def get_video_frames(
    video_id: int, around: float | None = None,
    start: float | None = None, end: float | None = None,
    limit: int = 20,
):
    out = video.list_frames_summary(
        video_id, around=around, start=start, end=end, limit=limit
    )
    if out is None:
        raise HTTPException(404, "video not found")
    return out


@router.get("/api/videos/{video_id}/moments")
def get_video_moments(video_id: int):
    rows = db.query("SELECT duration FROM videos WHERE id=?", (video_id,))
    if not rows:
        raise HTTPException(404, "video not found")
    ts_list = [
        r["ts"]
        for r in db.query(
            "SELECT ts FROM video_frames f WHERE video_id=? AND model=? AND "
            + db.not_reference_frame("f")
            + " ORDER BY ts",
            (video_id, models.primary_model()),
        )
    ]
    return {
        "video_id": video_id,
        "duration": rows[0]["duration"],
        "items": [
            {"ts": ts, "thumb_url": f"/api/video-thumb/{video_id}/{round(ts * 1000)}"}
            for ts in ts_list
        ],
        "message": (
            None
            if ts_list
            else i18n.tr("這支影片還沒有索引過的畫面,時間軸上只能顯示時間。")
        ),
    }


@router.get("/api/videos/{video_id}/info")
def get_video_info(video_id: int):
    rows = db.query("SELECT path, size, mtime FROM videos WHERE id=? AND missing=0", (video_id,))
    if not rows:
        raise HTTPException(404, i18n.tr("找不到原始檔案"))
    return dict(rows[0])


@router.post("/api/videos/{video_id}/index")
def video_index(video_id: int, body: PresetIn):
    rows = db.query("SELECT id FROM videos WHERE id=? AND missing=0", (video_id,))
    if not rows:
        raise HTTPException(404, "video not found")
    job_id = video.start_index(video_id, body.preset)
    if job_id is None:
        raise HTTPException(409, i18n.tr("此影片的索引已在執行中"))
    return {"ok": True, "job_id": job_id}


def _video_rebuild(video_id: int, body: PresetIn, *, lease_owner):
    rows = db.query("SELECT id FROM videos WHERE id=? AND missing=0", (video_id,))
    if not rows:
        raise HTTPException(404, "video not found")
    if _video_work_active():
        raise HTTPException(409, i18n.tr("請先等目前的影片工作完成，再重建索引"))
    video.purge_video_derived(video_id, lease_owner=lease_owner)
    job_id = video.start_index(video_id, body.preset)
    return {"ok": True, "job_id": job_id}


@router.post("/api/videos/{video_id}/rebuild")
async def video_rebuild(video_id: int, body: PresetIn):
    return await video_artifact_operation(video_id, _video_rebuild, video_id, body)


@router.post("/api/videos/{video_id}/prepare-playback")
def video_prepare_playback(video_id: int):
    rows = db.query(
        "SELECT play_status FROM videos WHERE id=? AND missing=0", (video_id,)
    )
    if not rows:
        raise HTTPException(404, "video not found")
    kind = "video_remux" if rows[0]["play_status"] == "remux" else "video_transcode"
    if jobs.has_active_for("video_remux", "video_id", video_id) or jobs.has_active_for(
        "video_transcode", "video_id", video_id
    ):
        raise HTTPException(409, i18n.tr("播放版本已在處理中"))
    job_id = jobs.enqueue(kind, {"video_id": video_id})
    return {"ok": True, "job_id": job_id, "kind": kind}


@router.post("/api/videos/{video_id}/reveal")
def video_reveal(video_id: int, request: Request):
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(
            403, i18n.tr("只能在執行這個程式的電腦上開啟檔案總管")
        )
    rows = db.query("SELECT path FROM videos WHERE id=? AND missing=0", (video_id,))
    if not rows or not os.path.exists(rows[0]["path"]):
        raise HTTPException(404, i18n.tr("找不到原始檔案"))
    path = os.path.normpath(rows[0]["path"])
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", path])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except OSError:
        raise HTTPException(500, i18n.tr("無法開啟檔案總管"))
    return {"ok": True}


@router.delete("/api/videos/{video_id}/derived")
async def video_derived_clear(video_id: int):
    await video_artifact_operation(video_id, video.purge_video_derived, video_id)
    return {"ok": True}


@router.get("/api/videos/{video_id}/chapters")
def video_chapters(video_id: int, source: str | None = None):
    return chapters.chapters(video_id, source=source)


@router.post("/api/videos/{video_id}/chapters")
async def video_chapters_rebuild(video_id: int):
    count = await video_artifact_operation(video_id, chapters.build, video_id)
    return {"ok": True, "total": count}


class _ThumbNotCached(Exception):
    pass


def _video_thumb_response(p: Path):
    return FileResponse(
        p, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"}
    )


def _cached_video_thumb(video_id: int, ts_ms: int):
    p = video.cached_frame_thumbnail(video_id, ts_ms)
    if p is None:
        raise _ThumbNotCached
    return _video_thumb_response(p)


def _video_thumb(video_id: int, ts_ms: int, *, lease_owner=None):
    p = video.ensure_frame_thumbnail(video_id, ts_ms, lease_owner=lease_owner)
    if p is None:
        raise HTTPException(
            404, "video frame thumbnail not found and could not be rebuilt"
        )
    return _video_thumb_response(p)


@router.get("/api/video-thumb/{video_id}/{ts_ms}")
async def video_thumb(video_id: int, ts_ms: int):
    lease = await artifact_leases.manager.acquire_async(video_id, "read")
    try:
        return await prepare_leased_response(
            _cached_video_thumb, lease, video_id, ts_ms
        )
    except _ThumbNotCached:
        pass
    lease = await artifact_leases.manager.acquire_async(video_id, "write")
    return await prepare_leased_response(
        _video_thumb, lease, video_id, ts_ms, lease_owner=lease.owner
    )


def _streaming_response_cls():
    main_mod = sys.modules.get("app.main")
    if main_mod is not None and hasattr(main_mod, "StreamingResponse"):
        return main_mod.StreamingResponse
    return StreamingResponse


def _serve_with_range(
    request: Request,
    path: Path,
    content_type: str,
    content_disposition: str | None = None,
):
    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    base_headers = {"Accept-Ranges": "bytes"}
    if content_disposition:
        base_headers["Content-Disposition"] = content_disposition
    if not range_header:
        return FileResponse(path, media_type=content_type, headers=base_headers)
    try:
        units, _, rng = range_header.partition("=")
        if units.strip().lower() != "bytes":
            raise ValueError
        start_s, sep, end_s = rng.partition("-")
        if not sep:
            raise ValueError
        start_s, end_s = start_s.strip(), end_s.strip()
        if not start_s and not end_s:
            raise ValueError
        if not start_s:
            suffix = int(end_s)
            if suffix <= 0:
                return Response(
                    status_code=416, headers={"Content-Range": f"bytes */{file_size}"}
                )
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
    except Exception:
        return FileResponse(path, media_type=content_type, headers=base_headers)
    start = max(0, start)
    end = min(end, file_size - 1)
    if file_size == 0 or start >= file_size or start > end:
        return Response(
            status_code=416, headers={"Content-Range": f"bytes */{file_size}"}
        )
    length = end - start + 1

    def iterator():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
    }
    if content_disposition:
        headers["Content-Disposition"] = content_disposition
    response_cls = _streaming_response_cls()
    return response_cls(
        iterator(), status_code=206, media_type=content_type, headers=headers
    )


def _video_file(video_id: int, request: Request, *, download: bool = False):
    rows = db.query(
        "SELECT path, play_status, play_path FROM videos WHERE id=?", (video_id,)
    )
    if not rows:
        raise HTTPException(404, "video not found")
    row = rows[0]
    if (
        row["play_status"] == "ready"
        and row["play_path"]
        and Path(row["play_path"]).is_file()
    ):
        path, ctype = Path(row["play_path"]), "video/mp4"
    else:
        path = Path(row["path"])
        ctype = _VIDEO_MIME.get(path.suffix.lower(), "application/octet-stream")
    if not path.is_file():
        raise HTTPException(404, "video file not found")
    disposition = None
    if download:
        orig_stem = Path(row["path"]).stem
        download_name = f"{orig_stem}{path.suffix}" if orig_stem else path.name
        disposition = attachment_header(
            download_name, fallback=f"video-{video_id}{path.suffix}"
        )
    return _serve_with_range(request, path, ctype, content_disposition=disposition)


@router.get("/api/video-file/{video_id}")
async def video_file(video_id: int, request: Request, download: bool = False):
    lease = await artifact_leases.manager.acquire_async(video_id, "read")
    return await prepare_leased_response(
        _video_file, lease, video_id, request, download=download
    )
