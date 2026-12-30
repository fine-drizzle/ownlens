"""Manual media upload routes (streaming raw body, zero python-multipart dep)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .. import i18n, indexer, jobs, uploads

router = APIRouter()


class UploadConfigIn(BaseModel):
    directory_id: int | None = None
    set_directory: bool = False
    organize_by_date: bool | None = None
    skip_duplicates: bool | None = None


@router.get("/api/uploads/config")
def get_upload_config():
    return uploads.get_upload_config()


@router.put("/api/uploads/config")
def put_upload_config(body: UploadConfigIn):
    set_dir = body.set_directory or ("directory_id" in body.model_fields_set)
    try:
        return uploads.update_upload_config(
            directory_id=body.directory_id,
            set_directory=set_dir,
            organize_by_date=body.organize_by_date,
            skip_duplicates=body.skip_duplicates,
        )
    except uploads.UploadError as exc:
        raise HTTPException(exc.status_code, exc.message)


@router.post("/api/uploads/file")
async def upload_file(
    request: Request,
    filename: str,
    directory_id: int | None = None,
    collection_id: int | None = None,
    organize_by_date: bool | None = None,
    skip_duplicates: bool | None = None,
    last_modified_ms: int | None = None,
    auto_index: bool = False,
    use_builtin: bool = False,
):
    try:
        stem, ext = uploads.sanitize_filename(filename)
        media, max_bytes = uploads.classify_extension(ext)
        uploads.validate_collection_target(collection_id)
        target_dir_id, target_root = uploads.resolve_target_directory(
            directory_id, use_builtin=use_builtin
        )

        declared = request.headers.get("content-length")
        declared_bytes = 0
        if declared and declared.isdigit():
            declared_bytes = int(declared)
            if declared_bytes == 0:
                raise uploads.UploadError(400, i18n.tr("上傳的檔案是空的。"))
            if declared_bytes > max_bytes:
                limit_mb = max_bytes // (1024 * 1024)
                raise uploads.UploadError(
                    413,
                    i18n.tr("檔案超過上限（{mb} MB）。", mb=limit_mb),
                )

        uploads.check_free_space(target_root, declared_bytes)
    except uploads.UploadError as exc:
        raise HTTPException(exc.status_code, exc.message)

    use_date_dirs = (
        uploads.organize_by_date_default()
        if organize_by_date is None
        else bool(organize_by_date)
    )
    do_skip_dups = (
        uploads.skip_duplicates_default()
        if skip_duplicates is None
        else bool(skip_duplicates)
    )

    tmp_path = target_root / f".uploading-{uuid4().hex}.tmp"
    hasher = hashlib.blake2b(digest_size=16)
    written = 0
    try:
        with open(tmp_path, "wb") as out:
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > max_bytes:
                    limit_mb = max_bytes // (1024 * 1024)
                    raise HTTPException(
                        413,
                        i18n.tr("檔案超過上限（{mb} MB）。", mb=limit_mb),
                    )
                hasher.update(chunk)
                out.write(chunk)

        if written == 0:
            raise HTTPException(400, i18n.tr("上傳的檔案是空的。"))

        return await run_in_threadpool(
            uploads.finalize_uploaded_temp,
            tmp_path=tmp_path,
            target_root=target_root,
            directory_id=target_dir_id,
            stem=stem,
            ext=ext,
            media=media,
            size=written,
            content_hash=hasher.hexdigest(),
            collection_id=collection_id,
            organize_by_date=use_date_dirs,
            skip_duplicates=do_skip_dups,
            last_modified_ms=last_modified_ms,
            auto_index=auto_index,
        )
    except uploads.UploadError as exc:
        raise HTTPException(exc.status_code, exc.message)
    except OSError as exc:
        raise HTTPException(500, i18n.tr("寫入檔案失敗：{reason}", reason=exc))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@router.post("/api/uploads/complete")
def upload_complete():
    job_id = indexer.request_scan()
    return {
        "ok": True,
        "job_id": job_id,
        "lane_paused": "library" in jobs.paused_lanes(),
    }
