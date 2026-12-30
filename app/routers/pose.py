"""Pose indexing, similarity debugging, and backend comparison routes."""

from pathlib import Path

from fastapi import APIRouter, HTTPException

from .. import db, i18n, image_io, minor_guard, pose, pose_backends
from ._shared import validated_pose_strictness

router = APIRouter()


@router.get("/api/pose/debug/{image_id}")
def pose_debug(
    image_id: int, space: str = "pose2d",
    strictness: str | None = None, limit: int = 24,
):
    strictness = validated_pose_strictness(strictness)
    try:
        return pose.debug_by_pose(
            image_id, strictness=strictness, space=space,
            limit=max(1, min(limit, 60)),
        )
    except ValueError as exc:
        message = str(exc)
        if message == "image not found":
            raise HTTPException(404, message)
        raise HTTPException(400, message)


@router.get("/api/pose/status")
def pose_index_status():
    return {**pose.status(), "model_ready": pose.model_ready()}


@router.post("/api/pose/index")
def pose_index_start():
    job_id = pose.start_index()
    if job_id is None:
        raise HTTPException(409, i18n.tr("姿態索引已在執行中"))
    return {"ok": True, "job_id": job_id}


@router.get("/api/pose/backends")
def pose_backends_list():
    return {"backends": pose_backends.list_backends()}


@router.get("/api/pose/analyze/{image_id}")
def pose_analyze(image_id: int, backend: str = "rtmpose_l"):
    if backend not in pose_backends.BACKENDS:
        raise HTTPException(400, f"未知的姿態模型:{backend}")
    if minor_guard.is_blocked(image_id):
        raise HTTPException(404, "image not found")
    rows = db.query("SELECT path FROM images WHERE id=? AND missing=0", (image_id,))
    if not rows or not Path(rows[0]["path"]).is_file():
        raise HTTPException(404, "image not found")
    from PIL import Image as PILImage

    try:
        with PILImage.open(rows[0]["path"]) as img:
            rgb = image_io.oriented_rgb(img)
        return pose_backends.analyze(rgb, backend)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            400, f"{pose_backends.BACKENDS[backend]['label']} 偵測失敗:{exc}"
        )
