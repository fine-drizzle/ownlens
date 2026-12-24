"""Health check, duplicate review, trash, and database/artifact maintenance routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import (
    duplicate_review,
    maintenance,
    search as search_mod,
    trash as trash_mod,
    util,
)
from ._shared import video_artifact_operation

router = APIRouter()


@router.get("/healthz")
def healthz():
    return {"status": "ok"}


@router.get("/api/duplicate-review")
def duplicate_review_groups():
    return duplicate_review.list_groups()


class ExactDuplicateGroupIn(BaseModel):
    keeper_id: int
    copy_ids: list[int]


class ExactDuplicateTrashIn(BaseModel):
    groups: list[ExactDuplicateGroupIn]
    include_undo: bool = False


@router.post("/api/duplicate-review/trash-exact")
def trash_exact_duplicate_copies(body: ExactDuplicateTrashIn):
    return duplicate_review.trash_exact_copies(
        [group.model_dump() for group in body.groups],
        include_undo=body.include_undo,
    )


@router.get("/api/dup-groups")
def dup_groups():
    groups = search_mod.duplicate_groups()
    all_ids = [i for g in groups for i in g]
    meta = util.hydrate_image_meta(all_ids, "id, path, width, height, size", where="")
    out = []
    for g in groups:
        imgs = []
        for img_id in g:
            m = meta.get(img_id)
            if m:
                imgs.append(
                    {
                        "id": m["id"],
                        "path": m["path"],
                        "name": util.basename(m["path"]),
                        "width": m["width"],
                        "height": m["height"],
                        "size": m["size"],
                    }
                )
        if len(imgs) > 1:
            out.append(imgs)
    return out


class TrashIn(BaseModel):
    image_ids: list[int] = []
    video_ids: list[int] = []
    include_undo: bool = False


class TrashRestoreIn(BaseModel):
    ids: list[int]
    expected_names: dict[int, str] | None = None


@router.post("/api/trash")
def send_to_trash(body: TrashIn):
    images = trash_mod.trash_images(body.image_ids, include_undo=body.include_undo)
    videos = trash_mod.trash_videos(body.video_ids, include_undo=body.include_undo)
    return {
        "trashed": images["trashed"],
        "trashed_videos": videos["trashed"],
        **(
            {"undo_items": images["undo_items"] + videos["undo_items"]}
            if body.include_undo
            else {}
        ),
        "failed": [*images["failed"], *videos["failed"]],
    }


@router.get("/api/trash")
def list_trash():
    trash_mod.purge_expired()
    return trash_mod.list_items()


@router.post("/api/trash/restore")
def restore_trash(body: TrashRestoreIn):
    return trash_mod.restore(body.ids, body.expected_names)


@router.post("/api/trash/restore-all")
def restore_all_trash():
    return trash_mod.restore_all()


@router.post("/api/trash/empty")
def empty_trash():
    return trash_mod.empty()


@router.post("/api/maintenance/purge")
async def purge(what: str, model: str | None = None):
    from starlette.concurrency import run_in_threadpool

    try:
        if what in {"embeddings", "video", "all"}:
            return await video_artifact_operation(
                None, maintenance.purge, what, model_key=model
            )
        return await run_in_threadpool(maintenance.purge, what, model_key=model)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
