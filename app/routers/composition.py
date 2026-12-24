"""Composition multi-reference search and saved search-recipes routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt

from .. import composition, frame_capture, i18n, search_recipes, video_bookmarks
from ._shared import search_kwargs_from_query

router = APIRouter()


class CompositionConditionIn(BaseModel):
    axis: str
    reference: dict
    priority: str = "primary"
    mode: str = "similar"
    weight: StrictFloat | StrictInt = 1.0


class CompositionSearchIn(BaseModel):
    conditions: list[CompositionConditionIn]
    person_binding: str = "same"
    media: str | None = "all"
    limit: int = composition.DEFAULT_LIMIT
    filters: dict | None = None
    library: dict | None = None
    exclude_reference_videos: StrictBool = False


class CompositionFrameIn(BaseModel):
    video_id: int
    ts: float


@router.post("/api/composition/frame")
def composition_frame(body: CompositionFrameIn):
    try:
        captured = frame_capture.capture(body.video_id, body.ts)
    except frame_capture.FrameCaptureError as exc:
        raise HTTPException(
            409 if exc.code == "video_busy" else 400,
            {"code": exc.code, "message": str(exc), "axis": None},
        )
    try:
        out = composition.resolve(
            {"kind": "frame", "video_id": body.video_id, "ts": captured["ts"]}
        )
    except composition.CompositionError as exc:
        raise HTTPException(400, exc.detail())
    out["capture"] = captured
    return out


@router.post("/api/composition/frame/release")
def composition_frame_release(body: CompositionFrameIn):
    return {"released": frame_capture.release(body.video_id, body.ts)}


@router.post("/api/composition/resolve")
def composition_resolve(body: dict):
    try:
        return composition.resolve(body)
    except composition.CompositionError as exc:
        raise HTTPException(400, exc.detail())


@router.post("/api/composition/search")
def composition_search(body: CompositionSearchIn):
    lanes = None
    if body.library:
        queries = (
            body.library.get("queries") if isinstance(body.library, dict) else None
        )
        if not isinstance(queries, list) or not all(
            isinstance(s, str) for s in queries
        ):
            raise HTTPException(
                400,
                {
                    "code": "library_invalid",
                    "message": i18n.tr("library.queries 必須是查詢字串的列表。"),
                    "axis": None,
                },
            )
        lanes = [search_kwargs_from_query(s) for s in queries[:4]] or None
    try:
        return composition.search_composition(
            [c.model_dump() for c in body.conditions],
            person_binding=body.person_binding,
            media=body.media,
            limit=body.limit,
            filters=body.filters,
            library=lanes,
            exclude_reference_videos=body.exclude_reference_videos,
        )
    except composition.CompositionError as exc:
        raise HTTPException(400, exc.detail())


def _recipe_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except video_bookmarks.BookmarkConflict as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/search-recipes")
def get_search_recipes():
    return search_recipes.list_all()


@router.post("/api/search-recipes")
def save_search_recipe(body: dict):
    try:
        return _recipe_call(
            search_recipes.save,
            body.get("name"),
            body.get("draft"),
            body.get("library"),
        )
    except composition.CompositionError as exc:
        raise HTTPException(400, exc.detail())


@router.post("/api/search-recipes/{recipe_id}/restore")
def restore_search_recipe(recipe_id: int):
    try:
        return _recipe_call(search_recipes.restore, recipe_id)
    except composition.CompositionError as exc:
        raise HTTPException(400, exc.detail())


@router.delete("/api/search-recipes/{recipe_id}")
def remove_search_recipe(recipe_id: int):
    return _recipe_call(search_recipes.remove, recipe_id)
