"""Search, similarity, search-by-image, and axis-map routes."""

import io
import sys

from fastapi import APIRouter, HTTPException, Request

from .. import (
    axis_map,
    composition,
    face,
    i18n,
    image_io,
    pose,
    regions,
    search as search_mod,
)
from ._shared import (
    search_kwargs,
    search_kwargs_from_query,
    validated_pose_strictness,
)

router = APIRouter()

# The uploaded query image is held in memory only — never written to disk, never
# indexed. 25MB covers any screenshot or phone photo while bounding one request.
MAX_QUERY_IMAGE_BYTES = 25 * 1024 * 1024


@router.get("/api/search")
def api_search(
    q: str | None = None, similar_to: int | None = None, model: str | None = None,
    require: str | None = None, any_of: str | None = None, exclude: str | None = None,
    alpha: float = 0.7, threshold: float | None = None,
    dirs: str | None = None, date_from: str | None = None, date_to: str | None = None,
    name: str | None = None, media: str | None = None, collection_id: int | None = None,
    collections: str | None = None,
    persons: str | None = None,
    person_count: str | None = None,
    exposure: str | None = None, breast: str | None = None,
    genitalia: str | None = None, buttocks: str | None = None,
    nudity: str | None = None,
    text: str | None = None,
    pose_like: int | None = None, pose_like_space: str = "pose2d",
    pose_like_strictness: str | None = None,
    match_mode: str = "explore",
    sort: str | None = None,
    moments: bool = False,
    limit: int = 60, offset: int = 0,
):
    kwargs = search_kwargs(
        q=q, similar_to=similar_to, model=model, require=require, any_of=any_of,
        exclude=exclude, alpha=alpha, threshold=threshold, dirs=dirs,
        date_from=date_from, date_to=date_to, name=name, media=media,
        collection_id=collection_id, collections=collections,
        persons=persons, person_count=person_count,
        exposure=exposure, breast=breast, genitalia=genitalia, buttocks=buttocks,
        nudity=nudity, text=text, pose_like=pose_like, pose_like_space=pose_like_space,
        pose_like_strictness=pose_like_strictness, match_mode=match_mode, sort=sort,
        moments=moments,
    )
    try:
        return search_mod.search(
            **kwargs, limit=min(limit, 200), offset=max(offset, 0)
        )
    except Exception as exc:
        raise HTTPException(500, f"search failed: {exc}")


@router.get("/api/similar/{image_id}")
def similar(
    image_id: int, space: str = "image", model: str | None = None,
    strictness: str | None = None, media: str | None = None,
    limit: int = 60,
):
    strictness = validated_pose_strictness(strictness)
    if space in ("pose", "pose2d"):
        return pose.similar_by_pose(
            image_id, strictness, limit=min(limit, 200), space=space
        )
    if space == "visual":
        return search_mod.similar_visual(image_id, limit=min(limit, 200))
    if space == "scene":
        scene_recipe, _ = regions.effective_recipe(regions.AXIS_SCENE, True, False)
        return search_mod.similar_region(
            image_id, regions.scene_space(scene_recipe), limit=min(limit, 200)
        )
    if space == "interaction":
        return search_mod.similar_region(
            image_id, regions.PAIR_SPACE, limit=min(limit, 200)
        )
    if space == "clothing":
        return search_mod.similar_clothing(image_id, limit=min(limit, 200))
    if space == "exposure":
        return search_mod.similar_exposure(image_id, limit=min(limit, 200))
    if space == "face":
        if not face.is_enabled():
            raise HTTPException(409, "face recognition is disabled")
        return face.similar_by_face(image_id, limit=min(limit, 200))
    if space not in ("semantic", "image", "fused"):
        raise HTTPException(
            501, i18n.tr("'{space}' 相似搜尋尚未實作(將於後續里程碑提供)", space=space)
        )
    return search_mod.search(
        similar_to=image_id, model=model, media=media, limit=min(limit, 200)
    )


@router.get("/api/similar-frame/{video_id}/{ts_ms}")
def similar_frame(
    video_id: int, ts_ms: int, model: str | None = None,
    media: str | None = None, limit: int = 60, live: bool = False,
    moments: bool = False,
):
    result = search_mod.similar_from_video_frame(
        video_id, ts_ms / 1000.0, model=model, media=media,
        limit=min(limit, 200), live=live, moments_only=moments,
    )
    if result.get("message") and not result.get("items") and not result.get("source"):
        raise HTTPException(400, result["message"])
    return result


async def _read_limited_body(request: Request, limit: int) -> bytes:
    """Read incrementally so chunked requests cannot bypass the memory cap."""
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, i18n.tr("圖片超過 25MB 上限。"))
        body.extend(chunk)
    return bytes(body)


def _max_query_image_bytes() -> int:
    main_mod = sys.modules.get("app.main")
    if main_mod is not None and hasattr(main_mod, "MAX_QUERY_IMAGE_BYTES"):
        return int(main_mod.MAX_QUERY_IMAGE_BYTES)
    return MAX_QUERY_IMAGE_BYTES


@router.post("/api/search/by-image")
async def search_by_image(
    request: Request, media: str | None = None,
    limit: int = 60, rerank: bool = True, moments: bool = False,
):
    if not (request.headers.get("content-type") or "").lower().startswith("image/"):
        raise HTTPException(400, i18n.tr("請上傳圖片檔(png / jpg / webp…)。"))
    max_bytes = _max_query_image_bytes()
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise HTTPException(413, i18n.tr("圖片超過 25MB 上限。"))
    raw = await _read_limited_body(request, max_bytes)
    if not raw:
        raise HTTPException(400, i18n.tr("圖片是空的。"))
    if len(raw) > max_bytes:
        raise HTTPException(413, i18n.tr("圖片超過 25MB 上限。"))
    from starlette.concurrency import run_in_threadpool

    return await run_in_threadpool(
        _search_by_image_body, raw, request.query_params.getlist("library")[:4],
        media, min(limit, 200), rerank, moments,
    )


def _search_by_image_body(
    raw: bytes, queries: list[str], media: str | None,
    limit: int, rerank: bool, moments: bool = False,
) -> dict:
    from PIL import Image as PILImage

    library = None
    if queries:
        lanes = [search_kwargs_from_query(s) for s in queries]
        library = composition.library_candidates(lanes)
    try:
        with PILImage.open(io.BytesIO(raw)) as img:
            image = image_io.oriented_rgb(img)
    except Exception:
        raise HTTPException(
            400, i18n.tr("無法讀取這個圖片檔,可能已損毀或不是支援的格式。")
        )
    try:
        return search_mod.search_by_image(
            image, media=media, limit=limit, rerank=rerank,
            library=library, moments_only=moments,
        )
    finally:
        image.close()


@router.get("/api/axis-map/start")
def axis_map_start(lucky: bool = False, exclude: int | None = None):
    return axis_map.start(lucky=lucky, exclude=exclude)


@router.get("/api/axis-map/{image_id}")
def axis_map_view(
    image_id: int, map: str = "light",
    count: int = axis_map.DEFAULT_COUNT, dedupe: float = axis_map.DEDUPE,
):
    try:
        return axis_map.build(image_id, map, count, dedupe=dedupe)
    except ValueError as error:
        raise HTTPException(400, str(error))
