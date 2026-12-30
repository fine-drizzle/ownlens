"""Visual neighborhood exploration, map, axis availability, trails, and judgements routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import db, i18n, media_views, search as search_mod
from ._shared import validated_pose_strictness

router = APIRouter()


@router.get("/api/neighborhood/trails")
def neighborhood_trails(limit: int = 20):
    return search_mod.neighborhood_trails(limit=limit)


@router.get("/api/neighborhood/start")
def neighborhood_start(strictness: str | None = "寬"):
    return media_views.pick_map_start(strictness)


def _neighborhood_params(
    w_overall: float, w_pose: float, w_scene: float, w_person: float,
    w_clothing: float, w_interaction: float, w_exposure: float,
    mode_overall: str | None, mode_pose: str | None, mode_scene: str | None,
    mode_person: str | None, mode_clothing: str | None,
    mode_interaction: str | None, mode_exposure: str | None,
    strictness: str | None,
) -> tuple[dict, dict, str | None]:
    strictness = validated_pose_strictness(strictness)
    weights = {
        "overall": w_overall,
        "pose": w_pose,
        "scene": w_scene,
        "person": w_person,
        "clothing": w_clothing,
        "interaction": w_interaction,
        "exposure": w_exposure,
    }
    raw_modes = {
        "overall": mode_overall,
        "pose": mode_pose,
        "scene": mode_scene,
        "person": mode_person,
        "clothing": mode_clothing,
        "interaction": mode_interaction,
        "exposure": mode_exposure,
    }
    modes = {k: v for k, v in raw_modes.items() if v}
    if not any(v > 0 for v in weights.values()):
        weights = dict(search_mod.DEFAULT_NEIGHBORHOOD_WEIGHTS)
    return weights, modes, strictness


@router.get("/api/neighborhood/{image_id}")
def neighborhood(
    image_id: int, w_overall: float = 0.0, w_pose: float = 0.0,
    w_scene: float = 0.0, w_person: float = 0.0,
    w_clothing: float = 0.0, w_interaction: float = 0.0,
    w_exposure: float = 0.0,
    mode_overall: str | None = None, mode_pose: str | None = None,
    mode_scene: str | None = None, mode_person: str | None = None,
    mode_clothing: str | None = None,
    mode_interaction: str | None = None,
    mode_exposure: str | None = None,
    strictness: str | None = None, limit: int = 60,
    media: str | None = None,
):
    weights, modes, strictness = _neighborhood_params(
        w_overall, w_pose, w_scene, w_person, w_clothing, w_interaction, w_exposure,
        mode_overall, mode_pose, mode_scene, mode_person, mode_clothing,
        mode_interaction, mode_exposure, strictness,
    )
    try:
        return search_mod.neighborhood(
            image_id, weights, limit=min(limit, 200),
            strictness=strictness, modes=modes, media=media,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/neighborhood/video/{video_id}")
def neighborhood_video(
    video_id: int, ts: float, w_overall: float = 0.0,
    w_pose: float = 0.0, w_scene: float = 0.0,
    w_person: float = 0.0, w_clothing: float = 0.0,
    w_interaction: float = 0.0, w_exposure: float = 0.0,
    mode_overall: str | None = None,
    mode_pose: str | None = None,
    mode_scene: str | None = None,
    mode_person: str | None = None,
    mode_clothing: str | None = None,
    mode_interaction: str | None = None,
    mode_exposure: str | None = None,
    strictness: str | None = None, limit: int = 60,
    media: str | None = None,
):
    weights, modes, strictness = _neighborhood_params(
        w_overall, w_pose, w_scene, w_person, w_clothing, w_interaction, w_exposure,
        mode_overall, mode_pose, mode_scene, mode_person, mode_clothing,
        mode_interaction, mode_exposure, strictness,
    )
    try:
        return search_mod.neighborhood_from_frame(
            video_id, ts, weights, limit=min(limit, 200),
            strictness=strictness, modes=modes, media=media,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/neighborhood/map/{image_id}")
def neighborhood_map(
    image_id: int, strictness: str | None = None,
    media: str | None = None, limit: int = 12, frames: bool = False,
    theta: str | None = None, r: float = 0.0, z: float = 0.5,
):
    try:
        return search_mod.neighborhood_map(
            image_id, limit=min(limit, 200), strictness=strictness, media=media,
            frames=frames, theta=theta, r=r, z=z,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/neighborhood/map/video/{video_id}")
def neighborhood_map_video(
    video_id: int, ts: float, strictness: str | None = None,
    media: str | None = None, limit: int = 12,
    frames: bool = False, theta: str | None = None,
    r: float = 0.0, z: float = 0.5,
):
    try:
        return search_mod.neighborhood_map_from_frame(
            video_id, ts, limit=min(limit, 200), strictness=strictness, media=media,
            frames=frames, theta=theta, r=r, z=z,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/neighborhood/{image_id}/axes")
def neighborhood_axes(image_id: int, strictness: str | None = None):
    strictness = validated_pose_strictness(strictness)
    if not db.query("SELECT 1 FROM images WHERE id=?", (image_id,)):
        raise HTTPException(404, i18n.tr("找不到這張圖片"))
    return {
        "image_id": image_id,
        "axes": search_mod.axis_availability(image_id, strictness=strictness),
    }


class JudgementIn(BaseModel):
    type: str = "image"
    id: int
    verdict: int
    rank: int | None = None


class JudgementsIn(BaseModel):
    results: list[JudgementIn]
    weights: dict[str, float] | None = None


@router.post("/api/neighborhood/{image_id}/judge")
def neighborhood_judge(image_id: int, body: JudgementsIn):
    try:
        return search_mod.record_judgement(
            image_id,
            [r.model_dump() for r in body.results],
            weights=body.weights,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class StepIn(BaseModel):
    trail_id: str | None = None
    to_type: str = "image"
    to_id: int
    to_ts: float | None = None
    weights: dict[str, float] | None = None
    modes: dict[str, str] | None = None
    rank: int | None = None


def _handle_record_step(body: StepIn, **source_kwargs) -> dict:
    try:
        return search_mod.record_step(
            body.trail_id,
            body.to_type,
            body.to_id,
            to_ts=body.to_ts,
            weights=body.weights,
            modes=body.modes,
            rank=body.rank,
            **source_kwargs,
        )
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.post("/api/neighborhood/video/{video_id}/step")
def neighborhood_video_step(video_id: int, body: StepIn, ts: float):
    return _handle_record_step(body, from_video_id=video_id, from_ts=ts)


@router.post("/api/neighborhood/{image_id}/step")
def neighborhood_step(image_id: int, body: StepIn):
    return _handle_record_step(body, from_image_id=image_id)


@router.get("/api/neighborhood/{image_id}/judgements")
def neighborhood_judgements(image_id: int):
    return search_mod.neighborhood_judgements(image_id)
