"""Region axis coverage, recipes, SAM2 diagnostic inspection, and clothing debug routes."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import (
    db,
    i18n,
    image_io,
    indexer,
    jobs,
    minor_guard,
    person_masks,
    pose,
    regions,
    sam2_seg,
    util,
    video,
    visual_model,
)

router = APIRouter()


@router.get("/api/regions/status")
def regions_status():
    state = regions.status()
    state["job"] = jobs.get_latest("backfill_regions")
    state["recipes"] = regions.recipes_status()
    return state


@router.get("/api/regions/recipes")
def regions_recipes():
    return regions.recipes_status()


class RegionRecipeIn(BaseModel):
    axis: str
    recipe: str


@router.post("/api/regions/recipes")
def regions_recipe_set(body: RegionRecipeIn):
    if body.recipe == regions.RECIPE_SAM2 and not sam2_seg.is_downloaded():
        raise HTTPException(
            409,
            i18n.tr(
                "SAM2 權重尚未下載(約 {mb} MB)",
                mb=sam2_seg.MODEL["approx_download_mb"],
            ),
        )
    try:
        state = regions.set_recipe(body.axis, body.recipe)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    started = []
    if body.recipe == regions.RECIPE_SAM2:
        sam2_axis = regions.SAM2_AXIS_OF[body.axis]
        readiness = state["readiness"]
        if (
            readiness["photos_pending"] > 0
            and indexer.start_regions_backfill([sam2_axis]) is not None
        ):
            started.append("photos")
        if (
            readiness["frames_pending"] > 0
            and video.is_enabled()
            and indexer.start_video_axes_backfill([sam2_axis]) is not None
        ):
            started.append("frames")
    return {**state, "started": started}


class RegionsBackfillIn(BaseModel):
    axes: list[str] | None = None


@router.post("/api/regions/backfill")
def regions_backfill(body: RegionsBackfillIn | None = None):
    wanted = [
        a
        for a in ((body.axes if body else None) or list(regions.DEFAULT_AXES))
        if a in regions.REQUESTABLE_AXES
    ]
    if any(a in regions.SAM2_AXES for a in wanted) and not sam2_seg.is_downloaded():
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
    job_id = indexer.start_regions_backfill(wanted)
    if job_id is None:
        raise HTTPException(409, i18n.tr("視覺軸索引已在執行中,或沒有可建立的軸"))
    return {"ok": True, "job_id": job_id, "axes": wanted}


@router.get("/api/regions/scene-sam2/{image_id}")
def scene_sam2_recorded(image_id: int):
    return regions.recorded_axis_status(regions.AXIS_SCENE_SAM2, image_id)


@router.get("/api/regions/clothing-sam2/{image_id}")
def clothing_sam2_recorded(image_id: int):
    return regions.recorded_axis_status(regions.AXIS_CLOTHING_SAM2, image_id)


@router.get("/api/regions/exposure-sam2/{image_id}")
def exposure_sam2_recorded(image_id: int):
    return regions.recorded_axis_status(regions.AXIS_EXPOSURE_SAM2, image_id)


@router.post("/api/regions/scene-sam2/{image_id}/inspect")
def scene_sam2_inspect(image_id: int):
    if not sam2_seg.is_downloaded():
        raise HTTPException(409, "SAM2 權重尚未下載")
    rows = db.query("SELECT path FROM images WHERE id=? AND missing=0", (image_id,))
    if not rows or not Path(rows[0]["path"]).is_file():
        raise HTTPException(404, "image not found")
    people = regions.person_prompts([image_id]).get(image_id, [])
    from PIL import Image as PILImage

    try:
        with PILImage.open(rows[0]["path"]) as source:
            rgb = image_io.oriented_rgb(source)
    except Exception as exc:
        raise HTTPException(422, f"無法讀取原圖:{exc}")
    try:
        result = person_masks.segment_people(rgb, people)
    except sam2_seg.Sam2Unavailable as exc:
        raise HTTPException(409, str(exc))

    garments = []
    if result["status"] != person_masks.STATUS_ERROR:
        instances = db.query(
            "SELECT id, person_idx, bbox, kp2d FROM pose_instances "
            "WHERE image_id=? ORDER BY person_idx",
            (image_id,),
        )
        accepted, decisions = regions.silhouette_people(rgb, instances, result)
        crops = {(iid, part): (crop, mask) for iid, part, crop, mask in accepted}
        for person in decisions:
            for verdict in person["parts"]:
                hit = crops.get((person["instance_id"], verdict["part"]))
                if hit is not None:
                    crop, mask = hit
                    verdict["feature_crop"] = regions._debug_png(
                        regions.masked_rgb(crop, mask)
                    )
                    verdict["garment_mask"] = regions.mask_png(mask)
                    verdict["color_feature_crop"] = verdict["feature_crop"]
                    verdict["palette"] = regions.garment_palette(crop, mask)
            garments.append(person)

    return {
        "image_id": image_id,
        "garments": garments,
        "garment_recipe": regions.CLOTH_SAM2_RECIPE_VERSION,
        "garment_min_pixels": regions.CLOTH_SAM2_MIN_PIXELS,
        "size": list(rgb.size),
        "status": result["status"],
        "version": result.get("version"),
        "device": result.get("device"),
        "seconds": result.get("seconds"),
        "union_sources": result["union_sources"],
        "union": regions.mask_png(result["union"]),
        "contested": (
            regions.mask_png(result["contested"])
            if result["contested"].any()
            else None
        ),
        "people": [
            {
                "instance_id": p.instance_id,
                "status": p.status,
                "reason": p.reason,
                "box": list(p.box_px),
                "scores": p.scores,
                "usable_for_garments": p.usable_for_garments,
                "mask": regions.mask_png(p.mask) if p.mask is not None else None,
            }
            for p in result["people"]
        ],
    }


@router.get("/api/clothing/debug/{image_id}")
def clothing_debug(image_id: int, source_signature: str | None = None):
    if minor_guard.is_blocked(image_id):
        raise HTTPException(404, "image not found")
    rows = db.query("SELECT path FROM images WHERE id=? AND missing=0", (image_id,))
    if not rows or not Path(rows[0]["path"]).is_file():
        raise HTTPException(404, "image not found")
    if (
        source_signature
        and util.file_source_signature(rows[0]["path"]) != source_signature
    ):
        raise HTTPException(409, "原圖已變更，請重新載入後再診斷")
    instances = db.query(
        "SELECT id, person_idx, bbox, kp2d FROM pose_instances "
        "WHERE image_id=? ORDER BY person_idx",
        (image_id,),
    )
    if not instances:
        raise HTTPException(409, "這張圖尚未建立姿態人物資料")
    from PIL import Image as PILImage

    try:
        with PILImage.open(rows[0]["path"]) as image:
            rgb = image_io.oriented_rgb(image)
        threshold = float(pose.config()["visibility_threshold"])
        people = regions.clothing_debug(rgb, instances, threshold)
    except Exception as exc:
        raise HTTPException(400, f"衣物解析失敗: {exc}")
    if (
        source_signature
        and util.file_source_signature(rows[0]["path"]) != source_signature
    ):
        raise HTTPException(409, "診斷期間原圖已變更，請重新載入")
    return {
        "image_id": image_id,
        "people": people,
        "note": "此頁即時重跑解析；調色盤與 HSV histogram 都只取 mask 內像素。",
    }
