"""CLIP, DINOv2, and model-residency management routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import i18n, indexer, licenses, model_residency, models, visual_model
from ._shared import enable_model_action, set_primary_action, visual_set_model_action

router = APIRouter()


@router.get("/api/models")
def get_models():
    enabled = models.enabled_models()
    primary = models.primary_model()
    return [
        {
            "key": key,
            "info": licenses.localized_spec(info),
            "enabled": key in enabled,
            "primary": key == primary,
            "loaded": models.is_loaded(key),
        }
        for key, info in models.MODEL_REGISTRY.items()
    ]


@router.get("/api/models/loading")
def get_models_loading():
    """Models currently being read into memory (cold start)."""
    return {"loading": models.loading_now()}


class ResidencyIn(BaseModel):
    mode: str | None = None
    idle_minutes: int | None = None
    reset: bool = False


@router.get("/api/model-residency")
def get_model_residency():
    return model_residency.status()


@router.put("/api/model-residency/{slot}")
def put_model_residency(slot: str, body: ResidencyIn):
    if slot not in model_residency.SLOTS:
        raise HTTPException(404, "unknown slot")
    if body.mode is not None and body.mode not in model_residency.MODES:
        raise HTTPException(400, "unknown mode")
    model_residency.set_policy(
        slot, mode=body.mode, idle_minutes=body.idle_minutes, reset=body.reset
    )
    return model_residency.status()


@router.post("/api/models/{key}/enable")
def enable_model(key: str):
    return enable_model_action(key)


@router.post("/api/models/{key}/disable")
def disable_model(key: str):
    enabled = models.enabled_models()
    if key not in enabled:
        return {"ok": True}
    if len(enabled) == 1:
        raise HTTPException(400, i18n.tr("至少需保留一個啟用的模型"))
    if key == models.primary_model():
        raise HTTPException(400, i18n.tr("無法停用主要模型,請先指定其他模型為主要"))
    enabled.remove(key)
    models.set_enabled_models(enabled)
    return {"ok": True}


@router.post("/api/models/{key}/set-primary")
def set_primary(key: str):
    return set_primary_action(key)


@router.get("/api/visual/status")
def visual_status():
    return visual_model.status()


class VisualModelIn(BaseModel):
    key: str


@router.post("/api/visual/model")
def visual_set_model(body: VisualModelIn):
    return visual_set_model_action(body.key)


@router.post("/api/visual/backfill")
def visual_backfill():
    active = visual_model.active_key()
    if active is None:
        raise HTTPException(409, i18n.tr("DINOv2 目前關閉，請先啟用 base。"))
    job_id = indexer.start_visual_backfill(active)
    if job_id is None:
        raise HTTPException(409, i18n.tr("視覺索引已在執行中"))
    return {"ok": True, "job_id": job_id}
