"""Device diagnostics, doctor check, download mirror, and app settings routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import auth, db, doctor, downloads, i18n, models, search as search_mod

router = APIRouter()


@router.get("/api/device")
def device():
    return models.device_diagnosis()


@router.post("/api/device/check-model")
def check_model():
    """Load the primary model (downloading it if needed) and confirm it can embed."""
    key = models.primary_model()
    try:
        from PIL import Image

        models.load_with_progress(key)
        vec = models.embed_images(key, [Image.new("RGB", (64, 64), (127, 127, 127))])
        return {"ok": True, "model": key, "dim": int(vec.shape[1])}
    except Exception as exc:
        raise HTTPException(
            500, i18n.tr("模型載入失敗:{reason}", reason=downloads.explain(exc))
        )


@router.get("/api/doctor")
def doctor_report(network: bool = False, verify_weights: bool = False):
    return doctor.run_checks(network=network, verify_weights=verify_weights)


class DownloadSettingsIn(BaseModel):
    endpoint: str | None = None


@router.get("/api/download-settings")
def get_download_settings():
    return {
        "endpoint": downloads.endpoint(),
        "default_endpoint": downloads.DEFAULT_ENDPOINT,
        "mirrors": downloads.mirrors(),
        "models_dir": str(db.MODELS_DIR),
        "models_bytes": downloads.dir_bytes(db.MODELS_DIR),
        "free_bytes": downloads.free_bytes(),
    }


@router.post("/api/download-settings")
def set_download_settings(body: DownloadSettingsIn):
    try:
        return {"ok": True, "endpoint": downloads.set_endpoint(body.endpoint)}
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.post("/api/download-settings/test")
def test_download_endpoint(body: DownloadSettingsIn):
    try:
        return downloads.probe(body.endpoint)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class SettingsIn(BaseModel):
    idle_timeout_seconds: int | None = None
    match_threshold: float | None = None


@router.get("/api/settings")
def get_settings():
    return {
        "idle_timeout_seconds": auth.idle_timeout_seconds(),
        "match_threshold": float(
            db.get_setting("match_threshold", str(search_mod.DEFAULT_THRESHOLD))
        ),
    }


@router.post("/api/settings")
def update_settings(body: SettingsIn):
    if body.idle_timeout_seconds is not None:
        try:
            auth.set_idle_timeout_seconds(body.idle_timeout_seconds)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    if body.match_threshold is not None:
        db.set_setting(
            "match_threshold", str(max(0.0, min(1.0, body.match_threshold)))
        )
    return {"ok": True}
