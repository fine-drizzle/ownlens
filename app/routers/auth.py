"""Authentication and first-run onboarding routes."""

import math

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, StrictBool

from .. import auth, db, downloads, i18n, jobs, lan_access, licenses, models, video, visual_model
from ._shared import enable_model_action, set_primary_action, visual_set_model_action

router = APIRouter()


class PasswordIn(BaseModel):
    password: str


@router.get("/api/auth/status")
def auth_status(request: Request):
    test_mode = auth.test_mode_enabled()
    return {
        "needs_setup": False if test_mode else auth.needs_setup(),
        "authenticated": True if test_mode else auth.is_authenticated(request),
        "test_mode": test_mode,
    }


@router.post("/api/auth/setup")
def auth_setup(body: PasswordIn, response: Response):
    if not auth.needs_setup():
        raise HTTPException(400, "already set up")
    try:
        auth.set_password(body.password)
    except ValueError:
        raise HTTPException(400, i18n.tr("密碼至少需要 4 個字元。"))
    db.set_setting("onboarding_complete", "0")
    auth.issue_cookie(response)
    return {"ok": True}


def _login_wait_message(seconds: int) -> str:
    if seconds < 60:
        return i18n.tr("密碼錯誤次數太多,請 {n} 秒後再試", n=seconds)
    return i18n.tr("密碼錯誤次數太多,請 {n} 分鐘後再試", n=math.ceil(seconds / 60))


@router.post("/api/auth/login")
def auth_login(body: PasswordIn, request: Request, response: Response):
    if auth.needs_setup():
        raise HTTPException(400, "needs setup")
    try:
        ok = auth.verify_login(request, body.password)
    except auth.LoginThrottled as exc:
        raise HTTPException(
            429,
            _login_wait_message(exc.retry_after),
            headers={"Retry-After": str(exc.retry_after)},
        ) from None
    if not ok:
        raise HTTPException(401, i18n.tr("密碼錯誤。"))
    auth.issue_cookie(response)
    return {"ok": True}


@router.post("/api/auth/logout")
def auth_logout(request: Request, response: Response):
    if auth.is_authenticated(request) and not auth.test_mode_enabled():
        auth.revoke_sessions()
    auth.clear_cookie(response)
    return {"ok": True}


class LanSettingsIn(BaseModel):
    enabled: StrictBool


@router.get("/api/lan/status")
async def lan_status(request: Request):
    await lan_access.manager.ensure_runtime_synced(
        request.scope.get("server"), app=request.app
    )
    via_lan = not lan_access.is_loopback_client(request.client.host if request.client else None)
    return lan_access.manager.status_payload(via_lan=via_lan, include_qr=True)


@router.put("/api/lan/settings")
async def lan_update_settings(body: LanSettingsIn, request: Request):
    await lan_access.manager.ensure_runtime_synced(
        request.scope.get("server"), app=request.app
    )
    via_lan = not lan_access.is_loopback_client(request.client.host if request.client else None)
    try:
        return await lan_access.manager.set_enabled(
            body.enabled, defer_stop=(via_lan and not body.enabled),
        )
    except PermissionError:
        raise HTTPException(400, i18n.tr("測試模式不支援區域網路連線"))


@router.post("/api/lan/refresh")
async def lan_refresh(request: Request):
    await lan_access.manager.ensure_runtime_synced(
        request.scope.get("server"), app=request.app
    )
    via_lan = not lan_access.is_loopback_client(request.client.host if request.client else None)
    return await lan_access.manager.refresh(via_lan=via_lan)


class OnboardingIn(BaseModel):
    clip_model: str | None = None
    dino_model: str = visual_model.DEFAULT_VISUAL_MODEL
    videos_enabled: bool = False
    video_preset: str | None = None


@router.get("/api/onboarding/status")
def onboarding_status():
    raw = db.get_setting("onboarding_complete")
    complete = raw != "0"
    return {
        "complete": complete,
        "clip_models": [
            {"key": key, **licenses.localized_spec(spec)}
            for key, spec in models.MODEL_REGISTRY.items()
        ],
        "dino_models": [
            {"key": key, **licenses.localized_spec(spec)}
            for key, spec in visual_model.VISUAL_MODELS.items()
        ],
        "caption_models": [],
        "video_presets": list(video.config()["presets"].keys()),
        "disk": {"free_bytes": downloads.free_bytes(), "models_dir": str(db.MODELS_DIR)},
        "defaults": {
            "clip_model": models.primary_model(),
            "dino_model": visual_model.selected_key(),
            "videos_enabled": video.is_enabled(),
            "video_preset": video.default_preset(),
        },
    }


@router.post("/api/onboarding/complete")
def onboarding_complete(body: OnboardingIn):
    fields = body.model_fields_set
    if "clip_model" in fields and body.clip_model not in models.MODEL_REGISTRY:
        raise HTTPException(400, i18n.tr("請選擇有效的 CLIP 模型"))
    if body.dino_model not in visual_model.VISUAL_MODELS:
        raise HTTPException(400, i18n.tr("請選擇有效的 DINO 模型"))
    preset = body.video_preset or video.default_preset()
    if preset not in video.config()["presets"]:
        raise HTTPException(400, i18n.tr("請選擇有效的影片抽幀密度"))

    with db.transaction():
        if db.get_setting("onboarding_complete") == "0":
            if not body.clip_model:
                raise HTTPException(400, i18n.tr("請選擇有效的 CLIP 模型"))
            models.set_enabled_models([body.clip_model])
            models.set_primary_model(body.clip_model)
            visual_model.set_active_key(body.dino_model)
            db.set_setting("videos_enabled", "1" if body.videos_enabled else "0")
            video.set_auto_index_enabled(body.videos_enabled)
            db.set_setting("video_default_preset", preset)
            db.set_setting("onboarding_complete", "1")
        else:
            if body.clip_model and body.clip_model != models.primary_model():
                if body.clip_model not in models.enabled_models():
                    enable_model_action(body.clip_model)
                if not jobs.has_active_for("switch_primary", "model", body.clip_model):
                    set_primary_action(body.clip_model)
            if "dino_model" in fields and body.dino_model != visual_model.selected_key():
                visual_set_model_action(body.dino_model)
            if "videos_enabled" in fields and body.videos_enabled != video.is_enabled():
                db.set_setting("videos_enabled", "1" if body.videos_enabled else "0")
                video.set_auto_index_enabled(body.videos_enabled)
            if body.video_preset and preset != video.default_preset():
                db.set_setting("video_default_preset", preset)
    return {"ok": True}
