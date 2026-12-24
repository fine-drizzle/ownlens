"""First-run model/feature choices are explicit and persisted."""
from app import jobs, models, video, visual_model


def test_fresh_password_requires_onboarding(api_client, app_db):
    status = api_client.get("/api/onboarding/status")

    assert status.status_code == 200
    body = status.json()
    assert body["complete"] is False
    assert {m["key"] for m in body["clip_models"]} == set(models.MODEL_REGISTRY)
    assert body["video_presets"] == ["低", "中", "高"]


def test_onboarding_persists_required_and_optional_choices(api_client, app_db):
    response = api_client.post("/api/onboarding/complete", json={
        "clip_model": "SigLIP2-B16",
        "dino_model": "dinov2-base",
        "caption_enabled": True,
        # An older client still sends this field. The wizard must accept and
        # ignore it rather than fail an install that predates retirement.
        "caption_model": "florence-official-base-ft",
        "videos_enabled": True,
        "video_preset": "高",
    })

    assert response.status_code == 200
    assert models.primary_model() == "SigLIP2-B16"
    assert models.enabled_models() == ["SigLIP2-B16"]
    assert visual_model.selected_key() == "dinov2-base"
    assert video.is_enabled()
    assert video.auto_index_enabled()
    assert video.default_preset() == "高"
    status = api_client.get("/api/onboarding/status").json()
    assert status["complete"] is True
    # The feature is gone (schema 25); the key stays so an older client that
    # reads it unconditionally still renders.
    assert status["caption_models"] == []


def test_onboarding_rejects_missing_clip_choice(api_client):
    response = api_client.post("/api/onboarding/complete", json={
        "clip_model": "not-a-model",
    })

    assert response.status_code == 400
    assert api_client.post("/api/onboarding/complete", json={}).status_code == 400


def test_rerun_preserves_existing_video_policy_and_enabled_models(api_client, app_db):
    app_db.set_setting("onboarding_complete", "1")
    app_db.set_setting("videos_enabled", "1")
    video.set_auto_index_enabled(False)
    models.set_enabled_models(["SigLIP2-B16", "ViT-B-32"])
    defaults = api_client.get("/api/onboarding/status").json()["defaults"]
    assert defaults["videos_enabled"] is True

    assert api_client.post("/api/onboarding/complete", json={"video_preset": "高"}).is_success
    assert video.default_preset() == "高"
    assert video.is_enabled() and not video.auto_index_enabled()
    assert models.enabled_models() == ["SigLIP2-B16", "ViT-B-32"]
    assert visual_model.selected_key() == defaults["dino_model"]
    assert jobs.list_jobs() == []


def test_rerun_switches_model_through_existing_index_and_retraining_jobs(api_client, app_db):
    app_db.set_setting("onboarding_complete", "1")
    url = "/api/onboarding/complete"
    for _ in range(2):
        assert api_client.post(url, json={"clip_model": "ViT-B-32"}).is_success

    assert models.enabled_models() == ["SigLIP2-B16", "ViT-B-32"]
    assert models.primary_model() == "SigLIP2-B16"  # The worker activates the new model.
    assert [job["kind"] for job in sorted(jobs.list_jobs(), key=lambda job: job["id"])] == [
        "backfill_model", "switch_primary"]


def test_background_jobs_have_independent_serial_lanes():
    assert jobs.lane_for("scan_index") == "library"
    assert jobs.lane_for("backfill_model") == "library"
    assert jobs.lane_for("video_index") == "video"
    assert jobs.lane_for("backfill_visual") == "visual"
    assert jobs.MAX_PARALLEL_JOBS >= 1
