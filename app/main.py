"""Local-first private image organizer & semantic search.

FastAPI backend serving a React UI. The default launcher binds to 127.0.0.1; LAN
mode is opt-in. There is no telemetry, no analytics, and no outbound request of
any kind at runtime — the single exception is the one-time model-checkpoint
download after setup, after which the app works fully offline.

Every /api/* route (JSON *and* content endpoints like /api/thumb, /api/file)
sits behind the auth middleware installed by auth.install(); the static UI
(index.html + vendor JS) is served from "/" and is intentionally public.
"""

import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import (
    auth,
    axis_map,
    classifiers,
    collection_recommender,
    composition,
    db,
    downloads,
    face,
    i18n,
    indexer,
    job_schedule,
    jobs,
    lan_access,
    minor_guard,
    models,
    nudenet_index,
    ocr_index,
    pose,
    regions,
    routers,
    trash as trash_mod,
    video,
)
from .infrastructure.runtime import LibraryProcessLock
from .routers._shared import (
    search_kwargs as _search_kwargs,
    search_kwargs_from_query as _search_kwargs_from_query,
)
from .routers.library import pick_dir
from .routers.maintenance import purge
from .routers.neighborhood import neighborhood
from .routers.pose import pose_analyze
from .routers.regions import clothing_debug
from .routers.search import MAX_QUERY_IMAGE_BYTES
from .routers.settings import SettingsIn, update_settings
from .routers.videos import (
    PresetIn,
    _serve_with_range,
    video_chapters_rebuild,
    video_derived_clear,
    video_file,
    video_rebuild,
    video_rebuild_all,
    video_thumb,
)

_log = logging.getLogger(__name__)


def _configure_test_mode() -> Path | None:
    """Initialize the isolated, password-free frontend test library."""
    if not auth.test_mode_enabled():
        return None
    raw = os.environ.get("LIS_TEST_MEDIA_DIR")
    media_dir = Path(raw) if raw else db.BASE_DIR / "test_img"
    media_dir = media_dir.resolve()
    media_dir.mkdir(parents=True, exist_ok=True)
    db.execute(
        "INSERT OR IGNORE INTO directories(path, added_at) VALUES (?,?)",
        (str(media_dir), db.now()),
    )
    db.set_setting("onboarding_complete", "1")
    db.set_setting("videos_enabled", "1")
    video.set_auto_index_enabled(True)
    return media_dir


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    library_lock = LibraryProcessLock(db.DATA_DIR / ".library.lock")
    library_lock.acquire()
    runner_started = False
    model_manager_started = False
    workers_joined = True
    model_joined = True
    _app.state.library_process_lock = library_lock
    try:
        db.init_db()
        downloads.apply()
        test_media_dir = _configure_test_mode()
        trash_mod.purge_expired()
        try:
            regions.rescore_coverage_from_nudenet()
        except Exception:
            _log.exception("exposure rescore from NudeNet boxes failed")
        try:
            pose.ensure_orientation_rules()
        except Exception:
            _log.exception("re-deriving stored pose orientations failed")
        jobs.bootstrap_handlers()
        jobs.ensure_worker_started()
        runner_started = jobs.runner().started
        try:
            moved_to = models.retire_removed_models()
            if moved_to:
                _log.info("primary CLIP model retired; moving library to %s", moved_to)
                if not jobs.has_active_for("backfill_model", "model", moved_to):
                    indexer.start_model_backfill(moved_to)
                if not jobs.has_active("switch_primary"):
                    jobs.enqueue("switch_primary", {"model": moved_to})
        except Exception:
            _log.exception("moving off a retired CLIP model failed")
        collection_recommender.reconcile_all()
        classifiers.reconcile_gate_versions()
        if test_media_dir is not None and not jobs.has_active("scan_index"):
            indexer.start_scan()
        face_state = face.status()
        if (
            face_state["enabled"]
            and face_state["indexed"] < face_state["total"]
            and not jobs.has_active("face_index")
        ):
            face.start_index()
        from . import moment_sync

        moment_sync.schedule_if_needed()
        if not auth.test_mode_enabled():
            model_manager_started = True
            models.start_lifecycle_manager()
            threading.Thread(
                target=axis_map.warm, name="axis-map-warm", daemon=True
            ).start()
        job_schedule.start()
        await lan_access.manager.startup(_app)
        yield
    finally:
        try:
            await lan_access.manager.shutdown()
            job_schedule.stop()
            if runner_started or jobs.runner().started:
                workers_joined = False
                jobs.request_stop("shutdown")
                workers_joined = jobs.join(timeout=30)
                if not workers_joined:
                    _log.warning(
                        "job workers exceeded shutdown timeout; waiting for join"
                    )
                    workers_joined = jobs.join()
        finally:
            try:
                if model_manager_started:
                    model_joined = False
                    model_joined = bool(models.stop_lifecycle_manager())
            finally:
                if workers_joined and model_joined:
                    library_lock.release()
                    _app.state.library_process_lock = None


app = FastAPI(
    title="OwnLens",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=_lifespan,
)

_VIDEO_ID_PATH = re.compile(
    r"^/api/(?:videos|video-thumb|video-file|similar-frame|neighborhood/video"
    r"|neighborhood/map/video|frame-labels)/([^/]+)(?:/|$)"
)


# Starlette middleware stacks LIFO (last registered runs first on incoming
# requests). Register inner-to-outer so every /api/* request passes auth_gate
# BEFORE _hide_blocked_videos, and security headers + Host-header checks wrap
# every response.
@app.middleware("http")
async def _hide_blocked_videos(request, call_next):
    match = _VIDEO_ID_PATH.match(request.url.path)
    if match:
        try:
            vid = int(match.group(1))
        except ValueError:
            vid = None
        if vid is not None and 0 < vid < 2**63 and minor_guard.is_video_blocked(vid):
            return JSONResponse({"detail": "video not found"}, status_code=404)
    return await call_next(request)


auth.install(app)
app.add_middleware(i18n.LanguageMiddleware)


@app.middleware("http")
async def _security_headers_and_host(request: Request, call_next):
    if not auth.is_allowed_host(request.headers.get("host")):
        response = JSONResponse({"detail": "invalid host"}, status_code=421)
    else:
        response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


for _router in routers.ALL_ROUTERS:
    app.include_router(_router)
app.include_router(nudenet_index.router)
app.include_router(ocr_index.router)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class _ShellNoCache(StaticFiles):
    """Ensure HTML shell responses revalidate while hashed assets stay cached."""

    def file_response(self, full_path, stat_result, scope, status_code: int = 200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        if str(full_path).lower().endswith(".html"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


# Static UI (mounted last so /api/* and shell routes win).
app.mount("/", _ShellNoCache(directory=STATIC_DIR, html=True), name="static")
