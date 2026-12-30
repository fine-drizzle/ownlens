"""Shared validation, query parsing, and orchestration helpers across routers."""

import math
from urllib.parse import parse_qs, quote

from fastapi import HTTPException

from .. import (
    classifiers,
    db,
    i18n,
    indexer,
    jobs,
    labels,
    models,
    nudenet_index,
    pose,
    search as search_mod,
    visual_model,
)
from ..infrastructure.media_response import run_leased_operation
from ..infrastructure.resources import ArtifactLeaseScope, artifact_leases


_ATTACHMENT_STRIP = frozenset('"\\/;')


def sanitize_attachment_filename(name: str, fallback: str = "download") -> str:
    cleaned = "".join(
        "" if (c in _ATTACHMENT_STRIP or ord(c) < 32 or ord(c) == 127) else c
        for c in (name or "")
    ).strip()
    return cleaned or fallback


def attachment_header(name: str, fallback: str = "download") -> str:
    clean_name = sanitize_attachment_filename(name, fallback=fallback)
    ascii_raw = clean_name.encode("ascii", "replace").decode().replace("?", "_")
    ascii_name = sanitize_attachment_filename(ascii_raw, fallback=fallback)
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(clean_name)}"


def parse_ids(csv: str | None) -> list[int]:
    if not csv:
        return []
    try:
        return [int(x) for x in csv.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(
            400,
            {"code": "library_invalid", "message": i18n.tr("圖庫條件格式不正確。"), "axis": None},
        )


def validated_pose_strictness(value: str | None) -> str | None:
    levels = pose.config()["strictness"]
    if value is not None and value not in levels:
        raise HTTPException(400, f"strictness must be one of: {', '.join(levels)}")
    return value


async def video_artifact_operation(video_id, operation, *args, **kwargs):
    # Wait outside AnyIO's shared pool so readers can finish file I/O.
    scope = (
        ArtifactLeaseScope.global_scope()
        if video_id is None
        else ArtifactLeaseScope.video(video_id)
    )
    lease = await artifact_leases.manager.acquire_async(scope, "write")
    return await run_leased_operation(
        operation, lease, *args, lease_owner=lease.owner, **kwargs
    )


def enable_model_action(key: str) -> dict:
    if key not in models.MODEL_REGISTRY:
        raise HTTPException(404, "unknown model")
    enabled = models.enabled_models()
    if key not in enabled:
        models.set_enabled_models(enabled + [key])
    # Backfill this model's embeddings for the existing library in the
    # background (skips images that already have them — see indexer).
    job_id = None
    if not jobs.has_active_for("backfill_model", "model", key):
        job_id = indexer.start_model_backfill(key)
    return {"ok": True, "job_id": job_id}


def set_primary_action(key: str) -> dict:
    if key not in models.MODEL_REGISTRY:
        raise HTTPException(404, "unknown model")
    if key not in models.enabled_models():
        raise HTTPException(400, "model must be enabled before it can be made primary")
    if key == models.primary_model():
        return {"ok": True, "job_id": None}
    # Switching primary retrains every semantic classifier against the new
    # space; the job itself flips the primary setting once it starts, so the
    # switch is atomic with the retrain (classifiers.run_switch_primary_job).
    job_id = jobs.enqueue("switch_primary", {"model": key})
    return {"ok": True, "job_id": job_id}


def visual_set_model_action(key: str) -> dict:
    if key not in visual_model.VISUAL_MODELS:
        raise HTTPException(404, "unknown visual model")
    visual_model.set_active_key(key)
    search_mod.invalidate_embedding_cache()
    classifiers.mark_gates_stale("DINO mode/model changed")
    retrain_job_id = None
    if not jobs.has_active("retrain_all_gates"):
        retrain_job_id = jobs.enqueue(
            "retrain_all_gates", {"reason": "DINO mode/model changed"}
        )
    total = db.query(
        "SELECT COUNT(*) c FROM images WHERE missing=0 AND indexed_at IS NOT NULL"
    )[0]["c"]
    job_id = None
    if visual_model.indexed_count(key) < total:
        job_id = indexer.start_visual_backfill(key)
    return {
        "ok": True,
        "active": key,
        "job_id": job_id,
        "retrain_job_id": retrain_job_id,
    }


SEARCH_QUERY_KEYS = (
    "q", "similar_to", "model", "require", "any_of", "exclude", "alpha", "threshold",
    "dirs", "date_from", "date_to", "name", "media", "collection_id", "collections",
    "persons", "person_count", "exposure", "breast", "genitalia", "buttocks", "nudity",
    "text", "pose_like", "pose_like_space", "pose_like_strictness", "match_mode",
    "sort", "moments",
)


def search_kwargs(
    q: str | None = None, similar_to: int | None = None, model: str | None = None,
    require: str | None = None, any_of: str | None = None, exclude: str | None = None,
    alpha: float = 0.7, threshold: float | None = None,
    dirs: str | None = None, date_from: str | None = None, date_to: str | None = None,
    name: str | None = None, media: str | None = None, collection_id: int | None = None,
    collections: str | None = None,
    persons: str | None = None, person_count: str | None = None,
    exposure: str | None = None, breast: str | None = None,
    genitalia: str | None = None, buttocks: str | None = None,
    nudity: str | None = None, text: str | None = None,
    pose_like: int | None = None, pose_like_space: str = "pose2d",
    pose_like_strictness: str | None = None,
    match_mode: str = "explore", sort: str | None = None,
    moments: bool = False,
) -> dict:
    pose_like_strictness = validated_pose_strictness(pose_like_strictness)
    if match_mode not in ("strict", "explore"):
        raise HTTPException(400, "match_mode must be 'strict' or 'explore'")
    if person_count not in (None, *search_mod.PERSON_COUNT_CHOICES):
        raise HTTPException(400, "person_count must be one of: 1, 2, 3+")
    try:
        exposure_filter = nudenet_index.parse_filter(
            exposure, breast, genitalia, buttocks, nudity
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if sort is not None and sort not in search_mod.BROWSE_SORTS:
        raise HTTPException(
            400, f"sort must be one of {', '.join(search_mod.BROWSE_SORTS)}"
        )
    if threshold is None:
        threshold = float(
            db.get_setting("match_threshold", str(search_mod.DEFAULT_THRESHOLD))
        )
    pose_like_arg = (
        {"image_id": pose_like, "space": pose_like_space,
         "strictness": pose_like_strictness}
        if pose_like is not None
        else None
    )
    return dict(
        q=q or None,
        similar_to=similar_to,
        model=model,
        require=parse_ids(require),
        any_of=parse_ids(any_of),
        exclude=parse_ids(exclude),
        alpha=max(0.0, min(1.0, alpha)),
        threshold=threshold,
        dirs=parse_ids(dirs) or None,
        date_from=date_from,
        date_to=date_to,
        name_like=name,
        media=media,
        collection_id=collection_id,
        collection_ids=parse_ids(collections) or None,
        person_ids=parse_ids(persons),
        person_count=person_count,
        exposure=exposure_filter,
        text=text or None,
        pose_like=pose_like_arg,
        match_mode=match_mode,
        sort=sort,
        moments_only=bool(moments),
    )


def search_kwargs_from_query(query: str) -> dict:
    """Parse an /api/search query string into search_mod.search keyword arguments."""
    raw = {
        k: v[-1]
        for k, v in parse_qs(query or "", keep_blank_values=False).items()
        if k in SEARCH_QUERY_KEYS
    }
    try:
        for key in ("similar_to", "collection_id", "pose_like"):
            if key in raw:
                raw[key] = int(raw[key])
        for key in ("alpha", "threshold"):
            if key in raw:
                raw[key] = float(raw[key])
        if "moments" in raw:
            raw["moments"] = raw["moments"].strip().lower() in ("1", "true", "yes", "on")
    except ValueError:
        raise HTTPException(
            400,
            {"code": "library_invalid", "message": i18n.tr("圖庫條件格式不正確。"), "axis": None},
        )
    return search_kwargs(**raw)


def validate_image_label_target(image_id: int, tag_id: int) -> None:
    if not db.query("SELECT 1 FROM images WHERE id=? AND missing=0", (image_id,)):
        raise HTTPException(404, "image not found")
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise HTTPException(404, "tag not found")


def apply_exclusive_images(image_ids: list[int], tag_id: int) -> None:
    affected: set[int] = set()
    for image_id in image_ids:
        affected.update(labels.apply_exclusive(image_id, tag_id))
    for sib_id in affected:
        classifiers.maybe_auto_retrain(sib_id)


def apply_exclusive_frames(items: list[tuple[int, float]], tag_id: int) -> None:
    affected: set[int] = set()
    for video_id, ts in items:
        affected.update(labels.apply_exclusive_frame(video_id, ts, tag_id))
    for sib_id in affected:
        classifiers.maybe_auto_retrain(sib_id)


def validate_frame_label_target(
    video_id: int, tag_id: int, ts: float | None = None
) -> None:
    videos = db.query("SELECT duration FROM videos WHERE id=? AND missing=0", (video_id,))
    if not videos:
        raise HTTPException(404, "video not found")
    tag = db.query("SELECT feature_space FROM tags WHERE id=?", (tag_id,))
    if not tag:
        raise HTTPException(404, "tag not found")
    if tag[0]["feature_space"] != "semantic":
        raise HTTPException(400, i18n.tr("此特徵空間不支援影片幀"))
    if ts is not None:
        if not math.isfinite(ts) or ts < 0:
            raise HTTPException(400, "timestamp must be a finite non-negative number")
        duration = videos[0]["duration"]
        if duration is not None and ts > float(duration) + 1.0:
            raise HTTPException(400, "timestamp is outside the video duration")
