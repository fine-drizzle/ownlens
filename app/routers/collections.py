"""Collections, smart albums, collection recommendations, feedback, and media views routes."""

import sqlite3

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import (
    collection_recommender,
    collections,
    db,
    i18n,
    media_views,
    nudenet_index,
    smart_albums,
)

router = APIRouter()

COLLECTION_SORTS = ("added", "nudity_desc", "nudity_asc")


class CollectionIn(BaseModel):
    name: str


class CollectionCreateIn(BaseModel):
    name: str
    rule: dict | None = None


class CollectionRuleIn(BaseModel):
    rule: dict


class CollectionVideoIn(BaseModel):
    video_id: int
    evidence_ts: float | None = None
    evidence_source: str | None = None


class CollectionItemsIn(BaseModel):
    image_ids: list[int] = []
    video_ids: list[int] = []
    videos: list[CollectionVideoIn] = []


class CollectionRecommendationSettingsIn(BaseModel):
    enabled: bool | None = None
    min_items: int | None = None
    use_global_min: bool = False


class CollectionGlobalSettingsIn(BaseModel):
    min_items: int


class CollectionRecommendationItemIn(BaseModel):
    type: str
    id: int | None = None
    video_id: int | None = None
    rep_ts: float | None = None


class CollectionRecommendationItemsIn(BaseModel):
    items: list[CollectionRecommendationItemIn] = []


def _require_collection(collection_id: int):
    rows = db.query(
        "SELECT id, name, recommendations_enabled, recommendation_min_items, rule "
        "FROM collections WHERE id=?",
        (collection_id,),
    )
    if not rows:
        raise HTTPException(404, "collection not found")
    return rows[0]


def _require_manual_collection(collection_id: int):
    row = _require_collection(collection_id)
    if row["rule"]:
        raise HTTPException(
            409,
            i18n.tr("智慧相簿的內容由規則決定,不能手動加入或移除;要改內容請改規則。"),
        )
    return row


def _parse_smart_rule(raw: dict):
    try:
        return smart_albums.parse_rule(raw)
    except smart_albums.RuleError as exc:
        raise HTTPException(400, str(exc))


def _sort_album_items(items: list[dict], sort: str) -> list[dict]:
    if sort == "added":
        return items
    return nudenet_index.sort_by_exposure(items, descending=sort == "nudity_desc")


def _neutral_recommendation_items(
    body: CollectionRecommendationItemsIn, require_media: bool = False
):
    items = []
    for item in body.items:
        media_id = item.video_id if item.type == "video" else item.id
        if item.type not in ("image", "video") or media_id is None or media_id <= 0:
            raise HTTPException(400, "each item must identify an image or video")
        if require_media:
            table = "videos" if item.type == "video" else "images"
            if not db.query(f"SELECT id FROM {table} WHERE id=?", (media_id,)):
                raise HTTPException(400, "recommendation media no longer exists")
        items.append(item.model_dump())
    return items


@router.get("/api/collections")
def get_collections():
    return collections.list_collections()


@router.post("/api/collections")
def create_collection(body: CollectionCreateIn):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "empty collection name")
    rule = _parse_smart_rule(body.rule) if body.rule is not None else None
    try:
        cid = collections.create_collection(name, rule)
    except Exception:
        raise HTTPException(409, "collection already exists")
    return {"id": cid, "smart": rule is not None}


@router.post("/api/smart-albums/preview")
def preview_smart_album(body: CollectionRuleIn):
    rule = _parse_smart_rule(body.rule)
    return {
        "rule": rule.model_dump(by_alias=True),
        "rule_text": smart_albums.describe(rule),
        "count": smart_albums.count(rule),
    }


@router.post("/api/collections/membership")
def collection_membership(body: CollectionItemsIn):
    video_ids = [*body.video_ids, *(item.video_id for item in body.videos)]
    return collections.membership_summary(body.image_ids, video_ids)


@router.get("/api/collection-recommendation-settings")
def collection_recommendation_settings():
    return {"min_items": collection_recommender.global_min_items()}


@router.patch("/api/collection-recommendation-settings")
def update_collection_recommendation_settings(body: CollectionGlobalSettingsIn):
    return {"min_items": collection_recommender.set_global_min_items(body.min_items)}


@router.put("/api/collections/{collection_id}/rule")
def set_collection_rule(collection_id: int, body: CollectionRuleIn):
    row = _require_collection(collection_id)
    if not row["rule"]:
        raise HTTPException(409, i18n.tr("這是手動相簿;只有智慧相簿有規則。"))
    rule = _parse_smart_rule(body.rule)
    collections.set_rule(collection_id, rule)
    return {
        "id": collection_id,
        "rule": rule.model_dump(by_alias=True),
        "rule_text": smart_albums.describe(rule),
    }


class CollectionPinIn(BaseModel):
    pinned: bool


@router.patch("/api/collections/{collection_id}/pin")
def pin_collection(collection_id: int, body: CollectionPinIn):
    if not collections.set_pinned(collection_id, body.pinned):
        raise HTTPException(404, "collection not found")
    return {"id": collection_id, "pinned": body.pinned}


@router.delete("/api/collections/{collection_id}")
def delete_collection(collection_id: int):
    _require_collection(collection_id)
    collections.delete_collection(collection_id)
    return {"ok": True}


@router.patch("/api/collections/{collection_id}/rename")
def rename_collection(collection_id: int, body: CollectionIn):
    _require_collection(collection_id)
    name = body.name.strip()
    if not name:
        raise HTTPException(400, i18n.tr("相簿名稱不能為空"))
    try:
        collections.rename_collection(collection_id, name)
    except sqlite3.IntegrityError:
        raise HTTPException(409, "collection already exists")
    return {"id": collection_id, "name": name}


@router.get("/api/collections/{collection_id}/items")
def collection_items(collection_id: int, sort: str = "added"):
    if sort not in COLLECTION_SORTS:
        raise HTTPException(400, f"sort must be one of {', '.join(COLLECTION_SORTS)}")
    row = _require_collection(collection_id)
    if row["rule"]:
        try:
            rule = smart_albums.parse_rule(row["rule"])
        except smart_albums.RuleError as exc:
            return {
                "id": row["id"],
                "name": row["name"],
                "smart": True,
                "rule": None,
                "rule_text": "",
                "rule_error": str(exc),
                "items": [],
                "total": 0,
                "truncated": False,
                "warnings": [],
                "recommendations_enabled": False,
                "recommendation_min_items": None,
                "recommendation": None,
            }
        got = smart_albums.members(rule)
        return {
            "id": row["id"],
            "name": row["name"],
            "smart": True,
            "rule": rule.model_dump(by_alias=True),
            "rule_text": smart_albums.describe(rule),
            "items": _sort_album_items(got["items"], sort),
            "total": got["total"],
            "truncated": got["truncated"],
            "warnings": got["warnings"],
            "recommendations_enabled": False,
            "recommendation_min_items": None,
            "recommendation": None,
        }
    return {
        "id": row["id"],
        "name": row["name"],
        "smart": False,
        "recommendations_enabled": bool(row["recommendations_enabled"]),
        "recommendation_min_items": row["recommendation_min_items"],
        "items": _sort_album_items(collections.collection_items(collection_id), sort),
        "recommendation": collection_recommender.status(collection_id),
    }


@router.post("/api/collections/{collection_id}/add")
def add_to_collection(collection_id: int, body: CollectionItemsIn):
    _require_manual_collection(collection_id)
    video_ids = list(
        dict.fromkeys([*body.video_ids, *(item.video_id for item in body.videos)])
    )
    evidence = {
        item.video_id: (item.evidence_ts, item.evidence_source)
        for item in body.videos
        if item.evidence_ts is not None
    }
    try:
        with db.transaction():
            added_images = collections.add_to_collection(collection_id, body.image_ids)
            added_videos = collections.add_videos_to_collection(
                collection_id, video_ids, evidence
            )
    except Exception as exc:
        raise HTTPException(400, f"invalid collection media: {exc}")
    collection_recommender.reconcile(
        collection_id, force=bool(body.image_ids or video_ids)
    )
    requested = len(set(body.image_ids)) + len(set(video_ids))
    added = added_images + added_videos
    return {
        "ok": True,
        "added_count": added,
        "already_present_count": max(0, requested - added),
        "added_images": added_images,
        "added_videos": added_videos,
    }


@router.post("/api/collections/{collection_id}/remove")
def remove_from_collection(collection_id: int, body: CollectionItemsIn):
    _require_manual_collection(collection_id)
    video_ids = list(
        dict.fromkeys([*body.video_ids, *(item.video_id for item in body.videos)])
    )
    with db.transaction():
        for img_id in body.image_ids:
            collections.remove_from_collection(collection_id, img_id)
        for video_id in video_ids:
            collections.remove_video_from_collection(collection_id, video_id)
    collection_recommender.reconcile(collection_id, force=True)
    return {"ok": True}


@router.get("/api/collections/{collection_id}/recommendations")
def collection_recommendations(
    collection_id: int, media: str = "all", limit: int = 60, offset: int = 0
):
    _require_collection(collection_id)
    media_type = "image" if media == "photo" else media
    return collection_recommender.recommendations(
        collection_id, media=media_type, limit=limit, offset=offset
    )


@router.post("/api/collections/{collection_id}/recommendations/retrain")
def retrain_collection_recommendations(collection_id: int):
    _require_manual_collection(collection_id)
    collection_recommender.reconcile(collection_id)
    return collection_recommender.status(collection_id)


@router.patch("/api/collections/{collection_id}/recommendation-settings")
def update_one_collection_recommendation_settings(
    collection_id: int, body: CollectionRecommendationSettingsIn
):
    _require_manual_collection(collection_id)
    return collection_recommender.set_collection_settings(
        collection_id,
        enabled=body.enabled,
        min_items=body.min_items,
        use_global_min=body.use_global_min,
    )


@router.post("/api/collections/{collection_id}/recommendations/accept")
def accept_collection_recommendations(
    collection_id: int, body: CollectionRecommendationItemsIn
):
    _require_manual_collection(collection_id)
    image_ids = [
        item.id for item in body.items if item.type == "image" and item.id is not None
    ]
    videos = [
        item
        for item in body.items
        if item.type == "video" and item.video_id is not None
    ]
    evidence = {
        int(item.video_id): (item.rep_ts, "recommendation") for item in videos
    }
    with db.transaction():
        added_images = collections.add_to_collection(collection_id, image_ids)
        added_videos = collections.add_videos_to_collection(
            collection_id, [int(item.video_id) for item in videos], evidence
        )
        for item in body.items:
            media_id = item.video_id if item.type == "video" else item.id
            if media_id is None:
                continue
            db.execute(
                "DELETE FROM collection_recommendations WHERE collection_id=? AND media_type=? AND media_id=?",
                (collection_id, item.type, media_id),
            )
            db.execute(
                "DELETE FROM collection_recommendation_feedback WHERE collection_id=? AND media_type=? AND media_id=?",
                (collection_id, item.type, media_id),
            )
            db.execute(
                "DELETE FROM collection_recommendation_skips WHERE collection_id=? AND media_type=? AND media_id=?",
                (collection_id, item.type, media_id),
            )
    collection_recommender.reconcile(collection_id, force=True)
    return {
        "ok": True,
        "added_count": added_images + added_videos,
        "added_images": added_images,
        "added_videos": added_videos,
    }


@router.post("/api/collections/{collection_id}/recommendations/dismiss")
def dismiss_collection_recommendations(
    collection_id: int, body: CollectionRecommendationItemsIn
):
    _require_collection(collection_id)
    items = [
        {
            "type": item.type,
            "id": item.id,
            "video_id": item.video_id,
            "rep_ts": item.rep_ts,
        }
        for item in body.items
    ]
    return {"ok": True, "count": collection_recommender.dismiss(collection_id, items)}


@router.delete("/api/collections/{collection_id}/recommendation-feedback")
def clear_collection_recommendation_feedback(collection_id: int):
    _require_collection(collection_id)
    return {"ok": True, "count": collection_recommender.clear_feedback(collection_id)}


@router.post("/api/collections/{collection_id}/recommendations/skip")
def skip_collection_recommendations(
    collection_id: int, body: CollectionRecommendationItemsIn
):
    _require_manual_collection(collection_id)
    items = _neutral_recommendation_items(body, require_media=True)
    return {"ok": True, "count": collection_recommender.skip(collection_id, items)}


@router.get("/api/collections/{collection_id}/recommendation-skips")
def list_collection_recommendation_skips(collection_id: int):
    _require_manual_collection(collection_id)
    return collection_recommender.list_skips(collection_id)


@router.post("/api/collections/{collection_id}/recommendation-skips/restore")
def restore_collection_recommendation_skips(
    collection_id: int, body: CollectionRecommendationItemsIn
):
    _require_manual_collection(collection_id)
    return {
        "ok": True,
        "count": collection_recommender.restore_skips(
            collection_id, _neutral_recommendation_items(body)
        ),
    }


@router.delete("/api/collections/{collection_id}/recommendation-skips")
def clear_collection_recommendation_skips(collection_id: int):
    _require_manual_collection(collection_id)
    return {"ok": True, "count": collection_recommender.clear_skips(collection_id)}


class FeedbackIn(BaseModel):
    image_id: int
    kind: str


@router.post("/api/feedback")
def feedback(body: FeedbackIn):
    try:
        collections.record_feedback(body.image_id, body.kind)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True}


class ViewIn(BaseModel):
    media: str
    media_id: int
    ts: float | None = None
    dwell_ms: int | None = None
    source: str | None = None


@router.post("/api/views")
def record_media_view(body: ViewIn):
    try:
        media_views.record(
            body.media, body.media_id, ts=body.ts,
            dwell_ms=body.dwell_ms, source=body.source,
        )
    except (ValueError, OverflowError) as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True}
