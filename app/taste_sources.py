"""Explicit taste inputs for Lucky; archival membership need not mean preference.

Unconfigured libraries keep the historical all-source behavior. A first save
turns collection/tag choices into an allowlist, so future archives or taxonomy
tags do not silently become taste signals. This setting does not change labels,
album training, or the discovery exclusion history.
"""
from __future__ import annotations

import json

from . import db

SETTING_KEY = "lucky.taste_sources.v1"
FIELDS = {"collection_ids", "tag_ids", "ratings_enabled", "views_enabled"}
# Added after the first saves existed: optional on input, and an older saved
# selection without it means "not chosen" (allowlist semantics), never "on".
OPTIONAL_FIELDS = {"moments_enabled"}
MAX_ID = 2**63 - 1


def _validate(payload: dict) -> dict:
    if not isinstance(payload, dict) or not FIELDS <= set(payload) <= FIELDS | OPTIONAL_FIELDS:
        raise ValueError("Provide collection_ids, tag_ids, ratings_enabled and views_enabled")
    result = {}
    for field in ("collection_ids", "tag_ids"):
        values = payload[field]
        if not isinstance(values, list) or any(
                type(value) is not int or not 0 < value <= MAX_ID for value in values):
            raise ValueError(f"{field} must be a list of positive integer IDs")
        result[field] = sorted(set(values))
    for field in ("ratings_enabled", "views_enabled", "moments_enabled"):
        value = payload.get(field, False)
        if type(value) is not bool:
            raise ValueError(f"{field} must be true or false")
        result[field] = value
    return result


def _stored_selection() -> dict | None:
    raw = db.get_setting(SETTING_KEY)
    if raw is None:
        return None
    try:
        return _validate(json.loads(raw))
    except (ValueError, TypeError):
        # Corrupt explicit settings must not silently re-enable archival data.
        return {"collection_ids": [], "tag_ids": [],
                "ratings_enabled": False, "views_enabled": False, "moments_enabled": False}


def get_selection() -> dict:
    """Lightweight resolved settings for recommendation requests."""
    selection = _stored_selection()
    if selection is not None:
        return selection
    return {"collection_ids": [int(row["id"]) for row in db.query("SELECT id FROM collections ORDER BY id")],
            "tag_ids": [int(row["id"]) for row in db.query("SELECT id FROM tags ORDER BY id")],
            "ratings_enabled": True, "views_enabled": True, "moments_enabled": True}


def selection_signature(selection: dict) -> tuple:
    return (tuple(selection["collection_ids"]), tuple(selection["tag_ids"]),
            selection["ratings_enabled"], selection["views_enabled"],
            selection.get("moments_enabled", False))


def get_sources() -> dict:
    """GET /api/lucky/sources. Counts describe alive positive seed media."""
    configured = db.get_setting(SETTING_KEY) is not None
    selection = get_selection()
    collections = [dict(row) for row in db.query("""
        SELECT c.id, c.name, COALESCE(i.n, 0) AS image_count,
               COALESCE(v.n, 0) AS video_count FROM collections c
        LEFT JOIN (SELECT ci.collection_id, COUNT(*) AS n FROM collection_items ci
                   JOIN images i ON i.id=ci.image_id AND i.missing=0
                   GROUP BY ci.collection_id) i ON i.collection_id=c.id
        LEFT JOIN (SELECT cv.collection_id, COUNT(*) AS n FROM collection_video_items cv
                   JOIN videos v ON v.id=cv.video_id AND v.missing=0
                   GROUP BY cv.collection_id) v ON v.collection_id=c.id
        ORDER BY c.name COLLATE NOCASE, c.id""")]
    tags = [dict(row) for row in db.query("""
        SELECT t.id, t.name, COALESCE(i.n, 0) AS image_count,
               COALESCE(v.n, 0) AS video_count FROM tags t
        LEFT JOIN (SELECT l.tag_id, COUNT(*) AS n FROM labels l
                   JOIN images i ON i.id=l.image_id AND i.missing=0
                   WHERE l.value=1 GROUP BY l.tag_id) i ON i.tag_id=t.id
        LEFT JOIN (SELECT fl.tag_id, COUNT(DISTINCT fl.video_id) AS n FROM frame_labels fl
                   JOIN videos v ON v.id=fl.video_id AND v.missing=0
                   WHERE fl.value=1 GROUP BY fl.tag_id) v ON v.tag_id=t.id
        ORDER BY t.name COLLATE NOCASE, t.id""")]
    for rows, field in ((collections, "collection_ids"), (tags, "tag_ids")):
        enabled = set(selection[field])
        for row in rows:
            row["enabled"] = int(row["id"]) in enabled
        # Deleted sources are omitted from the editable selection.
        selection[field] = sorted(int(row["id"]) for row in rows if row["enabled"])
    moment_count = db.query("SELECT COUNT(*) n FROM video_bookmarks b JOIN videos v "
                            "ON v.id=b.video_id AND v.missing=0")[0]["n"]
    return {"configured": configured, "policy": "selected" if configured else "legacy_all",
            "settings": selection, "collections": collections, "tags": tags,
            "moment_count": moment_count,
            "moment_policy": "只有逐時刻選入「用於推薦」的收藏會影響推薦，用的是那一刻建好的可搜尋幀；新收藏預設只保存。",
            "explanation": (
                "已使用你選定的來源；新相簿與新標籤預設不加入。停用來源不會清除收藏、標記或瀏覽紀錄。"
                if configured else
                "沿用既有推薦：所有相簿、正向標籤、高評分與近期瀏覽都會影響喜好。整理歸檔不一定代表喜歡；儲存後只採用選定來源，新相簿與標籤需自行加入。")}


def update_sources(payload: dict) -> dict:
    """PUT /api/lucky/sources; complete replacement, ValueError means HTTP 400."""
    selection = _validate(payload)
    with db.transaction():
        for field, table in (("collection_ids", "collections"), ("tag_ids", "tags")):
            known = {int(row["id"]) for row in db.query(f"SELECT id FROM {table}")}
            if not set(selection[field]) <= known:
                raise ValueError(f"{field} contains a deleted or unknown source; reload the list")
        db.set_setting(SETTING_KEY, json.dumps(selection, separators=(",", ":")))
    from . import lucky
    lucky.invalidate_profile_cache()
    return get_sources()
