"""View events: which media the user opened and for how long.

Opening an item is the cheapest implicit interest signal — it requires no
explicit button press. Albums, labels, and ratings are deliberate but sparse;
views are abundant but individually weak (even a quick glance counts), so this
module simply records them faithfully and leaves weighting to readers such as
``app/lucky.py``.

Each open appends a row rather than UPSERTing: opening an image five times vs.
once are different signals that merging would destroy.

Intentionally separate from ``feedback_events``: that table only tracks
``image_id`` and a single timestamp, so it cannot store videos or dwell time.
Here ``(media, media_id)`` handles both photos and videos uniformly.
"""
from __future__ import annotations

from . import db, i18n, util

MEDIA_KINDS = ("image", "video")
RECENT_LIMIT = 200          # Max distinct media to look back when aggregating
# Rows scanned backward along created_at per requested media item when finding
# recently opened items. Keeps lookup cost independent of total table size:
# media_views can grow to hundreds of thousands of rows, and Lucky calls
# recent_engagement() on every draw.
RECENT_SCAN_PER_MEDIA = 40
# SQLite INTEGER is signed 64-bit; larger values raise OverflowError on bind
# instead of cleanly yielding "not found". Reject them upfront as invalid input.
MAX_SQLITE_INT = 2 ** 63 - 1
MAX_DWELL_MS = 24 * 60 * 60 * 1000     # >1 day dwell in one open can only be bogus data
MAX_SOURCE_LEN = 64                    # Fixed set of short source tags; keep bounded


def record(media: str, media_id: int, ts: float | None = None,
           dwell_ms: int | None = None, source: str | None = None) -> None:
    """Record one open event. Missing media or out-of-range parameters raise ValueError."""
    if media not in MEDIA_KINDS:
        raise ValueError(f"unknown media kind {media}")
    media_id = int(media_id)
    if not 0 < media_id <= MAX_SQLITE_INT:
        raise ValueError(f"{media} {media_id} not found")
    table = "images" if media == "image" else "videos"
    exists = db.query(f"SELECT 1 FROM {table} WHERE id=? AND missing=0", (media_id,))
    if not exists:
        raise ValueError(f"{media} {media_id} not found")

    # max() clamps negatives and NaN (comparisons with NaN are False, yielding 0.0); min() enforces upper bound.
    ts = None if ts is None else min(float(MAX_SQLITE_INT), max(0.0, float(ts)))
    dwell_ms = None if dwell_ms is None else min(MAX_DWELL_MS, max(0, int(dwell_ms)))
    source = str(source)[:MAX_SOURCE_LEN] if source else None

    now = db.now()
    # Both writes describe the same event; keep them atomic so "recently viewed"
    # and Lucky engagement signals never diverge on a mid-way failure.
    with db.transaction():
        db.execute(
            "INSERT INTO media_views(media, media_id, ts, dwell_ms, source, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (media, media_id, ts, dwell_ms, source, now))
        if media == "image":
            # The home screen's "Recently viewed" row still reads this column; keep it current.
            db.execute("UPDATE images SET last_viewed_at=? WHERE id=?", (now, media_id))


def _recent_keys(limit: int) -> list[dict]:
    """Recently opened media (newest first), returning only media / media_id / last_at.

    Scans a fixed window backward along ``idx_media_views_created`` via
    ``ORDER BY created_at DESC LIMIT`` before grouping, so cost stays constant
    regardless of total table size.

    Trade-off: if the user repeatedly opened only a few items, fewer than
    ``limit`` distinct media may appear in the window. That accurately reflects
    "recently opened", and the window is 40x ``limit``.
    """
    return [row for row in db.query(
        """SELECT media, media_id, MAX(created_at) AS last_at FROM (
               SELECT media, media_id, created_at FROM media_views
                ORDER BY created_at DESC LIMIT ?)
            GROUP BY media, media_id
            ORDER BY last_at DESC, media_id DESC
            LIMIT ?""", (limit * RECENT_SCAN_PER_MEDIA, limit))
        if row["media"] in MEDIA_KINDS]


def _alive(by_kind: dict[str, list[int]]) -> set[tuple[str, int]]:
    """Subset of these media that are still present (not missing). Queried per table."""
    alive: set[tuple[str, int]] = set()
    for kind, ids in by_kind.items():
        table = "images" if kind == "image" else "videos"
        holes = ",".join("?" * len(ids))
        for row in db.query(
                f"SELECT id FROM {table} WHERE missing=0 AND id IN ({holes})", tuple(ids)):
            alive.add((kind, int(row["id"])))
    return alive


def recent_engagement(limit: int = RECENT_LIMIT) -> list[dict]:
    """Recently opened media (newest first), aggregated to one row per item.

    Returns media / media_id / opens / dwell_ms (cumulative) / rep_ts (video
    representative timestamp) / last_at.

    ``rep_ts`` uses the longest-dwell view rather than the last view: the
    segment the user lingered on best represents what they watched, whereas the
    last position may just be a scrub before closing.

    Selects candidate keys via ``_recent_keys`` (fixed cost), then aggregates
    full history for only those items using ``idx_media_views_media``. Opens
    and dwell totals therefore include full history outside the scan window.
    """
    limit = max(1, int(limit))
    recent = _recent_keys(limit)
    if not recent:
        return []

    by_kind: dict[str, list[int]] = {}
    for row in recent:
        by_kind.setdefault(row["media"], []).append(int(row["media_id"]))

    stats: dict[tuple[str, int], dict] = {}
    for kind, ids in by_kind.items():
        holes = ",".join("?" * len(ids))
        for row in db.query(
                f"""SELECT media_id, COUNT(*) AS opens,
                           SUM(COALESCE(dwell_ms, 0)) AS dwell_ms
                      FROM media_views WHERE media=? AND media_id IN ({holes})
                     GROUP BY media_id""", (kind, *ids)):
            stats[(kind, int(row["media_id"]))] = {
                "opens": int(row["opens"]), "dwell_ms": int(row["dwell_ms"] or 0),
                "rep_ts": None}
        # Fetch representative positions in one query instead of per-media subqueries.
        # Ascending order means the last assignment wins (longest dwell, ties broken by latest id).
        for row in db.query(
                f"""SELECT media_id, ts FROM media_views
                     WHERE media=? AND media_id IN ({holes}) AND ts IS NOT NULL
                     ORDER BY media_id, COALESCE(dwell_ms, 0) ASC, id ASC""", (kind, *ids)):
            entry = stats.get((kind, int(row["media_id"])))
            if entry is not None:
                entry["rep_ts"] = row["ts"]

    alive = _alive(by_kind)
    out = []
    for row in recent:
        key = (row["media"], int(row["media_id"]))
        entry = stats.get(key)
        if key not in alive or entry is None:
            continue
        out.append({"media": key[0], "media_id": key[1], "opens": entry["opens"],
                    "dwell_ms": entry["dwell_ms"], "last_at": row["last_at"],
                    "rep_ts": entry["rep_ts"]})
    return out


MAP_START_LOOKBACK = 200


def _min_quality(strictness: str | None) -> float:
    from . import pose as pose_mod
    return float(pose_mod.strictness_params(strictness)["min_quality"])


def _images_with_people(image_ids: list[int], min_quality: float) -> dict[int, int]:
    """image_id -> count of people passing the quality threshold (omits zero-person images)."""
    if not image_ids:
        return {}
    rows = util.query_in_chunks(
        "SELECT p.image_id, COUNT(*) n FROM pose_instances p "
        "JOIN images i ON i.id = p.image_id "
        "WHERE i.missing = 0 AND p.quality2d >= ? AND p.image_id IN ({holes}) "
        "GROUP BY p.image_id",
        image_ids,
        prefix_args=(min_quality,),
    )
    return {int(r["image_id"]): int(r["n"]) for r in rows}


def _frame_with_people(video_id: int, near_ts: float | None,
                       min_quality: float) -> tuple[float, int] | None:
    """Sampled frame with people in this video nearest to near_ts: (ts, person_count), or None."""
    rows = db.query(
        f"""SELECT p.ts, COUNT(*) n FROM video_pose_instances p
              JOIN videos v ON v.id = p.video_id
             WHERE p.video_id = ? AND v.missing = 0 AND p.quality2d >= ?
               AND {db.not_reference_frame('p')}
             GROUP BY p.ts
             ORDER BY ABS(p.ts - ?), p.ts
             LIMIT 1""", (video_id, min_quality, float(near_ts or 0.0)))
    return (float(rows[0]["ts"]), int(rows[0]["n"])) if rows else None


def _media_names(table: str, ids: list[int]) -> dict[int, str]:
    rows = util.query_in_chunks(f"SELECT id, path FROM {table} WHERE id IN ({{holes}})", ids)
    return {int(r["id"]): util.basename(r["path"]) for r in rows}


def pick_map_start(strictness: str | None = None) -> dict:
    """Starting item for the Explore map: most recently viewed item containing people.

    Returns {center, source, persons, viewed_at?, message?}.
    source: ``viewed`` / ``added`` / ``None``.
    """
    min_quality = _min_quality(strictness)
    recent = recent_engagement(MAP_START_LOOKBACK)

    people = _images_with_people(
        [r["media_id"] for r in recent if r["media"] == "image"], min_quality)
    for row in recent:
        media_id = int(row["media_id"])
        if row["media"] == "image":
            if media_id not in people:
                continue
            name = _media_names("images", [media_id]).get(media_id)
            return {"center": {"type": "image", "id": media_id, "name": name},
                    "source": "viewed",
                    "persons": people[media_id], "viewed_at": row["last_at"]}
        frame = _frame_with_people(media_id, row["rep_ts"], min_quality)
        if frame is None:
            continue
        name = _media_names("videos", [media_id]).get(media_id)
        return {"center": {"type": "video", "video_id": media_id, "ts": frame[0], "name": name},
                "source": "viewed",
                "persons": frame[1], "viewed_at": row["last_at"]}

    rows = db.query(
        """SELECT i.id, COUNT(*) n FROM images i
             JOIN pose_instances p ON p.image_id = i.id
            WHERE i.missing = 0 AND p.quality2d >= ?
            GROUP BY i.id
            ORDER BY i.indexed_at DESC, i.id DESC
            LIMIT 1""", (min_quality,))
    if rows:
        image_id = int(rows[0]["id"])
        return {"center": {"type": "image", "id": image_id,
                           "name": _media_names("images", [image_id]).get(image_id)},
                "source": "added", "persons": int(rows[0]["n"])}
    return {"center": None, "source": None, "persons": 0,
            "message": i18n.tr("圖庫裡還沒有偵測到人物的照片。先到設定建立姿態索引,"
                               "或加入有人物的照片。")}
