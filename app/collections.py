"""User-defined collections, lightweight feedback (like/meh/super/less),
and the homepage rails built from them.
"""
from . import db, smart_albums, util, video_bookmarks

# "view" used to be a feedback kind that only updated images.last_viewed_at.
# After view tracking moved to app/media_views.py, that path became a second
# write point: it updated "Recently Viewed" without inserting a media_views
# row, so the lucky-pick exclusion list missed it and just-viewed items were
# immediately recommended again. Keep /api/views as the single write path.
FEEDBACK_KINDS = {"like", "meh", "super", "less"}


def search_scope(collection_ids: list[int]) -> tuple[set[int], set[int], list[str]]:
    """Album filter for search: (image_ids, video_ids, warnings). Multiple
    albums are unioned ("in any of them"). Smart albums evaluate all members
    from their rule (IDs only, no cards, so smart_albums.MAX_MEMBERS does not apply)."""
    image_ids: set[int] = set()
    video_ids: set[int] = set()
    warnings: list[str] = []
    for cid in dict.fromkeys(collection_ids):
        rows = db.query("SELECT name, rule FROM collections WHERE id=?", (cid,))
        if not rows:
            continue
        if rows[0]["rule"]:
            rule = smart_albums.rule_of(cid)
            if rule is None:
                continue
            images, videos = smart_albums.member_ids(rule)
            image_ids |= images
            video_ids |= videos
            continue
        image_ids |= {int(r["image_id"]) for r in db.query(
            "SELECT image_id FROM collection_items WHERE collection_id=?", (cid,))}
        video_ids |= {int(r["video_id"]) for r in db.query(
            "SELECT video_id FROM collection_video_items WHERE collection_id=?", (cid,))}
    return image_ids, video_ids, warnings


def _covers(collection_id: int, limit: int = 3) -> list[dict]:
    """Up to three cover thumbnail references for an album card collage.

    Returns only id/ts, not thumbnail bytes — the frontend already fetches
    /api/thumb and /api/video-thumb. Prefers images, then fills with videos.
    """
    out: list[dict] = []
    for r in db.query(
            "SELECT ci.image_id FROM collection_items ci JOIN images i ON i.id=ci.image_id "
            "WHERE ci.collection_id=? AND i.missing=0 ORDER BY ci.rowid LIMIT ?",
            (collection_id, limit)):
        out.append({"type": "image", "id": r["image_id"]})
    if len(out) < limit:
        for r in db.query(
                "SELECT cv.video_id, cv.evidence_ts FROM collection_video_items cv "
                "JOIN videos v ON v.id=cv.video_id WHERE cv.collection_id=? AND v.missing=0 "
                "ORDER BY cv.rowid LIMIT ?", (collection_id, limit - len(out))):
            out.append({"type": "video", "video_id": r["video_id"],
                        "ts": r["evidence_ts"] or 0})
    return out


def list_collections(manual_only: bool = False) -> list[dict]:
    """manual_only: return only manual albums — smart albums must evaluate
    their full rule (ranking only, no cards, still a full search), so skip them when unused."""
    out = []
    for c in db.query("SELECT * FROM collections ORDER BY name"):
        common = {"id": c["id"], "name": c["name"], "pinned": bool(c["pinned"])}
        if c["rule"]:
            if not manual_only:
                out.append({**common, **_smart_summary(c["rule"])})
            continue
        image_count = db.query(
            "SELECT COUNT(*) n FROM collection_items ci "
            "JOIN images i ON i.id = ci.image_id "
            "WHERE ci.collection_id=? AND i.missing=0", (c["id"],))[0]["n"]
        video_count = db.query(
            "SELECT COUNT(*) n FROM collection_video_items cv "
            "JOIN videos v ON v.id = cv.video_id "
            "WHERE cv.collection_id=? AND v.missing=0", (c["id"],))[0]["n"]
        out.append({**common, "smart": False,
                    "count": image_count + video_count,
                    "image_count": image_count, "video_count": video_count,
                    "covers": _covers(c["id"]),
                    "recommendations_enabled": bool(c["recommendations_enabled"]),
                    "recommendation_min_items": c["recommendation_min_items"]})
    return out


def _smart_summary(raw_rule: str) -> dict:
    """The list-row fields of a smart album: evaluated now, never stored."""
    try:
        rule = smart_albums.parse_rule(raw_rule)
    except smart_albums.RuleError as exc:
        # A rule that no longer parses (a tag it named was deleted and the
        # schema tightened, say) reads as an empty album that says why.
        return {"smart": True, "rule": None, "rule_text": "", "rule_error": str(exc),
                "count": 0, "image_count": 0, "video_count": 0, "covers": [],
                "recommendations_enabled": False, "recommendation_min_items": None}
    cover_refs, total = smart_albums.covers(rule)
    return {"smart": True, "rule": rule.model_dump(by_alias=True),
            "rule_text": smart_albums.describe(rule),
            "count": total, "image_count": None, "video_count": None, "covers": cover_refs,
            "recommendations_enabled": False, "recommendation_min_items": None}


def set_pinned(collection_id: int, pinned: bool) -> bool:
    """Pin or unpin an album. Returns whether the album exists.

    Intentionally keeps alphabetical order: sidebar positions should stay
    predictable rather than jumping the most recently pinned album to the top
    and shifting every previously memorized position.
    """
    if not db.query("SELECT 1 FROM collections WHERE id=?", (collection_id,)):
        return False
    db.execute("UPDATE collections SET pinned=? WHERE id=?",
               (1 if pinned else 0, collection_id))
    return True


def create_collection(name: str, rule: "smart_albums.SmartRule | None" = None) -> int:
    """A manual album, or a smart one when ``rule`` is given.  Smart albums
    never get recommendations: their members come from the rule, and a
    model trained on them would only learn the rule back."""
    if rule is None:
        return db.execute(
            "INSERT INTO collections(name, created_at) VALUES (?,?)", (name.strip(), db.now()))
    return db.execute(
        "INSERT INTO collections(name, created_at, rule, recommendations_enabled) VALUES (?,?,?,0)",
        (name.strip(), db.now(), smart_albums.dump_rule(rule)))


def set_rule(collection_id: int, rule: "smart_albums.SmartRule") -> None:
    db.execute("UPDATE collections SET rule=? WHERE id=?",
               (smart_albums.dump_rule(rule), collection_id))


def delete_collection(collection_id: int) -> None:
    db.execute("DELETE FROM collections WHERE id=?", (collection_id,))


def rename_collection(collection_id: int, name: str) -> None:
    db.execute("UPDATE collections SET name=? WHERE id=?", (name.strip(), collection_id))


def add_to_collection(collection_id: int, image_ids: list[int]) -> int:
    image_ids = list(dict.fromkeys(int(i) for i in image_ids))
    existing = set()
    if image_ids:
        existing = {int(r["image_id"]) for r in db.query(
            f"SELECT image_id FROM collection_items WHERE collection_id=? AND image_id IN "
            f"({','.join('?' * len(image_ids))})", (collection_id, *image_ids))}
    db.executemany(
        "INSERT OR IGNORE INTO collection_items(collection_id, image_id, added_at) VALUES (?,?,?)",
        [(collection_id, iid, db.now()) for iid in image_ids])
    return len([image_id for image_id in image_ids if image_id not in existing])


def add_videos_to_collection(collection_id: int, video_ids: list[int],
                             evidence: dict[int, tuple[float | None, str | None]] | None = None) -> int:
    video_ids = list(dict.fromkeys(int(i) for i in video_ids))
    evidence = evidence or {}
    existing = set()
    if video_ids:
        existing = {int(r["video_id"]) for r in db.query(
            f"SELECT video_id FROM collection_video_items WHERE collection_id=? AND video_id IN "
            f"({','.join('?' * len(video_ids))})", (collection_id, *video_ids))}
    db.executemany(
        """INSERT INTO collection_video_items
           (collection_id, video_id, added_at, evidence_ts, evidence_source)
           VALUES (?,?,?,?,?)
           ON CONFLICT(collection_id, video_id) DO UPDATE SET
             evidence_ts=COALESCE(excluded.evidence_ts, collection_video_items.evidence_ts),
             evidence_source=CASE WHEN excluded.evidence_ts IS NOT NULL
                                  THEN excluded.evidence_source
                                  ELSE collection_video_items.evidence_source END""",
        [(collection_id, vid, db.now(), evidence.get(vid, (None, None))[0],
          evidence.get(vid, (None, None))[1]) for vid in video_ids])
    return len([video_id for video_id in video_ids if video_id not in existing])


def membership_summary(image_ids: list[int], video_ids: list[int]) -> dict:
    """For the "Add to Album" menu: lists only manual albums — smart albums are rule-driven and cannot accept manual additions."""
    image_ids = list(dict.fromkeys(int(i) for i in image_ids))
    video_ids = list(dict.fromkeys(int(i) for i in video_ids))
    total = len(image_ids) + len(video_ids)
    result = []
    for collection in list_collections(manual_only=True):
        matched_images = 0
        matched_videos = 0
        if image_ids:
            matched_images = int(db.query(
                f"SELECT COUNT(*) c FROM collection_items WHERE collection_id=? AND image_id IN "
                f"({','.join('?' * len(image_ids))})",
                (collection["id"], *image_ids))[0]["c"])
        if video_ids:
            matched_videos = int(db.query(
                f"SELECT COUNT(*) c FROM collection_video_items WHERE collection_id=? AND video_id IN "
                f"({','.join('?' * len(video_ids))})",
                (collection["id"], *video_ids))[0]["c"])
        matched = matched_images + matched_videos
        result.append({**collection, "matched_count": matched,
                       "total_selected": total,
                       "all_selected": total > 0 and matched == total})
    return {"total_selected": total, "collections": result}


def remove_from_collection(collection_id: int, image_id: int) -> None:
    db.execute(
        "DELETE FROM collection_items WHERE collection_id=? AND image_id=?", (collection_id, image_id))


def remove_video_from_collection(collection_id: int, video_id: int) -> None:
    db.execute(
        "DELETE FROM collection_video_items WHERE collection_id=? AND video_id=?",
        (collection_id, video_id))


def collection_items(collection_id: int) -> list[dict]:
    """Return a mixed, newest-added-first collection view.

    Image rows keep the legacy ``id`` contract; video rows use ``video_id``
    and an explicit type so the UI can route them to the video player.
    A smart album returns its rule's members, newest taken first.
    """
    rule = smart_albums.rule_of(collection_id)
    if rule is not None:
        return smart_albums.members(rule)["items"]
    if smart_albums.is_smart(collection_id):
        return []
    image_rows = db.query(
        """SELECT ci.image_id, ci.added_at, i.path, i.width, i.height, i.size, i.mtime
           FROM collection_items ci
           JOIN images i ON i.id=ci.image_id AND i.missing=0
           WHERE ci.collection_id=?""", (collection_id,))
    video_rows = db.query(
        """SELECT cv.video_id, cv.added_at, v.path, v.duration, v.play_status, v.vcodec,
                  v.acodec, v.width, v.height,
                  cv.evidence_ts, MIN(f.ts) AS first_ts
           FROM collection_video_items cv
           JOIN videos v ON v.id=cv.video_id AND v.missing=0
           LEFT JOIN video_frames f ON f.video_id=v.id
           WHERE cv.collection_id=?
           GROUP BY cv.video_id, cv.added_at, v.path, v.duration, v.play_status, v.vcodec,
                    v.acodec, v.width, v.height, cv.evidence_ts""",
        (collection_id,))
    items = []
    for row in image_rows:
        items.append({"type": "image", "id": row["image_id"], "path": row["path"],
                      "name": util.basename(row["path"]),
                      "width": row["width"], "height": row["height"],
                      "size": row["size"], "mtime": row["mtime"],
                      "added_at": row["added_at"]})
    # Cover priority: timestamp pointed to when added > latest moment bookmark > first sampled frame.
    covers = video_bookmarks.cover_times() if video_rows else {}
    for row in video_rows:
        ts = row["evidence_ts"]
        if ts is None:
            ts = covers.get(row["video_id"], row["first_ts"])
        ts = None if ts is None else float(ts)
        items.append({"type": "video", "id": row["video_id"], "video_id": row["video_id"],
                      "path": row["path"], "name": util.basename(row["path"]),
                      "duration": row["duration"], "play_status": row["play_status"],
                      "vcodec": row["vcodec"], "acodec": row["acodec"],
                      "width": row["width"], "height": row["height"],
                      "rep_ts": ts, "added_at": row["added_at"]})
    items.sort(key=lambda item: item["added_at"], reverse=True)
    for item in items:
        item.pop("added_at", None)
    return items


def record_feedback(image_id: int, kind: str) -> None:
    if kind not in FEEDBACK_KINDS:
        raise ValueError(f"unknown feedback kind {kind}")
    db.execute("INSERT INTO feedback_events(image_id, kind, created_at) VALUES (?,?,?)",
               (image_id, kind, db.now()))
    if kind in ("like", "super"):
        db.execute("UPDATE images SET rating=? WHERE id=?", (2 if kind == "super" else 1, image_id))
    elif kind == "less":
        db.execute("UPDATE images SET rating=0 WHERE id=?", (image_id,))


def _image_rows(ids: list[int]) -> list[dict]:
    by_id = util.hydrate_image_meta(ids, "id, path, width, height, size, mtime", where="")
    out = []
    for i in ids:
        r = by_id.get(i)
        if r:
            out.append({"id": r["id"], "path": r["path"],
                       "name": util.basename(r["path"]),
                       "width": r["width"], "height": r["height"],
                       "size": r["size"], "mtime": r["mtime"]})
    return out


def homepage(limit: int = 24) -> dict:
    from . import search as search_mod  # local import: avoid a module-load cycle

    recent_added = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE missing=0 ORDER BY indexed_at DESC LIMIT ?", (limit,))]
    recent_viewed = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE missing=0 AND last_viewed_at IS NOT NULL "
        "ORDER BY last_viewed_at DESC LIMIT ?", (limit,))]
    top_rated = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE missing=0 AND rating>0 "
        "ORDER BY rating DESC, indexed_at DESC LIMIT ?", (limit,))]
    unorganized = [r["id"] for r in db.query(
        """SELECT i.id FROM images i WHERE i.missing=0
           AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.image_id=i.id)
           ORDER BY i.indexed_at DESC LIMIT ?""", (limit,))]
    dup_groups = search_mod.duplicate_groups()

    return {
        "recent_added": _image_rows(recent_added),
        "recent_viewed": _image_rows(recent_viewed),
        "top_rated": _image_rows(top_rated),
        "unorganized": _image_rows(unorganized),
        "duplicates": {"group_count": len(dup_groups),
                       "preview": _image_rows([g[0] for g in dup_groups[:limit]])},
        "collections": list_collections()[:limit],
    }


def explore_recent(limit: int = 18) -> dict:
    """Lightweight recent section for the explore page: fetches only recently added (images + videos) and recently viewed, skipping duplicate grouping and smart albums."""
    limit = max(1, min(int(limit), 60))
    img_added = db.query(
        "SELECT id, path, width, height, size, mtime, indexed_at FROM images "
        "WHERE missing=0 AND indexed_at IS NOT NULL "
        "ORDER BY indexed_at DESC LIMIT ?", (limit,))
    vid_added = db.query(
        """SELECT v.id, v.path, v.duration, v.play_status, v.vcodec, v.acodec,
                  v.width, v.height, v.indexed_at, MIN(f.ts) AS first_ts
           FROM videos v
           LEFT JOIN video_frames f ON f.video_id=v.id
           WHERE v.missing=0 AND v.indexed_at IS NOT NULL
           GROUP BY v.id
           ORDER BY v.indexed_at DESC LIMIT ?""", (limit,))
    covers = video_bookmarks.cover_times() if vid_added else {}
    merged: list[tuple[str, dict]] = []
    for r in img_added:
        merged.append((r["indexed_at"] or "", {
            "type": "image", "id": r["id"], "path": r["path"],
            "name": r["path"].replace("\\", "/").rsplit("/", 1)[-1],
            "width": r["width"], "height": r["height"],
            "size": r["size"], "mtime": r["mtime"],
        }))
    for r in vid_added:
        ts = covers.get(r["id"], r["first_ts"])
        merged.append((r["indexed_at"] or "", {
            "type": "video", "id": r["id"], "video_id": r["id"], "path": r["path"],
            "name": r["path"].replace("\\", "/").rsplit("/", 1)[-1],
            "duration": r["duration"], "play_status": r["play_status"],
            "vcodec": r["vcodec"], "acodec": r["acodec"],
            "width": r["width"], "height": r["height"],
            "rep_ts": None if ts is None else float(ts),
        }))
    merged.sort(key=lambda pair: pair[0], reverse=True)
    recent_added = [item for _, item in merged[:limit]]

    recent_viewed_ids = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE missing=0 AND last_viewed_at IS NOT NULL "
        "ORDER BY last_viewed_at DESC LIMIT ?", (limit,))]
    recent_viewed = [{**row, "type": "image"} for row in _image_rows(recent_viewed_ids)]
    return {"recent_added": recent_added, "recent_viewed": recent_viewed}


def explore_tag_covers(tag_ids: list[int]) -> dict[str, dict | None]:
    """Fetch one representative cover per tag in a single call (top-scored image -> positive image -> positive video frame), avoiding N separate frontend searches."""
    unique_ids = list(dict.fromkeys(int(tid) for tid in tag_ids if int(tid) > 0))[:24]
    out: dict[str, dict | None] = {}
    for tid in unique_ids:
        row = db.query(
            """SELECT i.id, i.width, i.height, i.mtime
               FROM scores s
               JOIN images i ON i.id = s.image_id AND i.missing = 0
               LEFT JOIN labels l ON l.image_id = i.id AND l.tag_id = s.tag_id
               WHERE s.tag_id = ? AND (l.value IS NULL OR l.value >= 0)
               ORDER BY CASE WHEN l.value = 1 THEN 1 ELSE 0 END DESC, s.score DESC
               LIMIT 1""", (tid,))
        if row:
            r = row[0]
            out[str(tid)] = {"type": "image", "id": r["id"], "width": r["width"],
                             "height": r["height"], "mtime": r["mtime"]}
            continue
        pos = db.query(
            """SELECT i.id, i.width, i.height, i.mtime
               FROM labels l
               JOIN images i ON i.id = l.image_id AND i.missing = 0
               WHERE l.tag_id = ? AND l.value = 1
               ORDER BY l.labeled_at DESC LIMIT 1""", (tid,))
        if pos:
            r = pos[0]
            out[str(tid)] = {"type": "image", "id": r["id"], "width": r["width"],
                             "height": r["height"], "mtime": r["mtime"]}
            continue
        frame = db.query(
            """SELECT fl.video_id, fl.ts, v.width, v.height
               FROM frame_labels fl
               JOIN videos v ON v.id = fl.video_id AND v.missing = 0
               WHERE fl.tag_id = ? AND fl.value = 1
               ORDER BY fl.labeled_at DESC LIMIT 1""", (tid,))
        if frame:
            r = frame[0]
            out[str(tid)] = {"type": "video", "video_id": r["video_id"],
                             "rep_ts": float(r["ts"] or 0),
                             "width": r["width"], "height": r["height"]}
            continue
        out[str(tid)] = None
    return out
