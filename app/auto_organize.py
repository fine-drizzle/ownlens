"""Auto-organize the library once a tag's classifier is trusted enough
(legacy/docs/PLAN-AUTO-ORGANIZE.md §M2). Opt-in per tag via tags.auto_hi/auto_lo
(both NULL, the default, means this tag is never touched here).

Precision-first, the opposite of search's recall-first stance (§0): only
high-confidence hits get auto-labeled, and even then only into the gaps —
an existing label of ANY source (hand, exclusive, a prior auto pass) is
never overwritten. Mid-confidence hits go to review_queue for a one-click
human decision instead of being silently applied.
"""
from . import classifiers, db, jobs, labels, util

AUTO_SOURCE = "auto"
REVIEW_SOURCE = "review"


def scan_tag(tag_id: int) -> dict:
    """Score every already-scored, unlabeled image against one tag's
    auto_hi/auto_lo bounds. Idempotent: safe to rerun any time (e.g. after
    retraining) — it only ever fills gaps, and prunes review_queue rows
    that a later label (from any source, including this same scan) has
    since made moot."""
    rows = db.query("SELECT * FROM tags WHERE id=?", (tag_id,))
    if not rows:
        return {"auto": 0, "queued": 0}
    tag = rows[0]
    if tag["auto_hi"] is None or tag["auto_lo"] is None:
        return {"auto": 0, "queued": 0}   # opt-out
    auto_hi, auto_lo = float(tag["auto_hi"]), float(tag["auto_lo"])

    # Semantic auto-write is now gated by the per-tag calibration result.  A
    # gate that is absent, stale, or review-only may still feed the human
    # review queue, but it can never create a positive label by itself.
    gate = classifiers.gate_info(tag_id)
    gate_ready = (tag["feature_space"] != "semantic"
                  or (gate["gate_status"] == "ready"
                      and gate["auto_label_allowed"]
                      and gate["gate_threshold"] is not None))
    if (gate_ready and tag["feature_space"] == "semantic"
            and gate["gate_threshold"] is not None):
        auto_hi = max(auto_hi, float(gate["gate_threshold"]))
    elif tag["feature_space"] == "semantic" and not gate_ready:
        auto_hi = 1.1  # impossible score: all candidates remain review-only

    labeled = {r["image_id"] for r in db.query(
        "SELECT image_id FROM labels WHERE tag_id=?", (tag_id,))}
    score_rows = db.query(
        """SELECT s.image_id, s.score FROM scores s
           JOIN images i ON i.id = s.image_id
           WHERE s.tag_id=? AND i.missing=0""", (tag_id,))

    created = db.now()
    auto_ids = [r["image_id"] for r in score_rows
                if gate_ready and r["image_id"] not in labeled and r["score"] >= auto_hi]
    queue_rows = [(r["image_id"], tag_id, r["score"], created) for r in score_rows
                  if r["image_id"] not in labeled and auto_lo <= r["score"] < auto_hi]

    if auto_ids:
        with db.transaction():
            db.executemany(
                "INSERT INTO label_events(image_id, tag_id, value, action, source, created_at) "
                "VALUES (?,?,1,'set',?,?)",
                [(img_id, tag_id, AUTO_SOURCE, created) for img_id in auto_ids])
            db.executemany(
                "INSERT OR REPLACE INTO labels(image_id, tag_id, value, labeled_at) "
                "VALUES (?,?,1,?)",
                [(img_id, tag_id, created) for img_id in auto_ids])
    if queue_rows:
        db.executemany(
            "INSERT OR REPLACE INTO review_queue(image_id, tag_id, score, created_at) "
            "VALUES (?,?,?,?)", queue_rows)
    # Prune queue entries that got labeled (by this scan's own auto pass,
    # or by anything else since the last scan) or whose score drifted
    # outside the queue band after a retrain.
    still_queued = {row[0] for row in queue_rows}   # queue_rows are (image_id, tag_id, score, created) tuples
    db.execute(
        "DELETE FROM review_queue WHERE tag_id=? AND image_id NOT IN "
        f"({','.join('?' * len(still_queued)) if still_queued else 'SELECT -1'})",
        (tag_id, *still_queued))

    if auto_ids:
        classifiers.maybe_auto_retrain(tag_id)
    return {"auto": len(auto_ids), "queued": len(queue_rows)}


def scan_all(context: jobs.JobContext | None = None) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for row in db.query(
            "SELECT id FROM tags WHERE auto_hi IS NOT NULL AND auto_lo IS NOT NULL"):
        if context is not None:
            context.checkpoint()
        result[row["id"]] = scan_tag(row["id"])
    return result


def run_auto_organize_scan_job(context: jobs.JobContext) -> None:
    context.checkpoint()
    result = scan_all(context=context)
    context.report_progress({"done": True, "result": result})


def review_queue_items(tag_id: int | None = None, limit: int = 60) -> list[dict]:
    sql = ("SELECT rq.image_id, rq.tag_id, rq.score, rq.created_at, i.path "
           "FROM review_queue rq JOIN images i ON i.id = rq.image_id WHERE i.missing=0")
    args: list = []
    if tag_id is not None:
        sql += " AND rq.tag_id=?"
        args.append(tag_id)
    sql += " ORDER BY rq.created_at DESC, rq.score DESC LIMIT ?"
    args.append(limit)
    return [{"image_id": r["image_id"], "tag_id": r["tag_id"], "score": round(r["score"], 4),
             "name": util.basename(r["path"])}
            for r in db.query(sql, tuple(args))]


def decide(image_id: int, tag_id: int, approve: bool) -> None:
    """Approve -> hand positive; reject -> hand negative (doubling as a
    hard negative for the next retrain). source='review' is the
    ground-truth signal §M3's rolling precision estimate will read."""
    decide_many([(image_id, tag_id)], approve)


def decide_many(items: list[tuple[int, int]], approve: bool) -> int:
    """Atomic fast-review write for grid selection. Different tags may be
    mixed in one request; each affected classifier is considered once."""
    unique = list(dict.fromkeys((int(image_id), int(tag_id))
                                for image_id, tag_id in items))
    affected: set[int] = set()
    with db.transaction():
        for image_id, tag_id in unique:
            labels.record(image_id, tag_id, 1 if approve else -1,
                          source=REVIEW_SOURCE)
            db.execute("DELETE FROM review_queue WHERE image_id=? AND tag_id=?",
                       (image_id, tag_id))
            affected.add(tag_id)
    for tag_id in affected:
        classifiers.maybe_auto_retrain(tag_id)
    return len(unique)


def skip(image_id: int, tag_id: int) -> None:
    skip_many([(image_id, tag_id)])


def skip_many(items: list[tuple[int, int]]) -> int:
    unique = list(dict.fromkeys((int(image_id), int(tag_id))
                                for image_id, tag_id in items))
    with db.transaction():
        for image_id, tag_id in unique:
            db.execute("DELETE FROM review_queue WHERE image_id=? AND tag_id=?",
                       (image_id, tag_id))
    return len(unique)


def clear_auto(tag_id: int) -> int:
    """Bulk-revert every still-current source='auto' label for one tag (the
    undo path) — same 'only if the LATEST event is still that source'
    discipline as labels.clear_exclusive, so a hand label that has since
    overridden an auto one is never touched. Events are never deleted."""
    n = 0
    for r in db.query(
            "SELECT DISTINCT image_id FROM label_events WHERE tag_id=? AND source=?",
            (tag_id, AUTO_SOURCE)):
        latest = db.query(
            "SELECT source, action FROM label_events WHERE image_id=? AND tag_id=? "
            "ORDER BY id DESC LIMIT 1", (r["image_id"], tag_id))
        if (latest and latest[0]["source"] == AUTO_SOURCE
                and latest[0]["action"] == "set"):
            labels.clear(r["image_id"], tag_id, source="auto_clear")
            n += 1
    return n


# ---------- New-image suggestions ----------
#
# Images added to the library after a tag was created (images.id greater than
# the tag's watermark) are placed in tag_suggestions for user review when the
# calibrated gate (prompt similarity + retrained classifier) flags them as high
# confidence. Unlike auto_hi/auto_lo above, this never auto-writes labels and
# does not require the user to enable auto-organize first.
#
# "High confidence" only trusts the gate's calibrated threshold (calibration
# precision >= TARGET_PRECISION). Zero-shot scores are percentile ranks, not
# confidence — even if the library has zero qipao photos, the top 2% is still
# the top 2% — so no suggestions are emitted and the watermark does not advance
# while no gate is ready: once trained, images added in the meantime are all
# evaluated together without being skipped.

SUGGEST_SOURCE = "suggestion"


def start_watching_new_images(tag_id: int) -> None:
    """From now on, only images with id greater than the current max image id
    count as "new" for this tag. Idempotent: already-watched tags are left alone."""
    db.execute(
        "INSERT OR IGNORE INTO tag_suggestion_state(tag_id, after_image_id) "
        "VALUES (?, (SELECT COALESCE(MAX(id), 0) FROM images))", (tag_id,))


def _suggestion_threshold(tag_id: int) -> float | None:
    gate = classifiers.gate_info(tag_id)
    if gate["gate_status"] not in ("ready", "review_only"):
        return None
    threshold = gate["gate_threshold"]
    return float(threshold) if threshold is not None else None


def suggest_new_images(tag_id: int) -> dict:
    """Evaluate this tag's not-yet-evaluated new images against the stored
    gate scores (the caller has just rescored). Idempotent; also prunes
    pending suggestions that were labeled meanwhile or fell below the
    threshold after a retrain.

    Must not run while an index job is still embedding: an image row that
    exists but has no embedding yet would be stepped over by the watermark.
    The index job itself calls this after its final rescore."""
    rows = db.query("SELECT feature_space, kind FROM tags WHERE id=?", (tag_id,))
    if not rows or rows[0]["feature_space"] != "semantic" or rows[0]["kind"] != "binary":
        return {"suggested": 0, "status": "unsupported"}
    state = db.query("SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?",
                     (tag_id,))
    if not state:
        # Pre-upgrade tags: start watching from now instead of treating the entire library as new.
        start_watching_new_images(tag_id)
        return {"suggested": 0, "status": "started"}
    after = int(state[0]["after_image_id"])
    threshold = _suggestion_threshold(tag_id)
    if threshold is None:
        return {"suggested": 0, "status": "waiting_for_gate"}

    fresh = db.query(
        """SELECT i.id, s.score FROM images i
           LEFT JOIN scores s ON s.image_id = i.id AND s.tag_id = ?
           WHERE i.id > ? AND i.missing = 0 AND i.indexed_at IS NOT NULL""",
        (tag_id, after))
    labeled = {r["image_id"] for r in db.query(
        "SELECT image_id FROM labels WHERE tag_id=?", (tag_id,))}
    created = db.now()
    new_rows = [(r["id"], tag_id, float(r["score"]), created) for r in fresh
                if r["score"] is not None and r["id"] not in labeled
                and r["score"] >= threshold]
    with db.transaction():
        if new_rows:
            db.executemany(
                "INSERT OR IGNORE INTO tag_suggestions(image_id, tag_id, score, created_at) "
                "VALUES (?,?,?,?)", new_rows)
        if fresh:
            db.execute("UPDATE tag_suggestion_state SET after_image_id=? WHERE tag_id=?",
                       (max(r["id"] for r in fresh), tag_id))
        # Existing pending suggestions: refresh scores, and drop any already labeled or below threshold.
        db.execute(
            """UPDATE tag_suggestions SET score = (
                   SELECT s.score FROM scores s
                   WHERE s.image_id = tag_suggestions.image_id AND s.tag_id = tag_suggestions.tag_id)
               WHERE tag_id=? AND EXISTS (
                   SELECT 1 FROM scores s
                   WHERE s.image_id = tag_suggestions.image_id AND s.tag_id = tag_suggestions.tag_id)""",
            (tag_id,))
        db.execute(
            "DELETE FROM tag_suggestions WHERE tag_id=? AND (score < ? OR image_id IN "
            "(SELECT image_id FROM labels WHERE tag_id=?))", (tag_id, threshold, tag_id))
    return {"suggested": len(new_rows), "status": "evaluated", "evaluated": len(fresh)}


def suggest_all_new_images(context: "jobs.JobContext | None" = None) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for row in db.query(
            "SELECT id FROM tags WHERE feature_space='semantic' AND kind='binary'"):
        if context is not None:
            context.checkpoint()
        result[row["id"]] = suggest_new_images(row["id"])
    return result


def pending_new_image_count(tag_id: int) -> int:
    """Number of new images added to the library not yet evaluated for this tag (accumulates until a gate is ready)."""
    state = db.query("SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?",
                     (tag_id,))
    if not state:
        return 0
    return db.query(
        "SELECT COUNT(*) c FROM images WHERE id > ? AND missing=0 AND indexed_at IS NOT NULL",
        (state[0]["after_image_id"],))[0]["c"]


def suggestion_items(tag_id: int | None = None, limit: int = 60) -> list[dict]:
    # Filter out already-labeled images again on read: other paths (labeling/detail pages) do not prune this table.
    sql = ("SELECT ts.image_id, ts.tag_id, ts.score, ts.created_at, i.path, t.name tag_name "
           "FROM tag_suggestions ts JOIN images i ON i.id = ts.image_id "
           "JOIN tags t ON t.id = ts.tag_id "
           "WHERE i.missing=0 AND NOT EXISTS (SELECT 1 FROM labels l "
           "WHERE l.image_id = ts.image_id AND l.tag_id = ts.tag_id)")
    args: list = []
    if tag_id is not None:
        sql += " AND ts.tag_id=?"
        args.append(tag_id)
    sql += " ORDER BY ts.created_at DESC, ts.score DESC LIMIT ?"
    args.append(limit)
    return [{"image_id": r["image_id"], "tag_id": r["tag_id"], "tag_name": r["tag_name"],
             "score": round(r["score"], 4), "created_at": r["created_at"],
             "name": util.basename(r["path"])}
            for r in db.query(sql, tuple(args))]


def suggestion_count(tag_id: int) -> int:
    return db.query(
        "SELECT COUNT(*) c FROM tag_suggestions ts JOIN images i ON i.id = ts.image_id "
        "WHERE ts.tag_id=? AND i.missing=0 AND NOT EXISTS (SELECT 1 FROM labels l "
        "WHERE l.image_id = ts.image_id AND l.tag_id = ts.tag_id)", (tag_id,))[0]["c"]


def decide_suggestions(items: list[tuple[int, int]], approve: bool) -> int:
    """Approve -> manual positive; reject -> manual negative (hard negative for the next retrain)."""
    unique = list(dict.fromkeys((int(image_id), int(tag_id))
                                for image_id, tag_id in items))
    affected: set[int] = set()
    with db.transaction():
        for image_id, tag_id in unique:
            labels.record(image_id, tag_id, 1 if approve else -1, source=SUGGEST_SOURCE)
            db.execute("DELETE FROM tag_suggestions WHERE image_id=? AND tag_id=?",
                       (image_id, tag_id))
            db.execute("DELETE FROM review_queue WHERE image_id=? AND tag_id=?",
                       (image_id, tag_id))
            affected.add(tag_id)
    for tag_id in affected:
        classifiers.maybe_auto_retrain(tag_id)
    return len(unique)


def skip_suggestions(items: list[tuple[int, int]]) -> int:
    """Skip = leave unlabeled and do not suggest again (the watermark has already passed this image)."""
    unique = list(dict.fromkeys((int(image_id), int(tag_id))
                                for image_id, tag_id in items))
    with db.transaction():
        for image_id, tag_id in unique:
            db.execute("DELETE FROM tag_suggestions WHERE image_id=? AND tag_id=?",
                       (image_id, tag_id))
    return len(unique)
