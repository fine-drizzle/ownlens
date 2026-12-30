"""Append-only label history. `labels` is a materialized "latest value per
(image, tag)" cache kept in lockstep with `label_events` on every write, so
the two can never drift — and the full history survives to be replayed if
a future model/algorithm upgrade needs to rebuild everything from scratch.
"""
import json

from . import db


def _validate_image_target(image_id: int, tag_id: int) -> None:
    if not db.query("SELECT 1 FROM images WHERE id=?", (image_id,)):
        raise ValueError("image not found")
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise ValueError("tag not found")


def _validate_frame_target(video_id: int, tag_id: int) -> None:
    if not db.query("SELECT 1 FROM videos WHERE id=?", (video_id,)):
        raise ValueError("video not found")
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise ValueError("tag not found")


def record(image_id: int, tag_id: int, value: int, source: str = "manual") -> None:
    _validate_image_target(image_id, tag_id)
    ts = db.now()
    with db.transaction():
        db.execute(
            "INSERT INTO label_events(image_id, tag_id, value, action, source, created_at) "
            "VALUES (?,?,?,'set',?,?)", (image_id, tag_id, value, source, ts))
        db.execute(
            "INSERT OR REPLACE INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
            (image_id, tag_id, value, ts))


def clear(image_id: int, tag_id: int, source: str = "clear") -> None:
    _validate_image_target(image_id, tag_id)
    ts = db.now()
    with db.transaction():
        db.execute(
            "INSERT INTO label_events(image_id, tag_id, value, action, source, created_at) "
            "VALUES (?,?,0,'clear',?,?)", (image_id, tag_id, source, ts))
        db.execute("DELETE FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id))


def batch_record(image_ids: list[int], tag_id: int, value: int, source: str = "batch") -> int:
    for image_id in image_ids:
        _validate_image_target(image_id, tag_id)
    created = db.now()
    events = [(image_id, tag_id, value, source, created) for image_id in image_ids]
    current = [(image_id, tag_id, value, created) for image_id in image_ids]
    with db.transaction():
        db.executemany(
            "INSERT INTO label_events(image_id, tag_id, value, action, source, created_at) "
            "VALUES (?,?,?,'set',?,?)", events)
        db.executemany(
            "INSERT OR REPLACE INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
            current)
    return len(image_ids)


# ---------- video frame labels (legacy/docs/PLAN-FRAME-LABELS.md) ----------
#
# Mirrors record/clear/batch_record above, keyed by (video_id, ts, tag_id)
# instead of (image_id, tag_id). See PLAN §2.1 for why the key is
# (video_id, ts) rather than a video_frames row id.

def frame_record(video_id: int, ts: float, tag_id: int, value: int, source: str) -> None:
    _validate_frame_target(video_id, tag_id)
    created = db.now()
    with db.transaction():
        db.execute(
            "INSERT INTO frame_label_events(video_id, ts, tag_id, value, action, source, created_at) "
            "VALUES (?,?,?,?, 'set', ?,?)",
            (video_id, ts, tag_id, value, source, created))
        db.execute(
            "INSERT OR REPLACE INTO frame_labels(video_id, ts, tag_id, value, source, labeled_at) "
            "VALUES (?,?,?,?,?,?)",
            (video_id, ts, tag_id, value, source, created))


def frame_clear(video_id: int, ts: float, tag_id: int, source: str = "clear") -> None:
    _validate_frame_target(video_id, tag_id)
    created = db.now()
    with db.transaction():
        db.execute(
            "INSERT INTO frame_label_events(video_id, ts, tag_id, value, action, source, created_at) "
            "VALUES (?,?,?,0,'clear',?,?)", (video_id, ts, tag_id, source, created))
        db.execute(
            "DELETE FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
            (video_id, ts, tag_id))


def frame_batch_record(items: list[tuple[int, float]], tag_id: int, value: int, source: str) -> int:
    # One executemany per table (2 commits total) instead of 2 commits per
    # frame — a 200-frame video_all pass must not leave a half-written batch.
    created = db.now()
    for vid, _ in items:
        _validate_frame_target(vid, tag_id)
    rows = [(vid, ts, tag_id, value, source, created) for vid, ts in items]
    with db.transaction():
        db.executemany(
            "INSERT INTO frame_label_events(video_id, ts, tag_id, value, action, source, created_at) "
            "VALUES (?,?,?,?,'set',?,?)", rows)
        db.executemany(
            "INSERT OR REPLACE INTO frame_labels(video_id, ts, tag_id, value, source, labeled_at) "
            "VALUES (?,?,?,?,?,?)", rows)
    return len(items)


# ---------- exclusive groups (legacy/docs/PLAN-LABELING-V3.md §V3-3) ----------
#
# A group flagged "exclusive" (settings key "exclusive_groups", JSON list of
# group_name strings) means: a positive label on any tag in that group
# implies every sibling tag in the group is negative for the same
# image/frame. The write-through policy lives at the call site (main.py, one
# call per label-writing endpoint) — these two functions only decide WHICH
# siblings to touch and never overwrite a hand-made label.
EXCLUSIVE_SOURCE = "exclusive"


def _exclusive_siblings(tag_id: int) -> list[int]:
    tag = db.query("SELECT group_name FROM tags WHERE id=?", (tag_id,))
    if not tag or not tag[0]["group_name"]:
        return []
    group = tag[0]["group_name"]
    groups = json.loads(db.get_setting("exclusive_groups", "[]"))
    if group not in groups:
        return []
    # kind='binary' only: ordinal tags don't use the 1/-1 value convention,
    # so an auto-negative wouldn't mean anything for them.
    return [r["id"] for r in db.query(
        "SELECT id FROM tags WHERE group_name=? AND id!=? AND kind='binary'",
        (group, tag_id))]


def apply_exclusive(image_id: int, tag_id: int) -> list[int]:
    """Positive label on tag_id -> auto-negative on every sibling in its
    exclusive group, for this image. Skips any sibling that already has a
    label whose current source is anything other than 'exclusive' (a hand
    label always wins, even one that predates the group being flagged
    exclusive). Returns the sibling tag_ids actually written, so the caller
    can trigger their retrain check."""
    touched = []
    for sib_id in _exclusive_siblings(tag_id):
        existing = db.query(
            "SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (image_id, sib_id))
        if existing:
            latest = db.query(
                "SELECT source FROM label_events WHERE image_id=? AND tag_id=? "
                "ORDER BY id DESC LIMIT 1", (image_id, sib_id))
            if not latest or latest[0]["source"] != EXCLUSIVE_SOURCE:
                continue
        record(image_id, sib_id, -1, source=EXCLUSIVE_SOURCE)
        touched.append(sib_id)
    return touched


def apply_exclusive_frame(video_id: int, ts: float, tag_id: int) -> list[int]:
    """Frame-label counterpart of apply_exclusive (same rules, keyed by
    (video_id, ts) instead of image_id)."""
    touched = []
    for sib_id in _exclusive_siblings(tag_id):
        existing = db.query(
            "SELECT 1 FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
            (video_id, ts, sib_id))
        if existing:
            latest = db.query(
                "SELECT source FROM frame_label_events WHERE video_id=? AND ts=? AND tag_id=? "
                "ORDER BY id DESC LIMIT 1", (video_id, ts, sib_id))
            if not latest or latest[0]["source"] != EXCLUSIVE_SOURCE:
                continue
        frame_record(video_id, ts, sib_id, -1, source=EXCLUSIVE_SOURCE)
        touched.append(sib_id)
    return touched


def clear_exclusive(group: str) -> int:
    """Bulk-revert every still-current auto-negative from an exclusive group
    (the undo path): only rows whose LATEST event source is still
    'exclusive' are removed — if a hand label already replaced one, it is
    left untouched. Events are never deleted; full history stays intact."""
    tag_ids = [r["id"] for r in db.query("SELECT id FROM tags WHERE group_name=?", (group,))]
    n = 0
    for tid in tag_ids:
        for r in db.query(
                "SELECT DISTINCT image_id FROM label_events WHERE tag_id=? AND source=?",
                (tid, EXCLUSIVE_SOURCE)):
            latest = db.query(
                "SELECT source, action FROM label_events WHERE image_id=? AND tag_id=? "
                "ORDER BY id DESC LIMIT 1", (r["image_id"], tid))
            if latest and latest[0]["source"] == EXCLUSIVE_SOURCE and latest[0]["action"] == "set":
                clear(r["image_id"], tid, source="exclusive_clear")
                n += 1
        for r in db.query(
                "SELECT DISTINCT video_id, ts FROM frame_label_events WHERE tag_id=? AND source=?",
                (tid, EXCLUSIVE_SOURCE)):
            latest = db.query(
                "SELECT source, action FROM frame_label_events WHERE video_id=? AND ts=? AND tag_id=? "
                "ORDER BY id DESC LIMIT 1", (r["video_id"], r["ts"], tid))
            if latest and latest[0]["source"] == EXCLUSIVE_SOURCE and latest[0]["action"] == "set":
                frame_clear(r["video_id"], r["ts"], tid, source="exclusive_clear")
                n += 1
    return n


def list_tags_summary() -> list[dict]:
    import json
    from . import auto_organize, classifiers, search

    out = []
    # Tags without a calibrated threshold fall back to the user's general threshold, sharing the same default as /api/search.
    default_threshold = float(
        db.get_setting("match_threshold", str(search.DEFAULT_THRESHOLD)))
    for t in db.query("SELECT * FROM tags ORDER BY name"):
        clf = db.query("SELECT * FROM classifiers WHERE tag_id=?", (t["id"],))
        counts = {r["value"]: r["n"] for r in db.query(
            "SELECT value, COUNT(*) n FROM labels WHERE tag_id=? GROUP BY value",
            (t["id"],))}
        # Report frame labels separately instead of folding them into n_pos/n_neg,
        # which mean "photo label counts" elsewhere. classifiers._maybe_retrain
        # counts labels + frame_labels, so returning only photo counts would leave
        # the progress bar stuck for users labeling video frames even when training
        # is already eligible.
        frame_counts = {r["value"]: r["n"] for r in db.query(
            "SELECT value, COUNT(*) n FROM frame_labels WHERE tag_id=? GROUP BY value",
            (t["id"],))}
        c = clf[0] if clf else None
        try:
            prompts = json.loads(t["prompts"]) if t["prompts"] else []
        except Exception:
            prompts = []
        gate = classifiers.gate_info(t["id"])
        threshold = classifiers.gate_threshold(t["id"])
        if threshold is None:
            threshold = default_threshold
        score_stats = db.query(
            "SELECT COUNT(*) n_scored, "
            "       SUM(CASE WHEN score >= ? THEN 1 ELSE 0 END) n_match "
            "FROM scores WHERE tag_id=?", (threshold, t["id"]))[0]
        scored = bool(score_stats["n_scored"])
        out.append({
            "id": t["id"], "name": t["name"], "parent_id": t["parent_id"],
            "group_name": t["group_name"],
            "feature_space": t["feature_space"], "kind": t["kind"], "prompt": t["prompt"],
            "auto_hi": t["auto_hi"], "auto_lo": t["auto_lo"],
            "prompts": prompts,
            "n_pos": counts.get(1, 0), "n_neg": counts.get(-1, 0),
            "n_uncertain": counts.get(0, 0),
            "n_pos_frames": frame_counts.get(1, 0),
            "n_neg_frames": frame_counts.get(-1, 0),
            "n_uncertain_frames": frame_counts.get(0, 0),
            "n_matching": int(score_stats["n_match"] or 0) if scored else None,
            "n_matching_threshold": float(threshold) if scored else None,
            "prompt_warning": classifiers.prompt_language_warning(t),
            "suggestion_count": auto_organize.suggestion_count(t["id"]),
            "suggestion_pending_new_images": auto_organize.pending_new_image_count(t["id"]),
            "classifier": ({
                "trained_at": c["trained_at"], "n_pos": c["n_pos"], "n_neg": c["n_neg"],
                "cv_score": c["cv_score"],
                "reliable": bool(gate["auto_label_allowed"]),
                **{k: gate[k] for k in (
                    "gate_status", "feature_schema", "gate_threshold",
                    "feature_names",
                    "validation_precision", "validation_recall", "test_precision",
                    "test_recall", "n_train", "n_calibration", "n_test",
                    "dino_mode", "dino_available", "dino_coverage",
                    "auto_label_allowed", "feature_mode", "reason")},
            } if c else None),
            **{k: gate[k] for k in ("gate_status", "feature_schema", "feature_names", "gate_threshold",
                                    "validation_precision", "validation_recall",
                                    "test_precision", "test_recall", "n_train",
                                    "n_calibration", "n_test", "dino_mode",
                                    "dino_available", "dino_coverage",
                                    "auto_label_allowed")},
            "gate_reason": gate["reason"],
        })
    return out
