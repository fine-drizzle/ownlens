"""Scene-aware, review-only recommendation models for user collections.

Collection membership is positive evidence, not an automatic label. Photos
contribute one CLIP vector each. A video is a positive *bag*: at most three
representative sampled frames are selected and their weights sum to one, so a
long video never dominates merely because it contains more sampled frames.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import db, jobs, models, util


DEFAULT_MIN_ITEMS = 20
MIN_CONFIG_ITEMS = 2
MAX_CONFIG_ITEMS = 1000
MAX_VIDEO_POSITIVE_FRAMES = 3
VIDEO_NEIGHBOR_GAP_SEC = 30.0
VIDEO_NEIGHBOR_COS = 0.90
VIDEO_REP_DEDUP_COS = 0.995
MAX_STORED_RECOMMENDATIONS = 500
ALGORITHM_VERSION = "explicit-feedback-v2"
MIN_POSITIVE_COSINE = 0.50
MAX_POSITIVE_COSINE = 0.90
CANDIDATE_DEDUP_COSINE = 0.995
NOT_SKIPPED = """NOT EXISTS (SELECT 1 FROM collection_recommendation_skips sk
    WHERE sk.collection_id=collection_recommendations.collection_id
      AND sk.media_type=collection_recommendations.media_type
      AND sk.media_id=collection_recommendations.media_id)"""


def global_min_items() -> int:
    try:
        value = int(db.get_setting("collection_recommendation_min_items", str(DEFAULT_MIN_ITEMS)))
    except (TypeError, ValueError):
        value = DEFAULT_MIN_ITEMS
    return max(MIN_CONFIG_ITEMS, min(MAX_CONFIG_ITEMS, value))


def set_global_min_items(value: int) -> int:
    value = max(MIN_CONFIG_ITEMS, min(MAX_CONFIG_ITEMS, int(value)))
    db.set_setting("collection_recommendation_min_items", str(value))
    reconcile_all()
    return value


def _collection(collection_id: int):
    rows = db.query("SELECT * FROM collections WHERE id=?", (collection_id,))
    return rows[0] if rows else None


def min_items_for(row) -> int:
    raw = row["recommendation_min_items"] if row is not None else None
    if raw is None:
        return global_min_items()
    return max(MIN_CONFIG_ITEMS, min(MAX_CONFIG_ITEMS, int(raw)))


def _membership_rows(collection_id: int) -> tuple[list, list]:
    images = db.query(
        """SELECT ci.image_id AS id FROM collection_items ci
             JOIN images i ON i.id=ci.image_id AND i.missing=0
            WHERE ci.collection_id=? ORDER BY ci.image_id""", (collection_id,))
    videos = db.query(
        """SELECT cv.video_id AS id, cv.evidence_ts, cv.evidence_source
             FROM collection_video_items cv
             JOIN videos v ON v.id=cv.video_id AND v.missing=0
            WHERE cv.collection_id=? ORDER BY cv.video_id""", (collection_id,))
    return images, videos


def membership_count(collection_id: int) -> int:
    images, videos = _membership_rows(collection_id)
    return len(images) + len(videos)


def _feedback_rows(collection_id: int) -> list:
    return db.query(
        """SELECT media_type, media_id, rep_ts
             FROM collection_recommendation_feedback
            WHERE collection_id=? ORDER BY media_type, media_id""", (collection_id,))


def _skipped_keys(collection_id: int) -> set[tuple[str, int]]:
    return {(row["media_type"], int(row["media_id"])) for row in db.query(
        "SELECT media_type, media_id FROM collection_recommendation_skips WHERE collection_id=?",
        (collection_id,))}


def _restore_revision_key(collection_id: int) -> str:
    return f"collection_recommendation_restore_revision:{collection_id}"


def _bump_restore_revision(collection_id: int) -> None:
    key = _restore_revision_key(collection_id)
    db.set_setting(key, str(int(db.get_setting(key, "0")) + 1))


def source_signature(collection_id: int, model_key: str | None = None) -> str:
    model_key = model_key or models.primary_model()
    images, videos = _membership_rows(collection_id)
    collection = _collection(collection_id)
    image_corpus = db.query(
        """SELECT COUNT(*) AS n, COALESCE(MAX(e.image_id),0) AS max_id,
                  COALESCE(SUM(e.image_id),0) AS id_sum,
                  COALESCE(MAX(i.indexed_at),'') AS latest_index,
                  COALESCE(SUM(CAST(COALESCE(i.mtime,0)*1000 AS INTEGER)),0) AS mtime_sum
             FROM embeddings e JOIN images i ON i.id=e.image_id AND i.missing=0
            WHERE e.model=?""", (model_key,))[0]
    video_corpus = db.query(
        """SELECT COUNT(*) AS n, COUNT(DISTINCT vf.video_id) AS videos,
                  COALESCE(MAX(vf.video_id),0) AS max_id,
                  COALESCE(SUM(vf.video_id),0) AS id_sum,
                  COALESCE(SUM(CAST(vf.ts*1000 AS INTEGER)),0) AS ts_sum,
                  COALESCE(MAX(v.indexed_at),'') AS latest_index
             FROM video_frames vf JOIN videos v ON v.id=vf.video_id AND v.missing=0
            WHERE vf.model=?""", (model_key,))[0]
    payload = {
        "algorithm": ALGORITHM_VERSION,
        "model": model_key,
        "corpus": [list(image_corpus), list(video_corpus)],
        "settings": [bool(collection["recommendations_enabled"]), min_items_for(collection)]
                    if collection is not None else None,
        "images": [int(r["id"]) for r in images],
        "videos": [[int(r["id"]), r["evidence_ts"], r["evidence_source"]] for r in videos],
        "feedback": [[r["media_type"], int(r["media_id"]), r["rep_ts"]]
                     for r in _feedback_rows(collection_id)],
    }
    # A restore invalidates a fit that may have snapshotted the old skip set.
    # Ordinary skips do not change the signature: read-time filtering hides them.
    restore_revision = db.get_setting(_restore_revision_key(collection_id), "0")
    if restore_revision != "0":
        payload["restore_revision"] = restore_revision
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _unit(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def _sigmoid(values: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(values, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _positive_media(collection_id: int, model_key: str) -> tuple[list[dict], list[dict]]:
    image_rows = db.query(
        """SELECT ci.image_id, e.vector FROM collection_items ci
             JOIN images i ON i.id=ci.image_id AND i.missing=0
             JOIN embeddings e ON e.image_id=ci.image_id AND e.model=?
            WHERE ci.collection_id=? ORDER BY ci.image_id""", (model_key, collection_id))
    images = [{"id": int(r["image_id"]),
               "vec": _unit(np.frombuffer(r["vector"], dtype=np.float32))}
              for r in image_rows]

    membership = db.query(
        """SELECT cv.video_id, cv.evidence_ts, cv.evidence_source
             FROM collection_video_items cv
             JOIN videos v ON v.id=cv.video_id AND v.missing=0
            WHERE cv.collection_id=? ORDER BY cv.video_id""", (collection_id,))
    videos = []
    for row in membership:
        frames = db.query(
            "SELECT ts, vector FROM video_frames WHERE video_id=? AND model=? ORDER BY ts",
            (row["video_id"], model_key))
        if not frames:
            continue
        videos.append({
            "id": int(row["video_id"]),
            "evidence_ts": None if row["evidence_ts"] is None else float(row["evidence_ts"]),
            "evidence_source": row["evidence_source"],
            "ts": np.asarray([float(f["ts"]) for f in frames], dtype=np.float64),
            "matrix": np.vstack([_unit(np.frombuffer(f["vector"], dtype=np.float32))
                                  for f in frames]),
        })
    return images, videos


def usable_media_count(collection_id: int, model_key: str | None = None) -> int:
    images, videos = _positive_media(collection_id, model_key or models.primary_model())
    return len(images) + len(videos)


def _representative_indices(bag: dict, coef: np.ndarray | None = None,
                            intercept: float = 0.0) -> list[int]:
    ts = bag["ts"]
    matrix = bag["matrix"]
    evidence = bag.get("evidence_ts")
    if evidence is not None:
        anchor = int(np.argmin(np.abs(ts - evidence)))
        rank_scores = matrix @ matrix[anchor]
    elif coef is not None:
        rank_scores = _sigmoid(matrix @ coef + intercept)
        anchor = int(np.argmax(rank_scores))
    else:
        centroid = _unit(matrix.mean(axis=0))
        rank_scores = matrix @ centroid
        anchor = int(np.argmax(rank_scores))

    compatible = []
    for i in range(len(ts)):
        if abs(float(ts[i] - ts[anchor])) > VIDEO_NEIGHBOR_GAP_SEC:
            continue
        if float(matrix[i] @ matrix[anchor]) < VIDEO_NEIGHBOR_COS and i != anchor:
            continue
        compatible.append(i)
    compatible.sort(key=lambda i: (-float(rank_scores[i]), abs(float(ts[i] - ts[anchor]))))
    picked = [anchor]
    for index in compatible:
        if index in picked:
            continue
        # Adjacent sampled frames can be effectively identical. Keep only
        # distinct evidence so a video bag remains compact and informative.
        if any(float(matrix[index] @ matrix[prior]) >= VIDEO_REP_DEDUP_COS
               for prior in picked):
            continue
        picked.append(index)
        if len(picked) >= MAX_VIDEO_POSITIVE_FRAMES:
            break
    return picked


def _explicit_negatives(collection_id: int, model_key: str) -> list[np.ndarray]:
    out = []
    for row in _feedback_rows(collection_id):
        if row["media_type"] == "image":
            found = db.query(
                """SELECT e.vector FROM embeddings e JOIN images i ON i.id=e.image_id
                    WHERE e.image_id=? AND e.model=? AND i.missing=0""",
                (row["media_id"], model_key))
            if found:
                out.append(_unit(np.frombuffer(found[0]["vector"], dtype=np.float32)))
        elif row["media_type"] == "video":
            frames = db.query(
                """SELECT vf.ts, vf.vector FROM video_frames vf
                     JOIN videos v ON v.id=vf.video_id AND v.missing=0
                    WHERE vf.video_id=? AND vf.model=? ORDER BY vf.ts""",
                (row["media_id"], model_key))
            if frames:
                target = float(row["rep_ts"] or frames[0]["ts"])
                chosen = min(frames, key=lambda f: abs(float(f["ts"]) - target))
                out.append(_unit(np.frombuffer(chosen["vector"], dtype=np.float32)))
    return out


def _fit(images: list[dict], videos: list[dict], explicit_neg: list[np.ndarray]) -> tuple[np.ndarray, float, dict]:
    # Recompressed copies must not multiply a theme's training influence.
    unique_images = []
    for row in images:
        if not any(float(row["vec"] @ prior["vec"]) >= CANDIDATE_DEDUP_COSINE
                   for prior in unique_images):
            unique_images.append(row)
    images = unique_images
    coef = None
    intercept = 0.0
    selected: dict[int, list[int]] = {}
    clf = None
    for _ in range(3):
        positive_vectors = [row["vec"] for row in images]
        positive_weights = [1.0] * len(images)
        next_selected = {}
        for bag in videos:
            anchor_bag = bag
            if not explicit_neg and bag.get("evidence_ts") is None and images:
                image_vectors = np.vstack([row["vec"] for row in images])
                anchor = int(np.argmax(np.max(bag["matrix"] @ image_vectors.T, axis=1)))
                anchor_bag = dict(bag, evidence_ts=float(bag["ts"][anchor]))
            indices = _representative_indices(anchor_bag, coef, intercept)
            next_selected[bag["id"]] = indices
            weight = 1.0 / len(indices)
            positive_vectors.extend(bag["matrix"][i] for i in indices)
            positive_weights.extend([weight] * len(indices))

        if not explicit_neg:
            # No negative judgement exists yet. Keep positive exemplars;
            # uncollected library items must not train a dislike classifier.
            selected = next_selected
            coef = np.zeros_like(positive_vectors[0], dtype=np.float32)
            break
        negative_vectors = explicit_neg
        X = np.vstack([*positive_vectors, *negative_vectors])
        y = np.asarray([1] * len(positive_vectors) + [0] * len(negative_vectors))
        weights = np.asarray([*positive_weights, *([1.0] * len(explicit_neg))], dtype=np.float64)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        clf.fit(X, y, sample_weight=weights)
        coef = np.asarray(clf.coef_[0], dtype=np.float32)
        intercept = float(clf.intercept_[0])
        if next_selected == selected:
            selected = next_selected
            break
        selected = next_selected
    if coef is None:
        raise RuntimeError("classifier fit produced no model")
    detail = {
        "video_frames": {str(bag["id"]): [float(bag["ts"][i]) for i in selected[bag["id"]]]
                         for bag in videos},
        "video_total_weights": {str(bag["id"]): 1.0 for bag in videos},
        "background_negatives": 0,
        "ranking_mode": "explicit_feedback" if explicit_neg else "positive_neighbors",
        "positive_image_ids": [row["id"] for row in images],
    }
    return coef, intercept, detail


def _positive_evidence(images: list[dict], videos: list[dict], detail: dict) -> tuple[np.ndarray, float]:
    """Derive a conservative similarity floor from leave-one-media-out matches.

    This is an explainable ranking heuristic, not a measured precision claim.
    Multiple exemplars preserve albums with more than one visual theme.
    """
    image_ids = set(detail["positive_image_ids"])
    vectors = [row["vec"] for row in images if row["id"] in image_ids]
    groups = [("image", row["id"]) for row in images if row["id"] in image_ids]
    for bag in videos:
        for ts in detail["video_frames"][str(bag["id"])]:
            vectors.append(bag["matrix"][int(np.argmin(np.abs(bag["ts"] - ts)))])
            groups.append(("video", bag["id"]))
    matrix = np.vstack(vectors)
    similarities = []
    for i, group in enumerate(groups):
        others = [j for j, other in enumerate(groups) if other != group]
        if others:
            similarities.append(float(np.max(matrix[others] @ matrix[i])))
    floor = float(np.quantile(similarities, 0.10)) - 0.05 if similarities else MIN_POSITIVE_COSINE
    return matrix, float(np.clip(floor, MIN_POSITIVE_COSINE, MAX_POSITIVE_COSINE))


def _candidate_scores(matrix, prototypes, min_similarity, coef, intercept, use_classifier):
    # Bound the temporary matrix on large libraries.
    similarities = np.concatenate([
        np.max(matrix[start:start + 512] @ prototypes.T, axis=1)
        for start in range(0, len(matrix), 512)
    ])
    eligible = similarities >= min_similarity
    scores = np.clip(similarities, 0.0, 1.0)
    if use_classifier:
        feedback_scores = _sigmoid(matrix @ coef + intercept)
        eligible &= feedback_scores >= 0.5
        scores = (scores + feedback_scores) / 2.0
    return scores, eligible


def _segments_for_video(video_id: int, ts: np.ndarray,
                        scores: np.ndarray) -> list[dict]:
    """Use the same temporal hit merger and configured gap as video search."""
    from . import search, video

    best = float(np.max(scores))
    config = video.config()
    merged = search._merge_hits(
        np.full(len(ts), int(video_id), dtype=np.int64), ts, scores,
        gap=float(config["merge_gap_sec"]),
        top_k=int(config["hit_top_k"]),
        min_score=max(0.0, best - 0.08),
    )
    return merged.get(int(video_id), {}).get("segments", [])[:3]


def _candidate_rows(collection_id: int, model_key: str, coef: np.ndarray,
                    intercept: float, signature: str, prototypes: np.ndarray,
                    min_similarity: float, use_classifier: bool) -> list[tuple]:
    member_images = {int(r["image_id"]) for r in db.query(
        "SELECT image_id FROM collection_items WHERE collection_id=?", (collection_id,))}
    member_videos = {int(r["video_id"]) for r in db.query(
        "SELECT video_id FROM collection_video_items WHERE collection_id=?", (collection_id,))}
    dismissed = {(r["media_type"], int(r["media_id"])) for r in _feedback_rows(collection_id)}
    dismissed.update(_skipped_keys(collection_id))
    candidates = []
    candidate_vectors = {}
    image_rows = db.query(
        """SELECT e.image_id, e.vector FROM embeddings e
             JOIN images i ON i.id=e.image_id AND i.missing=0
            WHERE e.model=? ORDER BY e.image_id""", (model_key,))
    if image_rows:
        matrix = np.vstack([_unit(np.frombuffer(r["vector"], dtype=np.float32))
                            for r in image_rows])
        scores, eligible = _candidate_scores(matrix, prototypes, min_similarity, coef, intercept, use_classifier)
        for index, (row, score) in enumerate(zip(image_rows, scores)):
            image_id = int(row["image_id"])
            if eligible[index] and image_id not in member_images and ("image", image_id) not in dismissed:
                candidates.append(("image", image_id, float(score), None, None))
                candidate_vectors[("image", image_id)] = matrix[index]

    frame_rows = db.query(
        # Reference-only frames (reference_frames) are not candidates and cannot become representative frames.
        f"""SELECT vf.video_id, vf.ts, vf.vector FROM video_frames vf
             JOIN videos v ON v.id=vf.video_id AND v.missing=0
            WHERE vf.model=? AND {db.not_reference_frame("vf")}
            ORDER BY vf.video_id, vf.ts""", (model_key,))
    grouped: dict[int, list] = defaultdict(list)
    for row in frame_rows:
        video_id = int(row["video_id"])
        if video_id not in member_videos and ("video", video_id) not in dismissed:
            grouped[video_id].append(row)
    for video_id, rows in grouped.items():
        ts = np.asarray([float(r["ts"]) for r in rows], dtype=np.float64)
        matrix = np.vstack([_unit(np.frombuffer(r["vector"], dtype=np.float32)) for r in rows])
        scores, eligible = _candidate_scores(matrix, prototypes, min_similarity, coef, intercept, use_classifier)
        if not eligible.any():
            continue
        scores = np.where(eligible, scores, -1.0)
        best_index = int(np.argmax(scores))
        segments = _segments_for_video(video_id, ts, scores)
        candidates.append(("video", video_id, float(scores[best_index]),
                           float(ts[best_index]), json.dumps(segments, ensure_ascii=False)))
        candidate_vectors[("video", video_id)] = matrix[best_index]

    candidates.sort(key=lambda item: (-item[2], item[0], item[1]))
    diverse = []
    seen = defaultdict(list)
    for item in candidates:
        vector = candidate_vectors[item[:2]]
        # Keep photos and videos separately so a matching photo cannot hide
        # the only matching video scene. Repeated copies do not fill a page.
        if any(float(vector @ prior) >= CANDIDATE_DEDUP_COSINE for prior in seen[item[0]]):
            continue
        seen[item[0]].append(vector)
        diverse.append(item)
        if len(diverse) >= MAX_STORED_RECOMMENDATIONS:
            break
    created_at = db.now()
    return [(collection_id, media_type, media_id, score, rep_ts, segments,
             signature, created_at)
            for media_type, media_id, score, rep_ts, segments
            in diverse]


def train_collection(collection_id: int, progress_cb=None,
                     context: jobs.JobContext | None = None) -> dict:
    """Fit and publish one collection model.

    ``progress_cb`` remains the historical direct-helper seam.  A runner
    context is optional so callers that use this helper synchronously keep
    the old API while the job handler can cooperatively stop between the
    expensive phases and before the final database publication.
    """
    if context is not None:
        context.checkpoint()
    row = _collection(collection_id)
    if row is None:
        return {"ok": False, "error": "collection not found"}
    threshold = min_items_for(row)
    total = membership_count(collection_id)
    if not bool(row["recommendations_enabled"]) or total < threshold:
        if context is not None:
            context.checkpoint()
        with db.transaction():
            db.execute("DELETE FROM collection_models WHERE collection_id=?", (collection_id,))
            db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
        return {"ok": False, "state": "disabled" if not row["recommendations_enabled"] else "below_threshold"}

    model_key = models.primary_model()
    if context is not None:
        context.checkpoint()
    images, videos = _positive_media(collection_id, model_key)
    usable = len(images) + len(videos)
    if usable < threshold:
        if context is not None:
            context.checkpoint()
        db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
        return {"ok": False, "state": "waiting_for_index", "usable_count": usable,
                "min_items": threshold}
    if progress_cb:
        progress_cb({"phase": "collecting", "collection_id": collection_id,
                     "total": usable, "done": 0})

    signature = source_signature(collection_id, model_key)
    if context is not None:
        context.checkpoint()
    explicit = _explicit_negatives(collection_id, model_key)
    if progress_cb:
        progress_cb({"phase": "training", "collection_id": collection_id,
                     "total": usable, "done": usable})
    coef, intercept, detail = _fit(images, videos, explicit)
    prototypes, min_similarity = _positive_evidence(images, videos, detail)
    if context is not None:
        context.checkpoint()
    candidates = _candidate_rows(collection_id, model_key, coef, intercept, signature,
                                 prototypes, min_similarity, bool(explicit))
    detail.update({"threshold": threshold, "candidate_count": len(candidates),
                   "min_positive_similarity": min_similarity, "score_kind": "ranking",
                   "algorithm": ALGORITHM_VERSION})
    if context is not None:
        # The transaction below is the irreversible publication of this fit.
        # Once it commits, a late shutdown must leave the job completed.
        context.checkpoint()
    with db.transaction():
        db.execute(
            """INSERT OR REPLACE INTO collection_models
               (collection_id, model, coef, intercept, n_positive_media,
                n_positive_vectors, n_explicit_negatives, source_signature,
                trained_at, detail_json) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (collection_id, model_key, coef.tobytes(), intercept, usable,
             len(detail["positive_image_ids"]) + sum(len(v) for v in detail["video_frames"].values()),
             len(explicit), signature, db.now(), json.dumps(detail, ensure_ascii=False)))
        db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
        if candidates:
            db.executemany(
                """INSERT INTO collection_recommendations
                   (collection_id, media_type, media_id, score, rep_ts, segments_json,
                    source_signature, created_at) VALUES (?,?,?,?,?,?,?,?)""", candidates)
    return {"ok": True, "state": "ready", "model": model_key,
            "positive_media": usable, "explicit_negatives": len(explicit),
            "candidate_count": len(candidates), "source_signature": signature}


def _latest_job(collection_id: int):
    rows = db.query(
        """SELECT id FROM jobs WHERE kind='collection_retrain'
           AND json_extract(payload, '$.collection_id')=? ORDER BY id DESC LIMIT 1""",
        (collection_id,))
    return jobs.get(rows[0]["id"]) if rows else None


def status(collection_id: int) -> dict:
    row = _collection(collection_id)
    if row is None:
        raise ValueError("collection not found")
    threshold = min_items_for(row)
    count = membership_count(collection_id)
    model_key = models.primary_model()
    usable = usable_media_count(collection_id, model_key)
    signature = source_signature(collection_id, model_key)
    model_rows = db.query("SELECT * FROM collection_models WHERE collection_id=?", (collection_id,))
    model = model_rows[0] if model_rows else None
    job = _latest_job(collection_id)
    enabled = bool(row["recommendations_enabled"])
    if not enabled:
        state = "disabled"
    elif count < threshold:
        state = "below_threshold"
    elif usable < threshold:
        state = "waiting_for_index"
    elif job and job["state"] in ("queued", "running"):
        state = job["state"]
    elif model and model["model"] == model_key and model["source_signature"] == signature:
        state = "ready"
    else:
        result = (job or {}).get("progress", {}).get("result", {})
        if job and (job["state"] == "failed"
                    or (job["state"] == "done" and result.get("ok") is False)):
            state = "failed"
        else:
            state = "stale" if model else "untrained"
    candidate_count = 0
    if state == "ready":
        candidate_count = int(db.query(
            f"SELECT COUNT(*) c FROM collection_recommendations WHERE collection_id=? AND source_signature=? AND {NOT_SKIPPED}",
            (collection_id, signature))[0]["c"])
    detail = json.loads(model["detail_json"] or "{}") if model else {}
    return {"enabled": enabled, "min_items": threshold, "item_count": count,
            "usable_count": usable, "state": state, "candidate_count": candidate_count,
            "model": model["model"] if model else None,
            "trained_at": model["trained_at"] if model else None, "job": job,
            "ranking_mode": detail.get("ranking_mode"), "score_kind": "ranking",
            "min_positive_similarity": detail.get("min_positive_similarity"),
            "skipped_count": int(db.query("SELECT COUNT(*) c FROM collection_recommendation_skips WHERE collection_id=?",
                                          (collection_id,))[0]["c"])}


def reconcile(collection_id: int, force: bool = False, *, follow_up: bool = False) -> int | None:
    with db.transaction() as conn:
        row = _collection(collection_id)
        if row is None:
            return None
        threshold = min_items_for(row)
        if not bool(row["recommendations_enabled"]) or membership_count(collection_id) < threshold:
            db.execute("DELETE FROM collection_models WHERE collection_id=?", (collection_id,))
            db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
            return None
        if usable_media_count(collection_id) < threshold:
            db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
            return None
        # Corpus changes and restores can arrive as the running fit publishes.
        # One queued follow-up covers all changes made before that job starts.
        if follow_up:
            active = _has_queued_retrain(collection_id)
        else:
            active = jobs.has_active_for("collection_retrain", "collection_id", collection_id)
        if active:
            return None
        if not force:
            current = db.query("SELECT model, source_signature FROM collection_models WHERE collection_id=?",
                               (collection_id,))
            model_key = models.primary_model()
            if current and current[0]["model"] == model_key \
                    and current[0]["source_signature"] == source_signature(collection_id, model_key):
                return None
        db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
        job_id = jobs.enqueue("collection_retrain", {"collection_id": collection_id}, transaction=conn)
    jobs.wake()
    return job_id


def reconcile_all(force: bool = False, *, follow_up: bool = False) -> list[int]:
    queued = []
    for row in db.query("SELECT id FROM collections ORDER BY id"):
        job_id = reconcile(int(row["id"]), force=force, follow_up=follow_up)
        if job_id is not None:
            queued.append(job_id)
    return queued


def mark_all_stale() -> list[int]:
    db.execute("DELETE FROM collection_recommendations")
    return reconcile_all(force=True)


def set_collection_settings(collection_id: int, enabled: bool | None = None,
                            min_items: int | None = None,
                            use_global_min: bool = False) -> dict:
    if _collection(collection_id) is None:
        raise ValueError("collection not found")
    if enabled is not None:
        db.execute("UPDATE collections SET recommendations_enabled=? WHERE id=?",
                   (int(bool(enabled)), collection_id))
    if use_global_min:
        db.execute("UPDATE collections SET recommendation_min_items=NULL WHERE id=?", (collection_id,))
    elif min_items is not None:
        value = max(MIN_CONFIG_ITEMS, min(MAX_CONFIG_ITEMS, int(min_items)))
        db.execute("UPDATE collections SET recommendation_min_items=? WHERE id=?",
                   (value, collection_id))
    reconcile(collection_id, force=True)
    return status(collection_id)


def recommendations(collection_id: int, media: str = "all", limit: int = 60,
                    offset: int = 0) -> dict:
    info = status(collection_id)
    if info["state"] != "ready":
        return {"status": info, "items": [], "total": 0}
    signature = source_signature(collection_id)
    params: list = [collection_id, signature]
    where = f"collection_id=? AND source_signature=? AND {NOT_SKIPPED}"
    if media in ("image", "video"):
        where += " AND media_type=?"
        params.append(media)
    total = int(db.query(f"SELECT COUNT(*) c FROM collection_recommendations WHERE {where}",
                         tuple(params))[0]["c"])
    params.extend([max(1, min(200, int(limit))), max(0, int(offset))])
    rows = db.query(
        f"SELECT * FROM collection_recommendations WHERE {where} "
        "ORDER BY score DESC, media_type, media_id LIMIT ? OFFSET ?", tuple(params))
    image_meta = util.hydrate_image_meta(
        [int(row["media_id"]) for row in rows if row["media_type"] == "image"],
        "id, path, width, height, size, mtime",
    )
    video_meta = util.hydrate_video_meta(
        [int(row["media_id"]) for row in rows if row["media_type"] != "image"],
    )
    items = []
    for row in rows:
        media_id = int(row["media_id"])
        if row["media_type"] == "image":
            found = image_meta.get(media_id)
            if found is None:
                continue
            item = util.image_card(found, score=float(row["score"]))
        else:
            found = video_meta.get(media_id)
            if found is None:
                continue
            item = util.video_card(
                found,
                rep_ts=row["rep_ts"],
                segments=json.loads(row["segments_json"] or "[]"),
                include_id=True,
                include_path=True,
                score=float(row["score"]),
            )
        items.append(item)
    return {"status": info, "items": items, "total": total}


def dismiss(collection_id: int, items: list[dict]) -> int:
    if _collection(collection_id) is None:
        raise ValueError("collection not found")
    values = []
    for item in items:
        media_type = str(item.get("type", ""))
        if media_type not in ("image", "video"):
            continue
        raw_media_id = item.get("video_id") if media_type == "video" else item.get("id")
        if raw_media_id is None:
            continue
        media_id = int(raw_media_id)
        values.append((collection_id, media_type, media_id, item.get("rep_ts"), db.now()))
    if not values:
        return 0
    with db.transaction():
        db.executemany(
            """INSERT OR REPLACE INTO collection_recommendation_feedback
               (collection_id, media_type, media_id, rep_ts, created_at) VALUES (?,?,?,?,?)""",
            values)
        db.executemany(
            "DELETE FROM collection_recommendations WHERE collection_id=? AND media_type=? AND media_id=?",
            [(v[0], v[1], v[2]) for v in values])
    reconcile(collection_id, force=True)
    return len(values)


def clear_feedback(collection_id: int) -> int:
    count = int(db.query(
        "SELECT COUNT(*) c FROM collection_recommendation_feedback WHERE collection_id=?",
        (collection_id,))[0]["c"])
    db.execute("DELETE FROM collection_recommendation_feedback WHERE collection_id=?",
               (collection_id,))
    reconcile(collection_id, force=True)
    return count


def skip(collection_id: int, items: list[dict]) -> int:
    """Hide candidates persistently without teaching the model a dislike."""
    if _collection(collection_id) is None:
        raise ValueError("collection not found")
    keys = set()
    for item in items:
        media_type = item.get("type")
        if media_type not in ("image", "video"):
            continue
        raw_id = item.get("video_id") if media_type == "video" else item.get("id")
        if raw_id is not None:
            keys.add((collection_id, media_type, int(raw_id)))
    if not keys:
        return 0
    with db.transaction():
        db.executemany(
            """INSERT OR IGNORE INTO collection_recommendation_skips
               (collection_id, media_type, media_id, created_at) VALUES (?,?,?,?)""",
            [(*key, db.now()) for key in sorted(keys)])
        db.executemany(
            "DELETE FROM collection_recommendations WHERE collection_id=? AND media_type=? AND media_id=?",
            sorted(keys))
    return len(keys)


def list_skips(collection_id: int, limit: int = 200, offset: int = 0) -> dict:
    """Return saved neutral skips so an individual item can be restored."""
    if _collection(collection_id) is None:
        raise ValueError("collection not found")
    total = int(db.query(
        "SELECT COUNT(*) c FROM collection_recommendation_skips WHERE collection_id=?",
        (collection_id,))[0]["c"])
    rows = db.query(
        """SELECT sk.media_type, sk.media_id, sk.created_at,
                  COALESCE(i.path, v.path) AS path
             FROM collection_recommendation_skips sk
             LEFT JOIN images i ON sk.media_type='image' AND i.id=sk.media_id
             LEFT JOIN videos v ON sk.media_type='video' AND v.id=sk.media_id
            WHERE sk.collection_id=?
            ORDER BY sk.created_at DESC, sk.media_type, sk.media_id
            LIMIT ? OFFSET ?""",
        (collection_id, max(1, min(500, int(limit))), max(0, int(offset))))
    items = []
    for row in rows:
        item = {"type": row["media_type"], "id": int(row["media_id"]),
                "name": util.basename(row["path"]),
                "created_at": row["created_at"]}
        if item["type"] == "video":
            item["video_id"] = item["id"]
        items.append(item)
    return {"items": items, "total": total}


def restore_skips(collection_id: int, items: list[dict]) -> int:
    """Restore selected skips and request refreshed candidates once."""
    if _collection(collection_id) is None:
        raise ValueError("collection not found")
    keys = set()
    for item in items:
        media_type = item.get("type")
        if media_type not in ("image", "video"):
            continue
        raw_id = item.get("video_id") if media_type == "video" else item.get("id")
        if raw_id is not None:
            keys.add((collection_id, media_type, int(raw_id)))
    if not keys:
        return 0
    with db.transaction():
        existing = _skipped_keys(collection_id)
        count = sum(1 for key in keys if key[1:] in existing)
        db.executemany(
            "DELETE FROM collection_recommendation_skips WHERE collection_id=? AND media_type=? AND media_id=?",
            sorted(keys))
        if count:
            _bump_restore_revision(collection_id)
    if count:
        _reconcile_after_restore(collection_id)
    return count


def _has_queued_retrain(collection_id: int) -> bool:
    return any(json.loads(row["payload"] or "{}").get("collection_id") == collection_id
               for row in db.query(
                   "SELECT payload FROM jobs WHERE kind='collection_retrain' AND state='queued'"))


def _reconcile_after_restore(collection_id: int) -> None:
    reconcile(collection_id, force=True, follow_up=True)


def clear_skips(collection_id: int) -> int:
    if _collection(collection_id) is None:
        raise ValueError("collection not found")
    with db.transaction():
        count = int(db.query(
            "SELECT COUNT(*) c FROM collection_recommendation_skips WHERE collection_id=?",
            (collection_id,))[0]["c"])
        if count:
            db.execute("DELETE FROM collection_recommendation_skips WHERE collection_id=?",
                       (collection_id,))
            _bump_restore_revision(collection_id)
    if count:
        _reconcile_after_restore(collection_id)
    return count


def run_collection_retrain_job(context: jobs.JobContext) -> None:
    """Run collection fitting through one lifecycle context.

    ``train_collection`` retains its optional context argument for direct
    synchronous callers, while the registered job always receives one real
    context so cancellation and shutdown remain typed and distinguishable.
    """
    collection_id = int(context.payload["collection_id"])
    context.checkpoint()
    before = source_signature(collection_id) if _collection(collection_id) else None
    result = train_collection(collection_id, context.report_progress, context=context)
    context.report_progress({"phase": "done", "collection_id": collection_id, "result": result})
    current = _collection(collection_id)
    if current is None or before == source_signature(collection_id):
        return
    # Settings or membership may change while fitting. Clear derived rows
    # immediately when the collection is no longer eligible; otherwise queue
    # exactly one follow-up after this running job so the update is not lost.
    if not bool(current["recommendations_enabled"]) \
            or membership_count(collection_id) < min_items_for(current):
        with db.transaction():
            db.execute("DELETE FROM collection_models WHERE collection_id=?", (collection_id,))
            db.execute("DELETE FROM collection_recommendations WHERE collection_id=?", (collection_id,))
        return
    reconcile(collection_id, force=True, follow_up=True)
