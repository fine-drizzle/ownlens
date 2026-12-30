"""Per-tag lightweight scalar precision gates.

Semantic gates use a fixed eight-value feature vector derived from frozen CLIP
and optional DINO similarities.  The retrieval path stays recall-first; the
gate is used for precision-oriented filtering, review explanations, and
auto-label eligibility.  Two things beyond a plain logistic regression:

1. Zero-shot bootstrap (§4.2): every semantic tag also gets a CLIP
   zero-shot score from its prompt text, percentile-normalized against the
   library. Before enough labels exist the trained classifier is blended in
   proportionally (0 labels = pure zero-shot, 30+ = pure classifier) — so a
   brand new tag ranks usefully before a single label has been made.
2. A diversified, priority-ordered labeling queue (§4.4): early on it
   surfaces the *most likely* matches (to collect positives fast); once
   enough labels exist it switches to uncertainty-first active learning;
   either way, near-duplicate and same-cluster images are capped so a page
   of candidates is never all near-identical.
"""
import json
import random
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict

from . import db, hashing, jobs, models, precision_gate, search_context, util, visual_model
from .i18n import tr
from .search import embedding_matrix

MIN_PER_CLASS = 2
CV_MIN_LABELS = 30
FULL_TRUST_LABELS = 30
AUTO_RETRAIN_EVENT_INTERVAL = 10   # §4.1: retrain after this many new label events

# legacy/docs/PLAN-FRAME-LABELS.md §3.1: video-frame training-sample weighting.
# A frame the user paused the player to label counts double (deliberate
# attention); every (video, tag) pair's *total* frame weight is capped so a
# single "label the whole video" pass can never outweigh a handful of
# hand-picked image labels.
PLAYER_SOURCE_WEIGHT = 2.0
FRAME_WEIGHT_CAP_PER_VIDEO = precision_gate.FRAME_WEIGHT_CAP_PER_VIDEO

# Public aliases used by the API/UI and by callers that need to explain a
# result without importing the implementation module directly.
FEATURE_SCHEMA = precision_gate.FEATURE_SCHEMA
FEATURE_NAMES = precision_gate.FEATURE_NAMES
TARGET_PRECISION = precision_gate.TARGET_PRECISION
MIN_CALIBRATION_POSITIVE_PREDICTIONS = precision_gate.MIN_CALIBRATION_POSITIVE_PREDICTIONS


def _get_tag(tag_id: int):
    rows = db.query("SELECT * FROM tags WHERE id=?", (tag_id,))
    return rows[0] if rows else None


def _tag_prompts(tag) -> list[str]:
    """Resolve the zero-shot description sentence(s) for a tag (docs/
    PLAN-LABELING-V3.md §V3-1): `prompts` (JSON list, new) -> `prompt`
    (single, legacy) -> `name`. A tag that never set `prompts` collapses to
    exactly today's single-sentence behavior — this is what S-Z1 guards."""
    raw = tag["prompts"]
    if raw:
        try:
            lst = json.loads(raw)
            cleaned = [s.strip() for s in lst if isinstance(s, str) and s.strip()]
            if cleaned:
                return cleaned
        except Exception:
            pass
    single = tag["prompt"] or tag["name"]
    return [single] if single else []


# CJK Unified Ideographs (+ Extension A), Hiragana/Katakana, Hangul syllables —
# good enough to detect "this prompt is Chinese/Japanese/Korean text" without
# pulling in a real language-detection dependency for a UI hint.
_CJK_RE = re.compile(
    r"[一-鿿㐀-䶿぀-ゟ゠-ヿ가-힣]")


def prompt_language_warning(tag) -> dict | None:
    """English-only primary models (ViT-B-32, ViT-L-14) use LAION's CLIP
    tokenizer: a non-English prompt (e.g. a CJK word) doesn't error, it just produces a
    near-meaningless zero-shot ranking — silently, which is worse than an
    error. Warn whenever every resolved prompt is CJK-only and the primary
    model can't read it, so the tag-creation UI can nudge the user toward an
    English prompt or SigLIP2-B16 (the multilingual model) instead."""
    if tag is None or tag["feature_space"] != "semantic":
        return None
    primary = models.primary_model()
    if models.MODEL_REGISTRY.get(primary, {}).get("multilingual", False):
        return None
    prompts = _tag_prompts(tag)
    if any(not _CJK_RE.search(p) for p in prompts):
        return None
    return {
        "code": "prompt_language_unsupported",
        "primary_model": primary,
        "suggested_model": "SigLIP2-B16",
        "suggested_model_enabled": "SigLIP2-B16" in models.enabled_models(),
        "message": tr(
            "目前主模型 {primary} 只看得懂英文描述。"
            "請在「描述」加一兩句英文(例如 a woman wearing a qipao),"
            "或把主模型換成 SigLIP2-B16。",
            primary=primary,
        ),
    }


def _label_count(tag_id: int) -> int:
    """Count of both image and video-frame labels for this tag (§3.2):
    both are real training evidence and should count equally toward the
    zero-shot/classifier trust blend and the active-learning phase switch."""
    img = db.query(
        "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value IN (1,-1)", (tag_id,))[0]["c"]
    # Frames are counted with the same per-video cap as training weights
    # (§3.1): otherwise one "label the whole video" pass (200 frames) would
    # claim full classifier trust (w=1.0) for a model that effectively saw
    # ~8 weighted samples, and skip the queue's positive-collection phase.
    frame = sum(
        min(r["c"], int(FRAME_WEIGHT_CAP_PER_VIDEO)) for r in db.query(
            "SELECT COUNT(*) c FROM frame_labels WHERE tag_id=? AND value IN (1,-1) "
            "GROUP BY video_id", (tag_id,)))
    return img + frame


def _frame_training_rows(tag_id: int, model: str) -> list[tuple[np.ndarray, int, float, int]]:
    """(vector, y∈{0,1}, sample_weight) for every frame_labels row of this
    tag that still has a matching video_frames row in the current primary
    model's space (JOIN on (video_id, ts, model)). A label with no matching
    frame — e.g. left over after the sampling preset changed — is silently
    skipped rather than erroring; see legacy/docs/PLAN-FRAME-LABELS.md §2.1."""
    rows = db.query(
        """SELECT fl.video_id, fl.value, fl.source, vf.vector FROM frame_labels fl
           JOIN video_frames vf
             ON vf.video_id = fl.video_id AND vf.ts = fl.ts AND vf.model = ?
           JOIN videos v ON v.id = fl.video_id
           WHERE fl.tag_id = ? AND fl.value IN (1, -1) AND v.missing = 0""",
        (model, tag_id))
    if not rows:
        return []
    n_by_video: dict[int, int] = {}
    for r in rows:
        n_by_video[r["video_id"]] = n_by_video.get(r["video_id"], 0) + 1
    out = []
    for r in rows:
        source_w = PLAYER_SOURCE_WEIGHT if r["source"] == "player" else 1.0
        weight = source_w * min(1.0, FRAME_WEIGHT_CAP_PER_VIDEO / n_by_video[r["video_id"]])
        vec = np.frombuffer(r["vector"], dtype=np.float32)
        out.append((vec, 1 if r["value"] == 1 else 0, weight, r["video_id"]))
    return out


# ---------- scalar precision-gate data/features ----------

def _image_group_keys() -> dict[int, str]:
    """Return stable duplicate groups for split assignment.

    Exact content hashes and near-duplicate pHashes are calculated by the
    indexer when available.  A missing hash simply leaves an image in its own
    group.  Video frames are grouped by video in `_collect_semantic_samples`
    because adjacent frames are highly correlated even without a pHash.
    """
    rows = [dict(r) for r in db.query(
        "SELECT id, content_hash, phash FROM images WHERE missing=0")]
    result = {int(r["id"]): f"image:{int(r['id'])}" for r in rows}
    try:
        duplicate_groups = hashing.find_duplicate_groups(rows)
    except Exception:
        duplicate_groups = []
    for group in duplicate_groups:
        token = "duplicate:" + ":".join(str(x) for x in sorted(group))
        for image_id in group:
            result[int(image_id)] = token
    for row in rows:
        if row.get("content_hash"):
            # Exact hashes take precedence over a singleton image group while
            # retaining pHash grouping when it exists.
            result.setdefault(int(row["id"]), f"content:{row['content_hash']}")
    return result


def _collect_semantic_samples(tag_id: int, clip_model: str,
                              dino_key: str | None, *,
                              include_groups: bool = True) -> list[precision_gate.GateSample]:
    """Load current 1/-1 image and semantic-frame labels.

    Validation/test labels are loaded here only as labelled rows.  The caller
    assigns splits first and passes train rows only as prototypes, so no
    validation/test vector can leak into the gate features.
    """
    if include_groups:
        image_rows = db.query(
            """SELECT l.image_id, l.value, e.vector, i.content_hash, i.phash,
                      COALESCE((SELECT le.source FROM label_events le
                                WHERE le.image_id=l.image_id AND le.tag_id=l.tag_id
                                  AND le.action='set'
                                ORDER BY le.id DESC LIMIT 1), 'manual') AS source
                 FROM labels l
                 JOIN embeddings e ON e.image_id=l.image_id AND e.model=?
                 JOIN images i ON i.id=l.image_id
                WHERE l.tag_id=? AND l.value IN (1,-1) AND i.missing=0""",
            (clip_model, tag_id))
    else:
        image_rows = db.query(
            """SELECT l.image_id, l.value, e.vector, 'manual' AS source
                 FROM labels l
                 JOIN embeddings e ON e.image_id=l.image_id AND e.model=?
                 JOIN images i ON i.id=l.image_id
                WHERE l.tag_id=? AND l.value IN (1,-1) AND i.missing=0""",
            (clip_model, tag_id))
    image_ids = [int(r["image_id"]) for r in image_rows]
    dino_images: dict[int, np.ndarray] = {}
    if dino_key and image_ids:
        for r in util.query_in_chunks(
            "SELECT image_id, vector FROM embeddings WHERE model=? AND image_id IN ({holes})",
            image_ids,
            prefix_args=(dino_key,),
        ):
            dino_images[int(r["image_id"])] = util.from_f32_blob(r["vector"])
    groups = _image_group_keys() if include_groups else {}
    samples: list[precision_gate.GateSample] = []
    for row in image_rows:
        image_id = int(row["image_id"])
        samples.append(precision_gate.GateSample(
            key=f"image:{image_id}", kind="image", entity_id=image_id, ts=None,
            value=1 if int(row["value"]) == 1 else 0,
            source=str(row["source"] or "manual"),
            clip_vector=util.from_f32_blob(row["vector"]),
            dino_vector=dino_images.get(image_id),
            group_key=groups.get(image_id, f"image:{image_id}")))

    frame_rows = db.query(
        """SELECT fl.video_id, fl.ts, fl.value, fl.source, vf.vector
             FROM frame_labels fl
             JOIN video_frames vf
               ON vf.video_id=fl.video_id AND vf.ts=fl.ts AND vf.model=?
             JOIN videos v ON v.id=fl.video_id
            WHERE fl.tag_id=? AND fl.value IN (1,-1) AND v.missing=0""",
        (clip_model, tag_id))
    dino_frames: dict[tuple[int, float], np.ndarray] = {}
    if dino_key and frame_rows:
        video_ids = sorted({int(r["video_id"]) for r in frame_rows})
        dino_rows = db.query(
            f"SELECT video_id, ts, vector FROM video_frames WHERE model=? AND video_id IN "
            f"({','.join('?' * len(video_ids))})",
            (dino_key, *video_ids))
        dino_frames = {(int(r["video_id"]), round(float(r["ts"]), 6)):
                       np.frombuffer(r["vector"], dtype=np.float32) for r in dino_rows}
    for row in frame_rows:
        video_id, ts = int(row["video_id"]), float(row["ts"])
        samples.append(precision_gate.GateSample(
            key=f"frame:{video_id}:{ts:.6f}", kind="frame", entity_id=video_id,
            ts=ts, value=1 if int(row["value"]) == 1 else 0,
            source=str(row["source"] or "manual"),
            clip_vector=util.from_f32_blob(row["vector"]),
            dino_vector=dino_frames.get((video_id, round(ts, 6))),
            group_key=f"video:{video_id}"))
    return samples


def _load_split_assignment(row) -> dict[str, str]:
    raw = row["split_assignment"] if row is not None else None
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("samples"), dict):
            parsed = parsed["samples"]
        return {str(k): str(v) for k, v in parsed.items()
                if v in ("train", "calibration", "test")}
    except Exception:
        return {}


def _assign_splits(tag_id: int, samples: list[precision_gate.GateSample], row) -> dict[str, str]:
    """Extend a persisted assignment without moving existing groups."""
    assignment = _load_split_assignment(row)
    group_split: dict[str, str] = {}
    for sample in samples:
        if sample.key in assignment:
            group_split.setdefault(sample.group_key, assignment[sample.key])
    for sample in sorted(samples, key=lambda s: s.key):
        if sample.group_key in group_split:
            assignment[sample.key] = group_split[sample.group_key]
        else:
            split = precision_gate.deterministic_split(tag_id, sample.group_key)
            group_split[sample.group_key] = split
            assignment[sample.key] = split

    # A classifier must see both classes in train.  Promote a whole group when
    # the stable hash happened to put a class entirely in calibration/test.
    for value in (0, 1):
        if any(s.value == value and assignment.get(s.key) == "train" for s in samples):
            continue
        candidates = sorted(
            {s.group_key for s in samples if s.value == value},
        )
        if candidates:
            chosen = candidates[0]
            group_split[chosen] = "train"
            for sample in samples:
                if sample.group_key == chosen:
                    assignment[sample.key] = "train"
    return assignment


def _prompt_embeddings(model_key: str, tag) -> list[np.ndarray]:
    vectors: list[np.ndarray] = []
    for prompt in _tag_prompts(tag):
        try:
            vectors.append(np.asarray(search_context.embed_text(model_key, prompt), dtype=np.float32))
        except Exception:
            # A cached CLIP image space remains useful for a gate even when a
            # text checkpoint is unavailable in an offline/test environment.
            continue
    return vectors


def _features_for_samples(samples: list[precision_gate.GateSample],
                          train_samples: list[precision_gate.GateSample],
                          prompt_vectors: list[np.ndarray]) -> np.ndarray:
    def build(rows, prototypes):
        return precision_gate.build_scalar_features(
            [s.clip_vector for s in rows], prompt_vectors,
            [s.clip_vector for s in prototypes if s.value == 1],
            [s.clip_vector for s in prototypes if s.value == 0],
            [s.dino_vector for s in rows],
            [s.dino_vector for s in prototypes if s.value == 1 and s.dino_vector is not None],
            [s.dino_vector for s in prototypes if s.value == 0 and s.dino_vector is not None],
            [s.dino_vector is not None for s in rows])

    raw = build(samples, train_samples)
    # Train features must not get a perfect match from themselves or their
    # adjacent frames/duplicate copies. Held-out groups use all train prototypes.
    for group in {s.group_key for s in train_samples}:
        indices = [i for i, s in enumerate(samples) if s.group_key == group]
        prototypes = [s for s in train_samples if s.group_key != group]
        raw[indices] = build([samples[i] for i in indices], prototypes)
    return raw


def maybe_auto_retrain(tag_id: int) -> None:
    """Enqueue a retrain job when enough new labels have accumulated (§4.1).
    Called after every label write. Cheap and idempotent: it never trains
    inline (that belongs on the worker thread) and never double-queues a tag
    that already has a retrain pending/running. Counts image and video-frame
    labels together (legacy/docs/PLAN-FRAME-LABELS.md §3.2) — a tag labeled purely
    on video frames must still be able to trigger its first training run."""
    tag = _get_tag(tag_id)
    if tag is None or tag["kind"] != "binary":
        return  # ordinal training arrives in a later milestone
    if tag["feature_space"] != "semantic":
        return
    if jobs.has_active_for("retrain", "tag_id", tag_id):
        return
    clf = db.query("SELECT trained_at, feature_schema, gate_status FROM classifiers WHERE tag_id=?",
                   (tag_id,))
    if clf:
        if clf[0]["feature_schema"] == FEATURE_SCHEMA:
            if clf[0]["gate_status"] == "stale":
                jobs.enqueue("retrain", {"tag_id": tag_id})
                return
        else:
            jobs.enqueue("retrain", {"tag_id": tag_id})
            return
        trained_at = clf[0]["trained_at"]
        n_new = db.query(
            "SELECT COUNT(*) c FROM label_events WHERE tag_id=? AND created_at > ?",
            (tag_id, trained_at))[0]["c"]
        n_new += db.query(
            "SELECT COUNT(*) c FROM frame_label_events WHERE tag_id=? AND created_at > ?",
            (tag_id, trained_at))[0]["c"]
        if n_new >= AUTO_RETRAIN_EVENT_INTERVAL:
            jobs.enqueue("retrain", {"tag_id": tag_id})
    else:
        # No classifier yet: train as soon as the label set becomes trainable.
        n_pos = db.query(
            "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value=1", (tag_id,))[0]["c"]
        n_neg = db.query(
            "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value=-1", (tag_id,))[0]["c"]
        n_pos += db.query(
            "SELECT COUNT(*) c FROM frame_labels WHERE tag_id=? AND value=1", (tag_id,))[0]["c"]
        n_neg += db.query(
            "SELECT COUNT(*) c FROM frame_labels WHERE tag_id=? AND value=-1", (tag_id,))[0]["c"]
        if n_pos >= MIN_PER_CLASS and n_neg >= MIN_PER_CLASS:
            jobs.enqueue("retrain", {"tag_id": tag_id})


def reconcile_gate_versions() -> None:
    """Rebuild derived gates after an algorithm upgrade; preserve all labels."""
    for row in db.query("SELECT tag_id FROM classifiers WHERE feature_schema IS NULL OR feature_schema != ?",
                        (FEATURE_SCHEMA,)):
        maybe_auto_retrain(int(row["tag_id"]))


def _legacy_train(tag_id: int) -> dict:
    """Train (or retrain) the classifier for one tag and rescore all images."""
    tag = _get_tag(tag_id)
    if tag is None:
        return {"ok": False, "error": "tag not found"}
    if tag["kind"] != "binary":
        return {"ok": False, "error": tr("此標籤類型尚未支援訓練(程度型標籤將於後續版本支援)")}
    if tag["feature_space"] != "semantic":
        return {"ok": False, "error": tr("未知的特徵空間 {space}", space=tag['feature_space'])}

    primary = models.primary_model()
    rows = db.query(
        """SELECT l.image_id, l.value, e.vector FROM labels l
           JOIN embeddings e ON e.image_id = l.image_id
           JOIN images i ON i.id = l.image_id
           WHERE l.tag_id=? AND l.value IN (1,-1) AND i.missing=0 AND e.model=?""",
        (tag_id, primary),
    )
    X_img, y_img = [], []
    for r in rows:
        X_img.append(np.frombuffer(r["vector"], dtype=np.float32))
        y_img.append(1 if r["value"] == 1 else 0)

    # legacy/docs/PLAN-FRAME-LABELS.md §3.1: video-frame labels join the same
    # training matrix as weighted samples. With zero frame labels (the
    # common case today) X/y/sample_weight reduce to exactly the image-only
    # data with weight 1.0 each, so the fit below is numerically identical
    # to before this was added.
    frame_rows = _frame_training_rows(tag_id, primary)
    X = list(X_img) + [v for v, _, _, _ in frame_rows]
    y = y_img + [v for _, v, _, _ in frame_rows]
    sample_weight = [1.0] * len(y_img) + [w for _, _, w, _ in frame_rows]

    # Reported/threshold counts use the same per-video cap as the weights,
    # so a bulk-labeled video reads as ~8 samples, not 200 (see _label_count).
    per_video: dict[tuple[int, int], int] = {}
    for _, yv, _, vid in frame_rows:
        per_video[(vid, yv)] = per_video.get((vid, yv), 0) + 1
    cap = int(FRAME_WEIGHT_CAP_PER_VIDEO)
    n_pos = int(sum(y_img)) + sum(min(c, cap) for (_, yv), c in per_video.items() if yv == 1)
    n_neg = (len(y_img) - int(sum(y_img))) + sum(
        min(c, cap) for (_, yv), c in per_video.items() if yv == 0)
    if n_pos < MIN_PER_CLASS or n_neg < MIN_PER_CLASS:
        return {"ok": False,
                "error": tr("至少需要 {min_pos} 個正例與 {min_neg} 個反例(目前 {n_pos} 正 / {n_neg} 反)",
                            min_pos=MIN_PER_CLASS, min_neg=MIN_PER_CLASS,
                            n_pos=n_pos, n_neg=n_neg)}

    X = np.vstack(X)
    y = np.array(y)
    sample_weight = np.array(sample_weight, dtype=np.float64)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    clf.fit(X, y, sample_weight=sample_weight)
    train_acc = float(clf.score(X, y, sample_weight=sample_weight))

    # cv_score is computed from image samples only: frame samples from the
    # same video are highly correlated with each other, and letting them
    # spread across CV folds would leak signal and inflate the score.
    cv_score = None
    if len(y_img) >= CV_MIN_LABELS:
        try:
            X_img_arr, y_img_arr = np.vstack(X_img), np.array(y_img)
            n_pos_img, n_neg_img = int(sum(y_img)), len(y_img) - int(sum(y_img))
            folds = min(5, n_pos_img, n_neg_img)
            proba = cross_val_predict(
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
                X_img_arr, y_img_arr, cv=folds, method="predict_proba")[:, 1]
            cv_score = float(average_precision_score(y_img_arr, proba))
        except Exception:
            cv_score = None

    db.execute(
        """INSERT OR REPLACE INTO classifiers
           (tag_id, coef, intercept, intercept2, coef2, model, n_pos, n_neg,
            train_accuracy, cv_score, trained_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (tag_id, clf.coef_[0].astype(np.float32).tobytes(), float(clf.intercept_[0]),
         None, None, primary, int(n_pos), int(n_neg), train_acc, cv_score, db.now()),
    )
    n_scored = rescore(tag_id)
    return {"ok": True, "n_pos": int(n_pos), "n_neg": int(n_neg),
            "train_accuracy": train_acc, "cv_score": cv_score,
            "reliable": len(y_img) >= CV_MIN_LABELS, "n_scored": n_scored}


def _gate_row(tag_id: int):
    rows = db.query("SELECT * FROM classifiers WHERE tag_id=?", (tag_id,))
    return rows[0] if rows else None


def _gate_row_is_usable(row, model_key: str) -> bool:
    if row is None or row["feature_schema"] != FEATURE_SCHEMA:
        return False
    if row["gate_status"] not in ("ready", "review_only"):
        return False
    if row["model"] != model_key:
        return False
    if row["dino_model_key"] != visual_model.active_key():
        return False
    if row["feature_mean"] is None or row["feature_std"] is None:
        return False
    coef = np.frombuffer(row["coef"], dtype=np.float32)
    mean = np.frombuffer(row["feature_mean"], dtype=np.float32)
    std = np.frombuffer(row["feature_std"], dtype=np.float32)
    return (coef.shape == (len(FEATURE_NAMES),)
            and mean.shape == (len(FEATURE_NAMES),)
            and std.shape == (len(FEATURE_NAMES),))


def _query_dino_vectors(entity_ids, frame_ts, dino_key: str | None) -> np.ndarray | list[np.ndarray | None]:
    if not dino_key or entity_ids is None:
        return [None] * (len(entity_ids) if entity_ids is not None else 0)
    from . import search as search_mod

    if frame_ts is None:
        ids = [int(x) for x in entity_ids]
        if not ids:
            return []
        dino_ids, dino_matrix = search_mod.embedding_matrix(dino_key)
        if dino_matrix.size == 0 or not dino_ids:
            return [None] * len(ids)
        if len(dino_ids) == len(ids) and list(dino_ids) == ids:
            return dino_matrix
        pos = {int(img_id): i for i, img_id in enumerate(dino_ids)}
        return [dino_matrix[pos[image_id]] if image_id in pos else None for image_id in ids]

    ids_arr = np.asarray(entity_ids, dtype=np.int64)
    ts_arr = np.asarray(frame_ts, dtype=np.float64)
    if len(ids_arr) == 0:
        return []
    dino_vids, dino_ts, dino_matrix = search_mod.video_frame_matrix(dino_key)
    if dino_matrix.size == 0 or len(dino_vids) == 0:
        return [None] * len(ids_arr)
    if (len(dino_vids) == len(ids_arr) and len(dino_ts) == len(ts_arr)
            and np.array_equal(dino_vids, ids_arr)
            and np.allclose(dino_ts, ts_arr, atol=1e-6, rtol=0.0)):
        return dino_matrix
    found = {(int(v), round(float(t), 6)): dino_matrix[i]
             for i, (v, t) in enumerate(zip(dino_vids, dino_ts))}
    return [found.get((int(vid), round(float(ts), 6))) for vid, ts in zip(ids_arr, ts_arr)]


def _gate_prototypes(tag_id: int, row) -> tuple[list[np.ndarray], list[np.ndarray],
                                                  list[np.ndarray], list[np.ndarray]]:
    try:
        metadata = json.loads(row["metadata_json"] or "{}")
    except Exception:
        metadata = {}
    samples = _collect_semantic_samples(
        tag_id, row["model"], row["dino_model_key"], include_groups=False)
    by_key = {s.key: s for s in samples}

    def pick(name: str, value: int, dino: bool = False) -> list[np.ndarray]:
        keys = metadata.get(name, [])
        if not isinstance(keys, list):
            keys = []
        out = []
        for key in keys:
            sample = by_key.get(str(key))
            if sample is None or sample.value != value:
                continue
            vector = sample.dino_vector if dino else sample.clip_vector
            if vector is not None:
                out.append(vector)
        return out

    return (pick("clip_positive_keys", 1), pick("clip_negative_keys", 0),
            pick("dino_positive_keys", 1, True), pick("dino_negative_keys", 0, True))


def _gate_feature_matrix(tag_id: int, model_key: str, matrix: np.ndarray,
                         entity_ids=None, frame_ts=None, row=None) -> np.ndarray | None:
    row = row or _gate_row(tag_id)
    if not _gate_row_is_usable(row, model_key):
        return None
    clip = np.asarray(matrix, dtype=np.float32)
    if clip.ndim == 1:
        clip = clip.reshape(1, -1)
    if clip.ndim != 2 or clip.shape[0] == 0:
        return None
    pos, neg, dino_pos, dino_neg = _gate_prototypes(tag_id, row)
    prompt_vectors = _prompt_embeddings(model_key, _get_tag(tag_id))
    dino_vectors = _query_dino_vectors(entity_ids, frame_ts, row["dino_model_key"])
    if entity_ids is None:
        dino_vectors = [None] * len(clip)
    dino_available = (np.ones(len(clip), dtype=np.float64)
                      if isinstance(dino_vectors, np.ndarray)
                      else [vector is not None for vector in dino_vectors])
    features = precision_gate.build_scalar_features(
        clip, prompt_vectors, pos, neg, dino_vectors, dino_pos, dino_neg,
        dino_available)
    mean = np.frombuffer(row["feature_mean"], dtype=np.float32)
    std = np.frombuffer(row["feature_std"], dtype=np.float32)
    return precision_gate.apply_standardizer(features, mean, std)


def _gate_probabilities(tag_id: int, model_key: str, matrix: np.ndarray,
                        entity_ids=None, frame_ts=None) -> np.ndarray | None:
    row = _gate_row(tag_id)
    features = _gate_feature_matrix(tag_id, model_key, matrix, entity_ids, frame_ts, row)
    if features is None:
        return None
    coef = np.frombuffer(row["coef"], dtype=np.float32)
    return np.asarray(precision_gate.sigmoid(features @ coef + row["intercept"]),
                      dtype=np.float64)


def _discard_semantic_gate(tag_id: int) -> None:
    """Remove a gate that no longer has enough current evidence.

    Labels and event history remain the source of truth.  The coefficient and
    score rows are rebuildable derived data, so retaining an old ready gate
    after labels were cleared could incorrectly permit auto-write.
    """
    with db.transaction():
        db.execute("DELETE FROM classifiers WHERE tag_id=?", (tag_id,))
        db.execute("DELETE FROM scores WHERE tag_id=?", (tag_id,))


def train(tag_id: int) -> dict:
    """Train a scalar gate."""
    tag = _get_tag(tag_id)
    if tag is None:
        return {"ok": False, "error": "tag not found"}
    if tag["kind"] != "binary":
        return {"ok": False, "error": "only binary tags can be trained"}
    if tag["feature_space"] != "semantic":
        return {"ok": False, "error": f"unsupported feature space {tag['feature_space']}"}

    primary = models.primary_model()
    dino_key = visual_model.active_key()
    samples = _collect_semantic_samples(tag_id, primary, dino_key)
    n_pos = int(sum(s.value == 1 for s in samples))
    n_neg = int(sum(s.value == 0 for s in samples))
    if n_pos < MIN_PER_CLASS or n_neg < MIN_PER_CLASS:
        _discard_semantic_gate(tag_id)
        return {"ok": False,
                "error": tr("需要至少 {min_pos} 個正例與 {min_neg} 個反例 （目前 {n_pos}+ / {n_neg}-）",
                            min_pos=MIN_PER_CLASS, min_neg=MIN_PER_CLASS,
                            n_pos=n_pos, n_neg=n_neg),
                "gate_status": "untrained", "n_pos": n_pos, "n_neg": n_neg}

    old_rows = db.query("SELECT * FROM classifiers WHERE tag_id=?", (tag_id,))
    assignment = _assign_splits(tag_id, samples, old_rows[0] if old_rows else None)
    split_of = {sample.key: assignment[sample.key] for sample in samples}
    train_samples = [s for s in samples if split_of[s.key] == "train"]
    calibration_samples = [s for s in samples if split_of[s.key] == "calibration"
                           and s.source in precision_gate.HUMAN_SOURCES]
    test_samples = [s for s in samples if split_of[s.key] == "test"
                    and s.source in precision_gate.HUMAN_SOURCES]
    if len({s.value for s in train_samples}) < 2:
        _discard_semantic_gate(tag_id)
        return {"ok": False, "error": "train split lacks both classes",
                "gate_status": "review_only", "n_pos": n_pos, "n_neg": n_neg}

    prompt_vectors = _prompt_embeddings(primary, tag)
    raw = _features_for_samples(samples, train_samples, prompt_vectors)
    train_indices = [i for i, s in enumerate(samples) if split_of[s.key] == "train"]
    cal_indices = [i for i, s in enumerate(samples) if split_of[s.key] == "calibration"
                   and s.source in precision_gate.HUMAN_SOURCES]
    test_indices = [i for i, s in enumerate(samples) if split_of[s.key] == "test"
                    and s.source in precision_gate.HUMAN_SOURCES]
    mean, std = precision_gate.fit_standardizer(raw[train_indices])
    features = precision_gate.apply_standardizer(raw, mean, std)
    y = np.asarray([s.value for s in samples], dtype=np.int64)
    weights = precision_gate.training_weights(train_samples)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    clf.fit(features[train_indices], y[train_indices],
            sample_weight=weights)
    train_acc = float(clf.score(features[train_indices], y[train_indices],
                                sample_weight=weights))

    probabilities = precision_gate.sigmoid(features @ clf.coef_[0] + clf.intercept_[0])
    y_cal, p_cal = y[cal_indices], probabilities[cal_indices]
    threshold_result = precision_gate.choose_calibration_threshold(
        y_cal, p_cal, group_keys=[s.group_key for s in calibration_samples])
    threshold = threshold_result["threshold"]
    val_precision, val_recall = threshold_result["precision"], threshold_result["recall"]
    y_test, p_test = y[test_indices], probabilities[test_indices]
    test_precision, test_recall, _ = precision_gate.binary_metrics(y_test, p_test, threshold)
    has_test_classes = len(set(y_test.tolist())) == 2
    test_evidence = precision_gate.precision_evidence(
        y_test, p_test, threshold, [s.group_key for s in test_samples])
    auto_allowed = bool(threshold_result["allowed"] and has_test_classes and test_evidence["allowed"])
    status = "ready" if auto_allowed else "review_only"
    if threshold_result["allowed"] and not has_test_classes:
        threshold_result["reason"] = "test_missing_class"
    elif threshold_result["allowed"] and not test_evidence["allowed"]:
        threshold_result["reason"] = ("test_insufficient_independent_evidence"
                                      if test_evidence["n_groups"] < precision_gate.MIN_AUTO_POSITIVE_GROUPS
                                      else "test_precision_confidence_not_met")
    cv_score = None
    if len(y_cal) and len(set(y_cal.tolist())) == 2:
        try:
            cv_score = float(average_precision_score(y_cal, p_cal))
        except Exception:
            cv_score = None

    metadata = {
        "feature_schema": FEATURE_SCHEMA,
        "target_precision": TARGET_PRECISION,
        "threshold_reason": threshold_result["reason"],
        "n_calibration_predicted_positive": threshold_result["n_predicted_positive"],
        "calibration_evidence": threshold_result.get("evidence"),
        "test_evidence": test_evidence,
        "training_weight": float(weights.sum()),
        "train_keys": [s.key for s in train_samples],
        "calibration_keys": [s.key for s in calibration_samples],
        "test_keys": [s.key for s in test_samples],
        "clip_positive_keys": [s.key for s in train_samples if s.value == 1],
        "clip_negative_keys": [s.key for s in train_samples if s.value == 0],
        "dino_positive_keys": [s.key for s in train_samples
                               if s.value == 1 and s.dino_vector is not None],
        "dino_negative_keys": [s.key for s in train_samples
                               if s.value == 0 and s.dino_vector is not None],
    }
    db.execute(
        """INSERT OR REPLACE INTO classifiers
           (tag_id, coef, intercept, intercept2, coef2, model, n_pos, n_neg,
            train_accuracy, cv_score, trained_at, feature_schema, metadata_json,
            feature_names, feature_mean, feature_std, dino_model_key,
            gate_threshold, validation_precision, validation_recall,
            test_precision, test_recall, n_train, n_calibration, n_test,
            split_assignment, gate_status, auto_label_allowed)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (tag_id, clf.coef_[0].astype(np.float32).tobytes(), float(clf.intercept_[0]),
         None, None, primary, n_pos, n_neg, train_acc, cv_score, db.now(),
         FEATURE_SCHEMA, json.dumps(metadata, ensure_ascii=False),
         json.dumps(list(FEATURE_NAMES), ensure_ascii=False),
         np.asarray(mean, dtype=np.float32).tobytes(),
         np.asarray(std, dtype=np.float32).tobytes(), dino_key, threshold,
         val_precision, val_recall, test_precision, test_recall,
         len(train_samples), len(calibration_samples), len(test_samples),
         json.dumps(assignment, ensure_ascii=False), status, int(auto_allowed)),
    )
    n_scored = rescore(tag_id)
    # Gate was just retrained: new images that waited for it can now be evaluated.
    # Skip while indexing is running so unembedded images aren't passed by the watermark;
    # the index job evaluates them when it finishes.
    if not jobs.has_active("scan_index"):
        from . import auto_organize
        auto_organize.suggest_new_images(tag_id)
    return {
        "ok": True, "n_pos": n_pos, "n_neg": n_neg,
        "train_accuracy": train_acc, "cv_score": cv_score,
        "reliable": status == "ready", "n_scored": n_scored,
        "gate_status": status, "feature_schema": FEATURE_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "gate_threshold": threshold, "validation_precision": val_precision,
        "validation_recall": val_recall, "test_precision": test_precision,
        "test_recall": test_recall, "n_train": len(train_samples),
        "n_calibration": len(calibration_samples), "n_test": len(test_samples),
        "dino_mode": dino_key or "off", "auto_label_allowed": auto_allowed,
        "threshold_reason": threshold_result["reason"],
    }


def _legacy_score_semantic_vectors(tag_id: int, model_key: str,
                           matrix: np.ndarray) -> np.ndarray | None:
    """One canonical semantic tag scorer for both images and video frames.

    The classifier is used only when it was trained in the exact same model
    space. Dimension equality is insufficient because different CLIP models
    can share a dimension while representing unrelated feature spaces.
    Returned values are ranking scores, not cross-tag calibrated confidence.
    """
    tag = _get_tag(tag_id)
    if tag is None or tag["feature_space"] != "semantic" or matrix.size == 0:
        return None

    clf_row = db.query(
        "SELECT coef, intercept, model FROM classifiers WHERE tag_id=?", (tag_id,))
    clf_prob = None
    if clf_row and clf_row[0]["model"] == model_key:
        coef = np.frombuffer(clf_row[0]["coef"], dtype=np.float32)
        if coef.shape[0] == matrix.shape[1]:
            intercept = clf_row[0]["intercept"]
            clf_prob = 1.0 / (1.0 + np.exp(-(matrix @ coef + intercept)))

    zs = None
    prompts = _tag_prompts(tag)
    if prompts:
        try:
            sims = None
            for p in prompts:
                text_vec = search_context.embed_text(model_key, p)
                s = matrix @ text_vec
                sims = s if sims is None else np.maximum(sims, s)
            # max-then-percentile: take each image's best-matching sentence
            # BEFORE ranking against the library, not the other way round —
            # ranking each sentence separately and then combining would mix
            # incomparable per-sentence distributions (legacy/docs/PLAN-LABELING-V3.md §V3-1).
            zs = util.percentile_rank(sims)
        except Exception:
            zs = None

    if clf_prob is None and zs is None:
        return None
    if clf_prob is None:
        blended = zs
    elif zs is None:
        blended = clf_prob
    else:
        w = min(1.0, _label_count(tag_id) / FULL_TRUST_LABELS)
        blended = w * clf_prob + (1 - w) * zs

    return np.asarray(blended, dtype=np.float64)


def _zero_shot_scores(tag, model_key: str, matrix: np.ndarray) -> np.ndarray | None:
    prompts = _tag_prompts(tag)
    if not prompts:
        return None
    try:
        similarities = None
        for prompt in prompts:
            text_vector = search_context.embed_text(model_key, prompt)
            current = matrix @ text_vector
            similarities = current if similarities is None else np.maximum(similarities, current)
        return np.asarray(util.percentile_rank(similarities), dtype=np.float64)
    except Exception:
        return None


def score_semantic_vectors(tag_id: int, model_key: str, matrix: np.ndarray,
                           entity_ids=None, frame_ts=None) -> np.ndarray | None:
    """Score images/frames with a scalar gate, or zero-shot while untrained.

    A legacy raw-embedding coefficient is intentionally never consulted.  A
    gate trained in a different CLIP or DINO space is treated as stale and the
    zero-shot signal remains the safe temporary candidate signal.
    """
    tag = _get_tag(tag_id)
    if tag is None or tag["feature_space"] != "semantic" or matrix.size == 0:
        return None
    gate = _gate_probabilities(tag_id, model_key, matrix, entity_ids, frame_ts)
    if gate is not None:
        return gate
    return _zero_shot_scores(tag, model_key, matrix)


def rescore(tag_id: int) -> int:
    """Rebuild derived scores from the current gate or zero-shot fallback."""
    tag = _get_tag(tag_id)
    if tag is None:
        return 0
    if tag["feature_space"] != "semantic":
        return 0
    model_key = models.primary_model()
    ids, matrix = embedding_matrix(model_key)
    if not ids:
        db.execute("DELETE FROM scores WHERE tag_id=?", (tag_id,))
        return 0
    scores = score_semantic_vectors(tag_id, model_key, matrix, entity_ids=ids)
    if scores is None:
        db.execute("DELETE FROM scores WHERE tag_id=?", (tag_id,))
        return 0
    db.executemany(
        "INSERT OR REPLACE INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
        [(image_id, tag_id, float(score)) for image_id, score in zip(ids, scores)],
    )
    return len(ids)


def _legacy_rescore(tag_id: int) -> int:
    """Recompute and store the semantic tag's current-library ranking score."""
    tag = _get_tag(tag_id)
    if tag is None:
        return 0
    if tag["feature_space"] != "semantic":
        return 0
    model_key = models.primary_model()
    ids, matrix = embedding_matrix(model_key)
    if not ids:
        return 0
    blended = score_semantic_vectors(tag_id, model_key, matrix)
    if blended is None:
        db.execute("DELETE FROM scores WHERE tag_id=?", (tag_id,))
        return 0
    db.executemany(
        "INSERT OR REPLACE INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
        [(img_id, tag_id, float(s)) for img_id, s in zip(ids, blended)],
    )
    return len(ids)


def gate_info(tag_id: int) -> dict:
    """Return UI/API-safe gate state, including why auto-write is disabled."""
    active_dino = visual_model.active_key()
    total_indexed = db.query(
        "SELECT COUNT(*) c FROM images WHERE missing=0 AND indexed_at IS NOT NULL")[0]["c"]
    dino_indexed = db.query(
        "SELECT COUNT(*) c FROM embeddings WHERE model=?", (active_dino,))[0]["c"] \
        if active_dino else 0
    dino_coverage = dino_indexed / max(1, total_indexed) if active_dino else 0.0
    training_active = (jobs.has_active_for("retrain", "tag_id", tag_id)
                       or jobs.has_active("retrain_all_gates"))
    row = _gate_row(tag_id)
    if row is None:
        return {"gate_status": "training" if training_active else "untrained",
                "feature_schema": FEATURE_SCHEMA,
                "feature_names": list(FEATURE_NAMES),
                "gate_threshold": None, "validation_precision": None,
                "validation_recall": None, "test_precision": None,
                "test_recall": None, "n_train": 0, "n_calibration": 0,
                "n_test": 0, "dino_mode": active_dino or "off",
                "dino_available": bool(active_dino and dino_indexed),
                "dino_coverage": round(float(dino_coverage), 4),
                "auto_label_allowed": False, "feature_mode": "zero-shot",
                "reason": "training in progress" if training_active else "no gate has been trained"}
    usable = _gate_row_is_usable(row, models.primary_model())
    status = ("training" if training_active else
              (str(row["gate_status"] or "stale") if usable else "stale"))
    reason = None
    if training_active:
        reason = "training in progress"
    elif not usable:
        if row["feature_schema"] != FEATURE_SCHEMA:
            reason = "legacy classifier invalidated"
        elif row["model"] != models.primary_model():
            reason = "CLIP model changed; retraining required"
        elif row["dino_model_key"] != active_dino:
            reason = "DINO mode/model changed; retraining required"
        else:
            reason = "gate is not ready"
    elif status == "review_only":
        metadata = json.loads(row["metadata_json"] or "{}")
        reason = metadata.get("threshold_reason")
    return {
        "gate_status": status,
        "feature_schema": row["feature_schema"] or FEATURE_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "gate_threshold": row["gate_threshold"] if usable else None,
        "validation_precision": row["validation_precision"] if usable else None,
        "validation_recall": row["validation_recall"] if usable else None,
        "test_precision": row["test_precision"] if usable else None,
        "test_recall": row["test_recall"] if usable else None,
        "n_train": row["n_train"] or 0,
        "n_calibration": row["n_calibration"] or 0,
        "n_test": row["n_test"] or 0,
        "dino_mode": row["dino_model_key"] or "off",
        "dino_available": bool(active_dino and dino_indexed),
        "dino_coverage": round(float(dino_coverage), 4),
        "auto_label_allowed": bool(usable and row["auto_label_allowed"]),
        "feature_mode": ("clip+dino" if row["dino_model_key"] else "clip")
                        if usable else "zero-shot",
        "reason": reason,
    }


def gate_threshold(tag_id: int, *, info: dict | None = None) -> float | None:
    info = gate_info(tag_id) if info is None else info
    return info["gate_threshold"] if info["gate_status"] in ("ready", "review_only") else None


def gate_explanation(tag_id: int, score: float, *, info: dict | None = None) -> dict:
    info = gate_info(tag_id) if info is None else info
    threshold = info["gate_threshold"]
    if threshold is None:
        band = "high" if score >= 0.999 else ("low" if score < 0.2 else "soft")
    else:
        band = "high" if score >= threshold else ("soft" if score >= 0.2 else "low")
    return {"gate_score": round(float(score), 4),
            "gate_threshold": round(float(threshold), 4) if threshold is not None else None,
            "gate_band": band, "gate_status": info["gate_status"],
            "feature_mode": info["feature_mode"],
            "auto_label_allowed": info["auto_label_allowed"],
            "gate_reason": info["reason"]}


def mark_gates_stale(reason: str = "feature source changed") -> int:
    """Invalidate gate/scores while preserving all label evidence."""
    rows = db.query("SELECT tag_id, metadata_json FROM classifiers WHERE feature_schema=?",
                    (FEATURE_SCHEMA,))
    if not rows:
        return 0
    with db.transaction():
        for row in rows:
            try:
                metadata = json.loads(row["metadata_json"] or "{}")
            except Exception:
                metadata = {}
            metadata["stale_reason"] = reason
            db.execute(
                "UPDATE classifiers SET gate_status='stale', auto_label_allowed=0, "
                "metadata_json=? WHERE tag_id=?",
                (json.dumps(metadata, ensure_ascii=False), row["tag_id"]))
            db.execute("DELETE FROM scores WHERE tag_id=?", (row["tag_id"],))
    return len(rows)


def rescore_all(context: jobs.JobContext | None = None) -> None:
    """Refresh scores for every tag (used after indexing new images)."""
    for r in db.query("SELECT id FROM tags"):
        if context is not None:
            context.checkpoint()
        rescore(r["id"])


def retrain_all_semantic_tags(progress_cb=None,
                              context: jobs.JobContext | None = None) -> None:
    """Retrain every binary/semantic tag against the current primary
    embedding space. Needed after switching primary models: a stored
    classifier's coefficients are tied to the dimension of whatever space
    it was trained in, so simply rescoring isn't enough — each tag needs a
    fresh fit against the new space (falling back to a zero-shot-only
    rescore for tags that don't yet have enough labels to retrain)."""
    rows = db.query("SELECT id FROM tags WHERE feature_space='semantic' AND kind='binary'")
    for i, r in enumerate(rows):
        if context is not None:
            context.checkpoint()
        result = train(r["id"])
        if not result.get("ok"):
            if context is not None:
                context.checkpoint()
            rescore(r["id"])
        if progress_cb:
            progress_cb({"total": len(rows), "done": i + 1})


def retrain_all_gates(progress_cb=None,
                      context: jobs.JobContext | None = None) -> None:
    """Retrain all semantic binary gates from the preserved label sources."""
    retrain_all_semantic_tags(progress_cb, context=context)


def run_switch_primary_job(context: jobs.JobContext) -> None:
    from . import models as _models
    from . import search as _search

    # Changing the primary model invalidates every downstream score.  Check
    # before the setting write so a shutdown/cancel leaves the queued job
    # untouched and the runner can retry it safely.
    context.checkpoint()
    _models.set_primary_model(context.payload["model"])
    _search.invalidate_embedding_cache()
    mark_gates_stale("CLIP primary model changed")
    from . import collection_recommender

    # Invalidate collection recommendations before entering the interruptible
    # per-tag retraining phase.  There must be no checkpoint between changing
    # the primary setting and invalidating its downstream products: a typed
    # shutdown at that boundary must still leave old collection results stale.
    collection_recommender.mark_all_stale()
    retrain_all_semantic_tags(
        progress_cb=context.report_progress, context=context)


def run_retrain_job(context: jobs.JobContext) -> None:
    context.checkpoint()
    result = train(context.payload["tag_id"])
    context.report_progress({"result": result})


def run_retrain_all_gates_job(context: jobs.JobContext) -> None:
    context.checkpoint()
    reason = context.payload.get("reason", "feature source changed")
    context.report_progress({"phase": "retrain_gates", "reason": reason, "done": 0})
    mark_gates_stale(reason)
    retrain_all_gates(progress_cb=context.report_progress, context=context)


def run_rescore_all_job(context: jobs.JobContext) -> None:
    context.checkpoint()
    rescore_all(context=context)
    context.report_progress({"done": True})


# Frame-stack folding: candidate frames from the same video that are adjacent in time
# and highly similar are collapsed into a stack in the UI.
STACK_COS = 0.90
STACK_MAX_GAP_SEC = 30.0


def _diversify(cands: list[dict], k: int, per_cluster: int = 2,
               cluster_cos: float = 0.9, dedup_cos: float = 0.97) -> list[dict]:
    """Greedy selection that caps how many near-identical candidates (burst
    shots, near-still frames) appear in one labeling batch. Each candidate is
    a dict with a "vec" (L2-normalized). Image-only input behaves exactly as
    the original image-id version did."""
    selected: list[dict] = []
    rep_vecs: list[np.ndarray] = []
    rep_counts: list[int] = []
    for c in cands:
        v = c["vec"]
        if rep_vecs:
            sims = np.stack(rep_vecs) @ v
            best = int(np.argmax(sims))
            if sims[best] >= dedup_cos:
                continue
            if sims[best] >= cluster_cos:
                if rep_counts[best] >= per_cluster:
                    continue
                rep_counts[best] += 1
                selected.append(c)
                if len(selected) >= k:
                    break
                continue
        rep_vecs.append(v)
        rep_counts.append(1)
        selected.append(c)
        if len(selected) >= k:
            break
    return selected


def _positive_matrix(tag_id: int, model: str) -> np.ndarray | None:
    """All positive-example vectors for a tag (image + frame labels), used as
    the exemplar-similarity prior (PLAN §5.1-1): the user's Chinese tag names
    often defeat CLIP zero-shot, but 1-2 hand-picked positives immediately
    give a usable similarity signal for mining more positives."""
    vecs = [np.frombuffer(r["vector"], dtype=np.float32) for r in db.query(
        """SELECT e.vector FROM labels l
           JOIN embeddings e ON e.image_id = l.image_id AND e.model = ?
           WHERE l.tag_id = ? AND l.value = 1""", (model, tag_id))]
    vecs += [np.frombuffer(r["vector"], dtype=np.float32) for r in db.query(
        """SELECT vf.vector FROM frame_labels fl
           JOIN video_frames vf ON vf.video_id = fl.video_id
             AND vf.ts = fl.ts AND vf.model = ?
           WHERE fl.tag_id = ? AND fl.value = 1""", (model, tag_id))]
    return np.vstack(vecs) if vecs else None


def _frame_candidates(tag_id: int, model: str) -> list[dict]:
    """Unlabeled video frames as queue candidates, pre-folded into stacks
    (PLAN §5.1-2/3). Folding happens BEFORE _diversify on purpose: diversify's
    cluster cap would otherwise discard the very frames a stack exists to
    batch-label. Per-frame scores reuse the same classifier/zero-shot path the
    video search filter uses."""
    from . import search as search_mod
    from . import video as video_mod
    if not video_mod.is_enabled():
        return []
    vids, ts_arr, fmatrix = search_mod.video_frame_matrix(model)
    if not len(vids):
        return []
    already = {(r["video_id"], r["ts"]) for r in db.query(
        "SELECT video_id, ts FROM frame_labels WHERE tag_id=?", (tag_id,))}
    entries = [(int(vids[i]), float(ts_arr[i]), i) for i in range(len(vids))
               if (int(vids[i]), float(ts_arr[i])) not in already]
    if not entries:
        return []
    try:
        fscores = search_mod._video_frame_tag_scores(
            model, fmatrix, tag_id, vids=vids, ts=ts_arr)
    except Exception:
        fscores = np.zeros(len(vids))
    names = {r["id"]: util.basename(r["path"])
             for r in db.query("SELECT id, path FROM videos")}

    # entries are (video_id, ts)-ordered (video_frame_matrix ORDER BY) —
    # fold runs of same-video, adjacent-in-time, high-similarity frames.
    groups: list[list[tuple[int, float, int]]] = []
    for e in entries:
        prev = groups[-1][-1] if groups and groups[-1] else None
        if (prev is not None and e[0] == prev[0]
                and e[1] - prev[1] <= STACK_MAX_GAP_SEC
                and float(fmatrix[e[2]] @ fmatrix[prev[2]]) >= STACK_COS):
            groups[-1].append(e)
        else:
            groups.append([e])

    out = []
    for g in groups:
        vid, rep_ts, rep_i = max(g, key=lambda x: float(fscores[x[2]]))
        s = float(fscores[rep_i])
        base = {"video_id": vid, "name": names.get(vid, ""), "score": round(s, 4),
                "thumb_url": f"/api/video-thumb/{vid}/{round(rep_ts * 1000)}"}
        if len(g) == 1:
            item = {"type": "frame", "ts": rep_ts, **base}
        else:
            item = {"type": "frame_stack", "rep_ts": rep_ts,
                    "ts_list": [x[1] for x in g], "count": len(g), **base}
        out.append({"vec": fmatrix[rep_i], "score": s, "mtime": 0.0, "item": item})
    return out


# legacy/docs/PLAN-LABELING-V3.md §V3-2: cold-start band for the interleave below.
UNCERTAIN_LO, UNCERTAIN_HI = 0.4, 0.6
HIGH_PER_UNCERTAIN = 2   # 2 high-band picks per 1 uncertain-band pick


def _interleave_cold_start(cands: list[dict], effs: list[float]) -> list[dict]:
    """Early-phase ordering (legacy/docs/PLAN-LABELING-V3.md §V3-2): 2 highest-eff
    candidates, then 1 randomly drawn from the "uncertain" band
    (eff in [0.4, 0.6]), repeating — collects positives fast (like the old
    pure eff-descending order) while still seeding a few hard negatives, so
    a brand-new tag's queue isn't 100% one-sided. Falls back to plain
    eff-descending when the uncertain band is empty (small library / scores
    all clustered) — this is also why every existing labeling_queue test
    (orthogonal synthetic vectors never land inside [0.4, 0.6]) keeps
    passing unchanged."""
    order_by_eff = sorted(range(len(cands)), key=lambda i: -effs[i])
    uncertain_set = {i for i in order_by_eff if UNCERTAIN_LO <= effs[i] <= UNCERTAIN_HI}
    if not uncertain_set:
        return [cands[i] for i in order_by_eff]
    uncertain_pool = [i for i in order_by_eff if i in uncertain_set]
    random.Random().shuffle(uncertain_pool)
    high_pool = [i for i in order_by_eff if i not in uncertain_set]

    result: list[int] = []
    hi = un = 0
    while hi < len(high_pool) or un < len(uncertain_pool):
        for _ in range(HIGH_PER_UNCERTAIN):
            if hi < len(high_pool):
                result.append(high_pool[hi])
                hi += 1
        if un < len(uncertain_pool):
            result.append(uncertain_pool[un])
            un += 1
    return [cands[i] for i in result]


# Three ranking strategies for labeling_queue, exposed as `mode`:
#   recent    — no signal yet (no scores, positive prior, or frame candidates); sort by file mtime
#   likely    — cold start (< 10 labels); surface most-likely hits to gather positives quickly
#   uncertain — uncertainty-first active learning
# The frontend displays this in the labeling page header, so these values are part of the API contract.
QUEUE_MODE_RECENT = "recent"
QUEUE_MODE_LIKELY = "likely"
QUEUE_MODE_UNCERTAIN = "uncertain"


def _labeling_queue(tag_id: int, limit: int = 30) -> tuple[list[dict], str]:
    """Core implementation returning (items, mode).

    Split out because ``labeling_queue()`` returning a plain list is an existing
    contract relied upon by callers and tests; callers that also need the mode
    should not force legacy callers to unwrap a dict.
    """
    primary = models.primary_model()
    ids, matrix = embedding_matrix()
    index = {img: i for i, img in enumerate(ids)}
    labeled = {r["image_id"] for r in db.query(
        "SELECT image_id FROM labels WHERE tag_id=?", (tag_id,))}
    scores = {r["image_id"]: r["score"] for r in db.query(
        "SELECT image_id, score FROM scores WHERE tag_id=?", (tag_id,))}
    n_labels = _label_count(tag_id)
    tag = _get_tag(tag_id)

    rows = db.query(
        "SELECT id, path, mtime FROM images WHERE missing=0 AND indexed_at IS NOT NULL")
    img_rows = [r for r in rows if r["id"] not in labeled and r["id"] in index]

    cands = [{
        "vec": matrix[index[r["id"]]],
        "score": scores.get(r["id"]),
        "mtime": r["mtime"] or 0.0,
        "item": {"type": "image", "id": r["id"], "score": scores.get(r["id"]),
                 "name": util.basename(r["path"])},
    } for r in img_rows]

    if tag is not None and tag["feature_space"] == "semantic":
        cands += _frame_candidates(tag_id, primary)

    # Exemplar-similarity prior — early phase only: uncertainty sampling has
    # its own logic, and similarity-to-positives is a positive-mining signal,
    # not an uncertainty one. No positives → no prior → behavior unchanged.
    prior: dict[int, float] = {}
    if n_labels < 10 and cands and tag is not None and tag["feature_space"] == "semantic":
        P = _positive_matrix(tag_id, primary)
        if P is not None and P.shape[1] == cands[0]["vec"].shape[0]:
            sims = (np.stack([c["vec"] for c in cands]) @ P.T).max(axis=1)
            pr = util.percentile_rank(sims)
            prior = {i: float(p) for i, p in enumerate(pr)}

    def eff(i: int, c: dict) -> float:
        s = c["score"] if c["score"] is not None else 0.0
        return max(s, prior.get(i, 0.0))

    has_signal = bool(scores) or bool(prior) or any(
        c["item"]["type"] != "image" for c in cands)
    if has_signal:
        if n_labels < 10:
            mode = QUEUE_MODE_LIKELY
            effs = [eff(i, c) for i, c in enumerate(cands)]
            sorted_cands = _interleave_cold_start(cands, effs)
        else:
            mode = QUEUE_MODE_UNCERTAIN
            sorted_cands = sorted(cands, key=lambda c: abs(
                (c["score"] if c["score"] is not None else 0.5) - 0.5))
    else:
        mode = QUEUE_MODE_RECENT
        sorted_cands = sorted(cands, key=lambda c: -c["mtime"])

    pool = sorted_cands[: max(limit * 6, 120)]
    picked = _diversify(pool, k=limit)
    return [c["item"] for c in picked], mode


def labeling_queue(tag_id: int, limit: int = 30) -> list[dict]:
    """Candidates to review next, prioritized and diversified (PLAN §5.1).
    Early on (few labels) it surfaces the most-likely matches — boosted by
    similarity to existing positive examples — so positives can be collected
    fast; once enough labels exist it switches to uncertainty-first active
    learning. Semantic tags also mix in unlabeled video frames, pre-folded
    into stacks of near-identical neighbors for one-click batch labeling."""
    return _labeling_queue(tag_id, limit)[0]


def labeling_queue_with_mode(tag_id: int, limit: int = 30) -> dict:
    """``labeling_queue()`` plus which ranking strategy is currently active.

    The queue silently switches strategies across three label-count phases; exposing
    the mode explains why obvious hits give way to ambiguous items.
    """
    items, mode = _labeling_queue(tag_id, limit)
    return {"items": items, "mode": mode}


def seed_candidates(tag_id: int, limit: int = 48) -> dict:
    """Text-seeded initialization for a brand-new tag: rank the whole
    library by raw prompt similarity (no trained gate — there isn't one yet)
    so the user can bulk yes/no/skip a first batch of positives/negatives in
    one grid instead of labeling one-by-one from the usual queue.

    Deliberately a *fresh* ranking rather than reusing score_semantic_vectors:
    that function prefers a trained classifier once one exists, but seeding
    only makes sense before any labels exist, and even a same-tag re-seed
    should stay purely prompt-driven so it doesn't just echo the classifier's
    own current blind spots back at the user.
    """
    tag = _get_tag(tag_id)
    if tag is None:
        raise ValueError("tag not found")
    if tag["feature_space"] != "semantic" or tag["kind"] != "binary":
        raise ValueError("seed_candidates only supports semantic binary tags")

    primary = models.primary_model()
    prompts = _tag_prompts(tag)
    warning = prompt_language_warning(tag)
    ids, matrix = embedding_matrix(primary)
    if matrix.size == 0 or not ids or not prompts:
        return {"items": [], "model": primary, "prompts": prompts, "prompt_warning": warning}

    sims = None
    for p in prompts:
        text_vec = models.embed_text(primary, p)
        s = matrix @ text_vec
        sims = s if sims is None else np.maximum(sims, s)

    labeled = {r["image_id"] for r in db.query(
        "SELECT image_id FROM labels WHERE tag_id=?", (tag_id,))}
    eligible_rows = db.query(
        "SELECT id, path FROM images WHERE missing=0 AND indexed_at IS NOT NULL")
    name_by_id = {r["id"]: util.basename(r["path"])
                  for r in eligible_rows}

    cands = [{"vec": matrix[i], "sim": float(sims[i]), "image_id": img_id}
             for i, img_id in enumerate(ids)
             if img_id in name_by_id and img_id not in labeled]
    cands.sort(key=lambda c: -c["sim"])

    pool = cands[: limit * 4]
    picked = _diversify(pool, k=limit)
    items = [{"image_id": c["image_id"], "name": name_by_id[c["image_id"]],
              "similarity": round(c["sim"], 4)} for c in picked]
    return {"items": items, "model": primary, "prompts": prompts, "prompt_warning": warning}


def tags_quality(tag_id: int | None = None) -> list[dict]:
    """Read-only per-tag health overview for the organize/tags quality panel."""
    out = []
    tag_rows = (db.query("SELECT * FROM tags WHERE kind='binary' AND id=?", (tag_id,))
                if tag_id is not None else
                db.query("SELECT * FROM tags WHERE kind='binary' ORDER BY name"))
    for t in tag_rows:
        clf = db.query("SELECT * FROM classifiers WHERE tag_id=?", (t["id"],))
        c = clf[0] if clf else None
        if c:
            n_pos, n_neg = c["n_pos"], c["n_neg"]
        else:
            counts = {r["value"]: r["n"] for r in db.query(
                "SELECT value, COUNT(*) n FROM labels WHERE tag_id=? GROUP BY value",
                (t["id"],))}
            n_pos, n_neg = counts.get(1, 0), counts.get(-1, 0)
            frame_counts = {r["value"]: r["n"] for r in db.query(
                "SELECT value, COUNT(*) n FROM frame_labels WHERE tag_id=? GROUP BY value",
                (t["id"],))}
            n_pos += frame_counts.get(1, 0)
            n_neg += frame_counts.get(-1, 0)
        gate = gate_info(t["id"])
        buckets = {"high": 0, "mid": 0, "low": 0}
        for r in db.query("SELECT score FROM scores WHERE tag_id=?", (t["id"],)):
            s = r["score"]
            if s is None:
                continue
            if s >= 0.7:
                buckets["high"] += 1
            elif s <= 0.3:
                buckets["low"] += 1
            else:
                buckets["mid"] += 1
        raw_neg = db.query(
            "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value=-1", (t["id"],))[0]["c"]
        excl_neg = db.query(
            """SELECT COUNT(*) c FROM labels l JOIN label_events le
                 ON le.id = (SELECT id FROM label_events
                             WHERE image_id=l.image_id AND tag_id=l.tag_id
                             ORDER BY id DESC LIMIT 1)
               WHERE l.tag_id=? AND l.value=-1 AND le.source='exclusive'""",
            (t["id"],))[0]["c"]
        review_count = db.query(
            "SELECT COUNT(*) c FROM review_queue WHERE tag_id=?", (t["id"],))[0]["c"]
        out.append({
            "id": t["id"], "name": t["name"], "group_name": t["group_name"],
            "feature_space": t["feature_space"],
            "n_pos": n_pos, "n_neg": n_neg,
            "trained_at": c["trained_at"] if c else None,
            "cv_score": c["cv_score"] if c else None,
            "reliable": bool(gate["auto_label_allowed"]),
            "score_buckets": buckets,
            "exclusive_neg_ratio": round(excl_neg / raw_neg, 3) if raw_neg else None,
            "auto_hi": t["auto_hi"], "auto_lo": t["auto_lo"],
            "review_queue_count": review_count,
            "n_uncertain": db.query(
                "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value=0", (t["id"],))[0]["c"]
                + db.query(
                    "SELECT COUNT(*) c FROM frame_labels WHERE tag_id=? AND value=0",
                    (t["id"],))[0]["c"],
            "gate_status": gate["gate_status"],
            "feature_schema": gate["feature_schema"],
            "feature_names": gate["feature_names"],
            "gate_threshold": gate["gate_threshold"],
            "validation_precision": gate["validation_precision"],
            "validation_recall": gate["validation_recall"],
            "test_precision": gate["test_precision"],
            "test_recall": gate["test_recall"],
            "n_train": gate["n_train"],
            "n_calibration": gate["n_calibration"],
            "n_test": gate["n_test"],
            "dino_mode": gate["dino_mode"],
            "dino_available": gate["dino_available"],
            "dino_coverage": gate["dino_coverage"],
            "auto_label_allowed": gate["auto_label_allowed"],
            "gate_reason": gate["reason"],
        })
    return out
