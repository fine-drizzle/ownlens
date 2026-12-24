"""Low-dimensional precision gates shared by image and video-frame tags.

The retrieval models remain responsible for recall.  This module only turns a
small, deliberately fixed set of scalar similarities into a calibrated
per-tag probability.  Keeping the feature construction here makes it possible
for images and semantic video frames to use exactly the same gate without
copying either the CLIP or DINO logic into the search path.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


FEATURE_SCHEMA = "scalar-gate-v2"
FEATURE_NAMES = (
    "clip_prompt_score",
    "clip_positive_similarity",
    "clip_negative_similarity",
    "clip_positive_negative_margin",
    "dino_positive_similarity",
    "dino_negative_similarity",
    "dino_positive_negative_margin",
    "dino_available",
)
TOP_K = 3
TARGET_PRECISION = 0.90
MIN_CALIBRATION_POSITIVE_PREDICTIONS = 3
MIN_AUTO_POSITIVE_GROUPS = 25
FRAME_WEIGHT_CAP_PER_VIDEO = 8.0
HUMAN_SOURCES = frozenset({
    "manual", "detail", "batch", "seed", "review", "suggestion", "migrated",
    "group", "video_all", "player",
})

# Existing frame labels have a deliberate-attention source called ``player``.
# It is kept as a small compatibility extension; the new gate sources called
# out in the product contract use the values below exactly.
SOURCE_WEIGHTS = {
    "manual": 1.0,
    "detail": 1.0,
    "batch": 1.0,
    "review": 1.0,
    "migrated": 1.0,
    "group": 1.0,
    "video_all": 1.0,
    "player": 2.0,
    "exclusive": 0.5,
    "auto": 0.25,
}


@dataclass(slots=True)
class GateSample:
    """One current labelled training instance.

    ``dino_vector`` is intentionally optional.  A missing vector is different
    from an all-zero embedding: it produces neutral DINO similarities and a
    zero ``dino_available`` feature while keeping the feature dimension fixed.
    """

    key: str
    kind: str
    entity_id: int
    ts: float | None
    value: int
    source: str
    clip_vector: np.ndarray
    dino_vector: np.ndarray | None
    group_key: str

    @property
    def weight(self) -> float:
        return float(SOURCE_WEIGHTS.get(self.source, 1.0))


def source_weight(source: str | None) -> float:
    return float(SOURCE_WEIGHTS.get(source or "manual", 1.0))


def training_weights(samples: list[GateSample]) -> np.ndarray:
    """Bound correlated evidence while preserving relative source weights."""
    totals: dict[str, float] = {}
    for sample in samples:
        totals[sample.group_key] = totals.get(sample.group_key, 0.0) + sample.weight
    return np.asarray([
        s.weight * min(1.0, (FRAME_WEIGHT_CAP_PER_VIDEO if s.kind == "frame" else 1.0)
                       / totals[s.group_key]) for s in samples
    ], dtype=np.float64)


def precision_evidence(y_true, probabilities, threshold, group_keys=None,
                       target_precision: float = TARGET_PRECISION) -> dict:
    """One selected video/duplicate group counts once; any wrong hit is a failure.

    The Wilson lower bound uses a one-sided 95% interval. This is evidence
    about the fixed threshold, not a calibrated probability for each item.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    groups = list(group_keys) if group_keys is not None else list(range(len(y)))
    if len(groups) != len(y) or len(p) != len(y):
        raise ValueError("evidence arrays must have matching lengths")
    outcomes: dict[object, bool] = {}
    if threshold is not None:
        for value, score, group in zip(y, p, groups):
            if np.isfinite(score) and score >= threshold:
                outcomes[group] = outcomes.get(group, True) and value == 1
    n = len(outcomes)
    precision = float(sum(outcomes.values()) / n) if n else None
    lower = 0.0
    if n:
        z = 1.6448536269514722
        denom = 1.0 + z * z / n
        lower = (precision + z * z / (2 * n)
                 - z * np.sqrt(precision * (1 - precision) / n + z * z / (4 * n * n))) / denom
    allowed = bool(n >= MIN_AUTO_POSITIVE_GROUPS and lower >= target_precision)
    return {"precision": precision, "lower_bound": float(lower),
            "n_groups": n, "allowed": allowed}


def cosine_to_unit_interval(value: np.ndarray | float) -> np.ndarray | float:
    """Map a cosine value to a stable [0, 1] interval."""
    mapped = np.clip((np.asarray(value, dtype=np.float64) + 1.0) / 2.0, 0.0, 1.0)
    return float(mapped) if mapped.ndim == 0 else mapped


def _unit(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if arr.size == 0 or norm <= 1e-12 or not np.isfinite(norm):
        return None
    return arr / norm


def _vector_rows(vectors, n: int) -> list[np.ndarray | None]:
    if vectors is None:
        return [None] * n
    if isinstance(vectors, np.ndarray):
        arr = np.asarray(vectors)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError("embedding matrix must be one- or two-dimensional")
        if arr.shape[0] != n:
            raise ValueError("embedding matrix row count does not match samples")
        return [arr[i] for i in range(n)]
    rows = list(vectors)
    if len(rows) != n:
        raise ValueError("embedding row count does not match samples")
    return rows


def _prototype_rows(prototypes) -> list[np.ndarray]:
    if prototypes is None:
        return []
    if isinstance(prototypes, np.ndarray):
        arr = np.asarray(prototypes)
        if arr.size == 0:
            return []
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return [row for row in arr]
    return [row for row in prototypes if row is not None]


def _topk_similarity(vector: np.ndarray | None, prototypes, k: int = TOP_K) -> float:
    vec = _unit(vector)
    proto_rows = [_unit(row) for row in _prototype_rows(prototypes)]
    proto_rows = [row for row in proto_rows if row is not None]
    if vec is None or not proto_rows:
        return 0.5
    compatible = [row for row in proto_rows if row.shape == vec.shape]
    if not compatible:
        return 0.5
    sims = cosine_to_unit_interval(np.asarray(compatible) @ vec)
    top = np.sort(np.asarray(sims, dtype=np.float64))[-min(k, len(sims)):]
    return float(np.mean(top))


def _unit_matrix(prototypes, expected_dim: int) -> np.ndarray | None:
    if expected_dim <= 0:
        return None
    rows = [_unit(row) for row in _prototype_rows(prototypes)]
    compatible = [row for row in rows if row is not None and row.shape == (expected_dim,)]
    if not compatible:
        return None
    return np.ascontiguousarray(np.vstack(compatible), dtype=np.float32)


def _batch_topk_similarity(unit_rows: np.ndarray, valid_mask: np.ndarray,
                           proto_matrix: np.ndarray | None, k: int = TOP_K) -> np.ndarray:
    out = np.full(len(unit_rows), 0.5, dtype=np.float64)
    if proto_matrix is None or proto_matrix.shape[0] == 0 or not valid_mask.any():
        return out
    all_valid = bool(valid_mask.all())
    rows = unit_rows if all_valid else unit_rows[valid_mask]
    raw = rows @ proto_matrix.T
    m = raw.shape[1]
    kk = min(k, m)
    top = raw if kk == m else np.partition(raw, m - kk, axis=1)[:, m - kk:]
    vals = cosine_to_unit_interval(top).mean(axis=1)
    if all_valid:
        return vals
    out[valid_mask] = vals
    return out


def build_scalar_features(
    clip_vectors,
    prompt_embeddings=None,
    clip_positive_prototypes=None,
    clip_negative_prototypes=None,
    dino_vectors=None,
    dino_positive_prototypes=None,
    dino_negative_prototypes=None,
    dino_available=None,
) -> np.ndarray:
    """Build the fixed eight-column gate feature matrix.

    Prototypes are supplied by the caller and should contain training-split
    examples only.  ``None`` or fewer than three prototypes naturally uses
    all available prototypes; no padding changes the feature dimension.
    """
    clip = np.asarray(clip_vectors, dtype=np.float32)
    if clip.ndim == 1:
        clip = clip.reshape(1, -1)
    if clip.ndim != 2:
        raise ValueError("clip_vectors must be one- or two-dimensional")
    n, dim = clip.shape

    if isinstance(dino_vectors, np.ndarray) and dino_vectors.dtype != object:
        dino_arr = np.asarray(dino_vectors, dtype=np.float32)
        if dino_arr.ndim == 1:
            dino_arr = dino_arr.reshape(1, -1)
        if dino_arr.ndim != 2:
            raise ValueError("embedding matrix must be one- or two-dimensional")
        if dino_arr.shape[0] != n:
            raise ValueError("embedding matrix row count does not match samples")
        dino_dim = dino_arr.shape[1]
        dino_norms = (np.linalg.norm(dino_arr, axis=1)
                      if (n and dino_dim > 0) else np.zeros(n, dtype=np.float32))
        dino_valid = (dino_dim > 0) & np.isfinite(dino_norms) & (dino_norms > 1e-12)
        if dino_available is None:
            available = dino_valid.astype(np.float64)
        else:
            available = np.asarray(dino_available, dtype=np.float64).reshape(-1)
            if len(available) != n:
                raise ValueError("dino_available row count does not match samples")
            available = np.where(available > 0, 1.0, 0.0)
        if n == 0:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
        active = (available > 0) & dino_valid
        dino_unit = np.zeros_like(dino_arr, dtype=np.float32)
        if active.any():
            dino_unit[active] = dino_arr[active] / dino_norms[active, None]
        dino_pos = _batch_topk_similarity(
            dino_unit, active, _unit_matrix(dino_positive_prototypes, dino_dim))
        dino_neg = _batch_topk_similarity(
            dino_unit, active, _unit_matrix(dino_negative_prototypes, dino_dim))
    else:
        dino_rows = _vector_rows(dino_vectors, n)
        unit_rows = [_unit(row) for row in dino_rows]
        if dino_available is None:
            available = np.asarray([row is not None for row in unit_rows], dtype=np.float64)
        else:
            available = np.asarray(dino_available, dtype=np.float64).reshape(-1)
            if len(available) != n:
                raise ValueError("dino_available row count does not match samples")
            available = np.where(available > 0, 1.0, 0.0)
        if n == 0:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
        dino_pos = np.full(n, 0.5, dtype=np.float64)
        dino_neg = np.full(n, 0.5, dtype=np.float64)
        by_dim: dict[int, list[int]] = {}
        for i, unit_row in enumerate(unit_rows):
            if available[i] > 0 and unit_row is not None:
                by_dim.setdefault(unit_row.shape[0], []).append(i)
        for d_dim, idxs in by_dim.items():
            sub_unit = np.vstack([unit_rows[i] for i in idxs]).astype(np.float32, copy=False)
            sub_valid = np.ones(len(idxs), dtype=bool)
            dino_pos[idxs] = _batch_topk_similarity(
                sub_unit, sub_valid, _unit_matrix(dino_positive_prototypes, d_dim))
            dino_neg[idxs] = _batch_topk_similarity(
                sub_unit, sub_valid, _unit_matrix(dino_negative_prototypes, d_dim))

    clip_norms = np.linalg.norm(clip, axis=1) if dim > 0 else np.zeros(n, dtype=np.float32)
    clip_valid = (dim > 0) & np.isfinite(clip_norms) & (clip_norms > 1e-12)
    clip_unit = np.zeros_like(clip, dtype=np.float32)
    if clip_valid.any():
        clip_unit[clip_valid] = clip[clip_valid] / clip_norms[clip_valid, None]

    prompt_mat = _unit_matrix(prompt_embeddings, dim)
    prompt_score = np.full(n, 0.5, dtype=np.float64)
    if prompt_mat is not None and clip_valid.any():
        all_clip_valid = bool(clip_valid.all())
        rows = clip_unit if all_clip_valid else clip_unit[clip_valid]
        prompt_max = cosine_to_unit_interval((rows @ prompt_mat.T).max(axis=1))
        if all_clip_valid:
            prompt_score = prompt_max
        else:
            prompt_score[clip_valid] = prompt_max

    clip_pos = _batch_topk_similarity(
        clip_unit, clip_valid, _unit_matrix(clip_positive_prototypes, dim))
    clip_neg = _batch_topk_similarity(
        clip_unit, clip_valid, _unit_matrix(clip_negative_prototypes, dim))

    out = np.empty((n, len(FEATURE_NAMES)), dtype=np.float64)
    out[:, 0] = prompt_score
    out[:, 1] = clip_pos
    out[:, 2] = clip_neg
    out[:, 3] = clip_pos - clip_neg
    out[:, 4] = dino_pos
    out[:, 5] = dino_neg
    out[:, 6] = np.where(available > 0, dino_pos - dino_neg, 0.0)
    out[:, 7] = available
    return out


def fit_standardizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(FEATURE_NAMES):
        raise ValueError("unexpected gate feature shape")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(np.isfinite(std) & (std >= 1e-8), std, 1.0)
    return mean, std


def apply_standardizer(features: np.ndarray, mean, std) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64).reshape(-1)
    std_arr = np.asarray(std, dtype=np.float64).reshape(-1)
    if arr.ndim != 2 or arr.shape[1] != len(FEATURE_NAMES):
        raise ValueError("unexpected gate feature shape")
    if len(mean_arr) != len(FEATURE_NAMES) or len(std_arr) != len(FEATURE_NAMES):
        raise ValueError("unexpected gate standardizer shape")
    safe_std = np.where(np.abs(std_arr) >= 1e-8, std_arr, 1.0)
    return (arr - mean_arr) / safe_std


def sigmoid(decision: np.ndarray | float) -> np.ndarray | float:
    x = np.asarray(decision, dtype=np.float64)
    if x.ndim == 0:
        value = float(x)
        if value >= 0:
            return float(1.0 / (1.0 + np.exp(-value)))
        exp_value = float(np.exp(value))
        return float(exp_value / (1.0 + exp_value))
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return float(out) if out.ndim == 0 else out


def deterministic_split(tag_id: int, group_key: str) -> str:
    """Stable 60/20/20 assignment at group level."""
    digest = hashlib.sha256(f"gate:{tag_id}:{group_key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "calibration"
    return "test"


def binary_metrics(y_true, probabilities, threshold: float | None) -> tuple[float | None, float | None, int]:
    if threshold is None:
        return None, None, 0
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if len(y) == 0:
        return None, None, 0
    selected = p >= float(threshold)
    n_selected = int(selected.sum())
    if n_selected == 0:
        return 0.0, 0.0, 0
    true_positive = int(np.sum(selected & (y == 1)))
    actual_positive = int(np.sum(y == 1))
    precision = true_positive / n_selected
    recall = true_positive / actual_positive if actual_positive else 0.0
    return float(precision), float(recall), n_selected


def choose_calibration_threshold(
    y_calibration,
    probabilities,
    target_precision: float = TARGET_PRECISION,
    min_positive_predictions: int = MIN_CALIBRATION_POSITIVE_PREDICTIONS,
    group_keys=None,
) -> dict:
    """Keep a useful review threshold; require independent evidence for auto-write."""
    y = np.asarray(y_calibration, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    result = {
        "threshold": None,
        "precision": None,
        "recall": None,
        "n_predicted_positive": 0,
        "allowed": False,
        "reason": None,
    }
    if len(y) == 0:
        result["reason"] = "calibration_empty"
        return result
    if len(set(y.tolist())) < 2:
        result["reason"] = "calibration_missing_class"
        return result

    candidates = sorted(set(float(x) for x in p if np.isfinite(x)))
    candidates = sorted(set([0.0, *candidates, 1.0]))
    review_result = None
    for threshold in candidates:
        precision, recall, n_selected = binary_metrics(y, p, threshold)
        if n_selected >= min_positive_predictions and (precision or 0.0) >= target_precision:
            evidence = precision_evidence(y, p, threshold, group_keys, target_precision)
            current = dict(result, threshold=threshold, precision=precision, recall=recall,
                           n_predicted_positive=n_selected, allowed=evidence["allowed"],
                           evidence=evidence)
            if current["allowed"]:
                return current
            current["reason"] = ("insufficient_independent_evidence"
                                 if evidence["n_groups"] < MIN_AUTO_POSITIVE_GROUPS
                                 else "precision_confidence_not_met")
            if review_result is None:
                review_result = current
    if review_result is not None:
        return review_result
    result["reason"] = "precision_target_not_met"
    return result
