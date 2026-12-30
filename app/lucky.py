"""I'm Feeling Lucky: draw one page of blended recommendations.

Sources are deliberately diverse. User taste is spread across four optional
signals — collection members, positive labels (including frame labels), ratings,
and view history — whose CLIP vectors are weighted and clustered into interest
clusters forming the taste profile.

Collections and tags may exist purely for filing, so ``taste_sources`` controls
explicitly whether each is adopted. The first three require deliberate user
action; view history (``app/media_views.py``) is passive, noisy, and high-volume,
so its weight slides between ``VIEW_MIN_WEIGHT`` and ``VIEW_MAX_WEIGHT`` based
on repeat opens and dwell time.

Each page mixes three buckets:

  core    Top-ranked items near a cluster ("you will probably like this")
  expand  Mid-rank rim around the same cluster (related but not repetitive)
  random  Uniform draw across the library to preserve serendipity

Rank bands (percentiles) are used instead of fixed cosine thresholds because
cosine distributions drift across models and library sizes.

Read-only module: Lucky samples on demand rather than training a recommender
model (collection recommendations live in ``collection_recommender.py``).
"""
from __future__ import annotations

import threading

import numpy as np

from . import db, media_views, models, search, taste_sources, util, video_bookmarks
from .i18n import current_lang, tr

# Signal weights. Opted-in collections rank highest; views are passive opens
# (possibly just scrolling past) so they rank lowest.
SOURCE_WEIGHTS = {
    "collection": 1.0,
    "moment": 1.0,     # Moment bookmark: deliberate capture, same tier as collections, with exact timestamp
    "label": 0.85,
    "rating": 0.8,
}
SUPER_RATING_WEIGHT = 1.0        # rating=2 (super) matches collection weight
RECENT_VIEW_LIMIT = 200          # Consider only this many recently opened media

# Views are the only passive signal: individually weak, but repeated opens and
# long dwell time reveal implicit preference. Weight slides between these bounds:
# a glance barely beats random, while sustained repeat viewing approaches a
# rating — without ever outweighing explicitly curated collections.
VIEW_MIN_WEIGHT = 0.3
VIEW_MAX_WEIGHT = 0.75
VIEW_FULL_OPENS = 3              # Opens needed to saturate the repeat-view factor
VIEW_FULL_DWELL_S = 20.0         # Cumulative dwell seconds to saturate the dwell factor
REPEAT_VIEW_OPENS = 3            # Threshold for labeling a view signal "repeatedly viewed"
MAX_PROFILE_ITEMS = 600          # Cap clustering input, keeping highest-weighted items
MAX_CLUSTERS = 6
MIN_PROFILE_ITEMS = 3            # Below this is cold start (random page)
DEFAULT_LIMIT = 24
MAX_LIMIT = 60
CORE_SHARE = 0.5
EXPAND_SHARE = 0.3               # Remainder goes to random
CORE_POOL_MIN = 8                # Floor per cluster so small libraries stay populated
CORE_POOL_RATIO = 0.03           # Top 3% count as core
EXPAND_POOL_RATIO = 0.20         # 3%-20% count as expansion rim
NEAR_DUP_COS = 0.95              # Avoid placing near-duplicates on the same page
MAX_PER_CLUSTER_SHARE = 0.6      # Max share of the core bucket from one cluster

_profile_lock = threading.Lock()
_profile_cache: dict[tuple, dict] = {}
_PROFILE_CACHE_MAX = 4


def _unit(vector: np.ndarray) -> np.ndarray:
    return util.l2_normalize(np.asarray(vector, dtype=np.float32).reshape(-1))


def _video_slices(vids: np.ndarray) -> dict[int, tuple[int, int]]:
    """video_frame_matrix is sorted by (video_id, ts), so each video spans a contiguous slice."""
    out: dict[int, tuple[int, int]] = {}
    if len(vids) == 0:
        return out
    changes = np.flatnonzero(np.diff(vids)) + 1
    starts = np.concatenate(([0], changes))
    stops = np.concatenate((changes, [len(vids)]))
    for start, stop in zip(starts, stops):
        out[int(vids[start])] = (int(start), int(stop))
    return out


def _frame_row(slices: dict[int, tuple[int, int]], ts_all: np.ndarray,
               video_id: int, ts: float | None) -> int | None:
    """Return the sampled frame row closest to ts for a video, or its middle frame if ts is None."""
    span = slices.get(int(video_id))
    if span is None:
        return None
    start, stop = span
    if ts is None:
        return start + (stop - start) // 2
    return start + int(np.argmin(np.abs(ts_all[start:stop] - float(ts))))


def _view_weight(entry: dict) -> float:
    """Map an aggregated view record to a weight rising toward the cap with opens and dwell.

    Opens and dwell each contribute half: opens alone overweights quick misclicks,
    while dwell alone misses items revisited briefly. Both are capped so a single
    video left open cannot dominate the taste profile.
    """
    opens = min(1.0, int(entry.get("opens") or 1) / VIEW_FULL_OPENS)
    dwell = min(1.0, (int(entry.get("dwell_ms") or 0) / 1000.0) / VIEW_FULL_DWELL_S)
    engagement = 0.5 * opens + 0.5 * dwell
    return VIEW_MIN_WEIGHT + (VIEW_MAX_WEIGHT - VIEW_MIN_WEIGHT) * engagement


def _collect_signals(selection: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Merge all four signals into (media, weight, source) items, keeping the highest weight per item.

    Also returns the full view list so recently opened items are excluded from
    recommendations even if they fall below the signal cap.
    """
    selection = selection if selection is not None else taste_sources.get_selection()
    collections = set(selection["collection_ids"])
    tags = set(selection["tag_ids"])
    signals: dict[tuple[str, int], dict] = {}

    def put(media: str, media_id: int, weight: float, kind: str,
            name: str | None = None, ts: float | None = None,
            repeat: bool = False) -> None:
        key = (media, int(media_id))
        current = signals.get(key)
        if current is None or weight > current["weight"]:
            signals[key] = {"media": media, "id": int(media_id), "weight": float(weight),
                            "kind": kind, "name": name, "repeat": repeat,
                            "ts": ts if ts is not None else (current or {}).get("ts")}

    for row in db.query(
            """SELECT ci.image_id AS id, c.id AS source_id, c.name AS name FROM collection_items ci
                 JOIN collections c ON c.id=ci.collection_id
                 JOIN images i ON i.id=ci.image_id AND i.missing=0 ORDER BY c.id, ci.image_id"""):
        if row["source_id"] in collections:
            put("image", row["id"], SOURCE_WEIGHTS["collection"], "collection", row["name"])
    for row in db.query(
            """SELECT cv.video_id AS id, cv.evidence_ts AS ts, c.id AS source_id, c.name AS name
                 FROM collection_video_items cv
                 JOIN collections c ON c.id=cv.collection_id
                 JOIN videos v ON v.id=cv.video_id AND v.missing=0 ORDER BY c.id, cv.video_id"""):
        if row["source_id"] in collections:
            put("video", row["id"], SOURCE_WEIGHTS["collection"], "collection", row["name"], row["ts"])

    for row in db.query(
            """SELECT l.image_id AS id, t.id AS source_id, t.name AS name FROM labels l
                 JOIN tags t ON t.id=l.tag_id
                 JOIN images i ON i.id=l.image_id AND i.missing=0
                WHERE l.value=1 ORDER BY t.id, l.image_id"""):
        if row["source_id"] in tags:
            put("image", row["id"], SOURCE_WEIGHTS["label"], "label", row["name"])
    for row in db.query(
            """SELECT fl.video_id AS id, fl.ts AS ts, t.id AS source_id, t.name AS name FROM frame_labels fl
                 JOIN tags t ON t.id=fl.tag_id
                 JOIN videos v ON v.id=fl.video_id AND v.missing=0
                WHERE fl.value=1 ORDER BY t.id, fl.video_id, fl.ts"""):
        if row["source_id"] in tags:
            put("video", row["id"], SOURCE_WEIGHTS["label"], "label", row["name"], row["ts"])

    moment_signals = []
    if selection.get("moments_enabled"):
        moments = [m for m in video_bookmarks.live_moments() if m["use_for_recommendation"]]
        groups = {}
        for moment in sorted(moments, key=lambda m: (m["video_id"], m["ts"])):
            buckets = groups.setdefault(moment["video_id"], [])
            if not buckets or moment["ts"] - buckets[-1][0]["ts"] > 3:
                buckets.append([])
            buckets[-1].append(moment)
        # Preserve independent anchors; cap each video's total moment weight.
        for vid, buckets in groups.items():
            for bucket in buckets:
                for moment in bucket:
                    moment_signals.append({"media": "video", "id": vid, "kind": "moment", "name": "",
                        "ts": moment["ts"], "bookmark_id": moment["id"], "revision": moment["revision"],
                        "weight": SOURCE_WEIGHTS["moment"] / len(buckets) / len(bucket)})

    for row in db.query("SELECT id, rating FROM images WHERE missing=0 AND rating>0"):
        if not selection["ratings_enabled"]:
            continue
        weight = SUPER_RATING_WEIGHT if int(row["rating"] or 0) >= 2 else SOURCE_WEIGHTS["rating"]
        put("image", row["id"], weight, "rating")

    # Views: photos and videos share one path; videos carry the longest-dwell timestamp as representative frame.
    views = media_views.recent_engagement(RECENT_VIEW_LIMIT)
    for rank, entry in enumerate(views):
        if not selection["views_enabled"]:
            continue
        # Older views represent current interest less; decay linearly down to 0.4.
        decay = 1.0 - 0.6 * (rank / (len(views) - 1)) if len(views) > 1 else 1.0
        put(entry["media"], entry["media_id"], _view_weight(entry) * decay, "view",
            ts=entry.get("rep_ts"),
            repeat=int(entry.get("opens") or 1) >= REPEAT_VIEW_OPENS)

    ordered = sorted([*signals.values(), *moment_signals], key=lambda s: (-s["weight"], s["media"], s["id"]))
    return ordered[:MAX_PROFILE_ITEMS], views


def _describe(signal: dict) -> tuple[str, str]:
    """Return (full label for profile summary, short label for card reason)."""
    kind, name = signal["kind"], signal.get("name")
    if kind == "collection":
        return tr("相簿「{name}」", name=name), tr("「{name}」", name=name)
    if kind == "label":
        return tr("標籤「{name}」", name=name), tr("「{name}」", name=name)
    if kind == "rating":
        return tr("你給過高評分的內容"), tr("你的高評分")
    if kind == "moment":
        minute, second = divmod(float(signal.get("ts") or 0), 60)
        label = f"你選作推薦的時刻 #{signal.get('bookmark_id')} · {int(minute):02d}:{second:06.3f}"
        return label, label
    if signal.get("repeat"):
        # Repeatedly opening an item signals stronger interest than a single view;
        # keep that distinction visible in the profile summary.
        return tr("你反覆看過的內容"), tr("你反覆看的")
    return tr("你最近看過的內容"), tr("你最近看的")


def _signal_vectors(signals: list[dict], model_key: str):
    """Resolve signals to vectors, skipping any item without indexed embeddings."""
    ids, image_matrix = search.embedding_matrix(model_key)
    vids, ts_all, frame_matrix = search.video_frame_matrix(model_key)
    image_rows = {int(image_id): index for index, image_id in enumerate(ids)}
    slices = _video_slices(vids)

    vectors, weights, descriptors = [], [], []
    for signal in signals:
        if signal["kind"] == "moment":
            feature = video_bookmarks.moment_feature(signal["bookmark_id"], model_key)
            if feature is None:
                continue
            try:
                vector = util.from_f32_blob(feature["vector"])
            except ValueError:
                continue
            expected_dims = next((m.shape[1] for m in (image_matrix, frame_matrix) if m.ndim == 2 and m.shape[0]), None)
            if (not len(vector) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) <= 0
                    or (expected_dims is not None and len(vector) != expected_dims)):
                continue
            vectors.append(_unit(vector))
        elif signal["media"] == "image":
            index = image_rows.get(signal["id"])
            if index is None:
                continue
            vectors.append(_unit(image_matrix[index]))
        else:
            row = _frame_row(slices, ts_all, signal["id"], signal.get("ts"))
            if row is None:
                continue
            vectors.append(_unit(frame_matrix[row]))
        weights.append(signal["weight"])
        descriptors.append(_describe(signal))
    return vectors, weights, descriptors


def _cluster(vectors: list[np.ndarray], weights: list[float],
             descriptors: list[tuple[str, str]]) -> tuple[np.ndarray, list[dict]]:
    """Weighted spherical k-means. Returns (unit centroids matrix, per-cluster metadata)."""
    from sklearn.cluster import KMeans

    matrix = np.vstack(vectors)
    weight_array = np.asarray(weights, dtype=np.float64)
    k = max(1, min(MAX_CLUSTERS, len(vectors) // 5))
    if k == 1:
        assignment = np.zeros(len(vectors), dtype=np.int64)
    else:
        model = KMeans(n_clusters=k, n_init=4, random_state=0)
        assignment = model.fit_predict(matrix, sample_weight=weight_array)

    centroids, meta = [], []
    for cluster_index in range(k):
        members = np.flatnonzero(assignment == cluster_index)
        if len(members) == 0:
            continue
        member_weights = weight_array[members]
        centroid = _unit((matrix[members] * member_weights[:, None]).sum(axis=0))
        # Name each cluster after its highest-weighted member source.
        best = int(members[int(np.argmax(member_weights))])
        centroids.append(centroid)
        meta.append({"label": descriptors[best][0], "short": descriptors[best][1],
                     "size": int(len(members)), "weight": float(member_weights.sum())})
    # One collection/tag often splits into multiple clusters (sub-styles). Append a
    # facet index on duplicate summary labels so they look intentional; keep short
    # card reasons unnumbered to avoid truncation.
    repeated = {label for label in [item["label"] for item in meta]
                if [item["label"] for item in meta].count(label) > 1}
    facet: dict[str, int] = {}
    for item in meta:
        if item["label"] in repeated:
            facet[item["label"]] = facet.get(item["label"], 0) + 1
            item["label"] = tr("{label}‧面向{n}", label=item["label"], n=facet[item["label"]])

    total = sum(item["weight"] for item in meta) or 1.0
    for item in meta:
        item["share"] = item["weight"] / total
    return np.vstack(centroids), meta


def _excluded_keys(signals: list[dict], views: list[dict]) -> set[tuple[str, int]]:
    """Never re-recommend already known items, regardless of whether they feed taste signals.

    Includes the full recent-view list so items too weak for the signal cap are
    still excluded as already seen.
    """
    excluded = {(signal["media"], signal["id"]) for signal in signals}
    excluded |= {(entry["media"], int(entry["media_id"])) for entry in views}
    for row in db.query("SELECT image_id FROM collection_items"):
        excluded.add(("image", int(row["image_id"])))
    for row in db.query("SELECT video_id FROM collection_video_items"):
        excluded.add(("video", int(row["video_id"])))
    # Discovery history is independent of the preference allowlist. Include
    # negative/neutral labels and old views too: removing a taste source must
    # never turn already assessed content into an unseen recommendation.
    for row in db.query("SELECT DISTINCT image_id FROM labels"):
        excluded.add(("image", int(row["image_id"])))
    for row in db.query("SELECT DISTINCT video_id FROM frame_labels"):
        excluded.add(("video", int(row["video_id"])))
    for row in db.query("SELECT id FROM images WHERE rating<>0 OR last_viewed_at IS NOT NULL"):
        excluded.add(("image", int(row["id"])))
    for row in db.query("SELECT DISTINCT media, media_id FROM media_views WHERE media IN ('image','video')"):
        excluded.add((row["media"], int(row["media_id"])))
    return excluded


def build_profile(model_key: str | None = None) -> dict:
    """Build or retrieve the cached interest profile.

    The cache key includes ``search.cache_generation()`` because centroids depend
    on the embedding matrix; re-indexing or clearing embeddings invalidates them
    even when collections, labels, ratings, and views are unchanged.

    Consecutive draws with no new user actions hit the cache; opening an item
    adds a view signal and properly triggers a recompute.
    """
    model_key = model_key or models.primary_model()
    selection = taste_sources.get_selection()
    signals, views = _collect_signals(selection)
    excluded = _excluded_keys(signals, views)
    signature = (model_key, current_lang(), search.cache_generation(),
                 taste_sources.selection_signature(selection),
                 tuple((s["media"], s["id"], round(s["weight"], 4), s["kind"],
                        s.get("name"), s.get("ts"), s.get("repeat"), s.get("bookmark_id"), s.get("revision")) for s in signals),
                 frozenset(excluded))
    with _profile_lock:
        cached = _profile_cache.get(signature)
    if cached is not None:
        return cached

    counts: dict[str, int] = {}
    for signal in signals:
        counts[signal["kind"]] = counts.get(signal["kind"], 0) + 1

    vectors, weights, labels = _signal_vectors(signals, model_key)
    if len(vectors) < MIN_PROFILE_ITEMS:
        profile = {"ready": False, "model": model_key, "centroids": None, "clusters": [],
                   "signal_counts": counts, "usable_signals": len(vectors),
                   "excluded": excluded}
    else:
        centroids, meta = _cluster(vectors, weights, labels)
        profile = {"ready": True, "model": model_key, "centroids": centroids,
                   "clusters": meta, "signal_counts": counts,
                   "usable_signals": len(vectors), "excluded": excluded}

    with _profile_lock:
        # Evict oldest entry (dict preserves insertion order) instead of clearing all,
        # so concurrent tabs do not invalidate each other's profiles.
        while len(_profile_cache) >= _PROFILE_CACHE_MAX:
            _profile_cache.pop(next(iter(_profile_cache)))
        _profile_cache[signature] = profile
    return profile


def invalidate_profile_cache() -> None:
    with _profile_lock:
        _profile_cache.clear()


def _candidate_scores(centroids: np.ndarray, model_key: str, media: str):
    """Score every candidate media against each cluster centroid.

    Returns (keys, rep_ts, vectors, scores). Each video is represented by its
    highest-scoring frame per cluster so long videos do not gain an unfair edge.
    """
    keys: list[tuple[str, int]] = []
    rep_ts: list[float | None] = []
    vector_blocks: list[np.ndarray] = []
    score_blocks: list[np.ndarray] = []

    if media in ("all", "image"):
        ids, image_matrix = search.embedding_matrix(model_key)
        if len(ids) and image_matrix.shape[1] == centroids.shape[1]:
            keys.extend(("image", int(image_id)) for image_id in ids)
            rep_ts.extend([None] * len(ids))
            vector_blocks.append(image_matrix)
            score_blocks.append(image_matrix @ centroids.T)

    if media in ("all", "video"):
        vids, ts_all, frame_matrix = search.video_frame_matrix(model_key)
        if len(vids) and frame_matrix.shape[1] == centroids.shape[1]:
            unique, inverse = np.unique(vids, return_inverse=True)
            frame_scores = frame_matrix @ centroids.T                  # (frames, clusters)
            best = np.full((len(unique), centroids.shape[0]), -np.inf)
            np.maximum.at(best, inverse, frame_scores)
            # Representative frame per (video, cluster): the row hitting that group's maximum.
            rows, cols = np.nonzero(frame_scores >= best[inverse] - 1e-9)
            best_row = np.zeros_like(best, dtype=np.int64)
            best_row[inverse[rows], cols] = rows
            # Each video shows one thumbnail; use its strongest cluster's representative frame.
            top_cluster = np.argmax(best, axis=1)
            picked = best_row[np.arange(len(unique)), top_cluster]
            keys.extend(("video", int(video_id)) for video_id in unique)
            rep_ts.extend(float(ts_all[row]) for row in picked)
            vector_blocks.append(frame_matrix[picked])
            score_blocks.append(best)

    if not keys:
        return [], [], np.zeros((0, centroids.shape[1]), dtype=np.float32), \
            np.zeros((0, centroids.shape[0]))
    return keys, rep_ts, np.vstack(vector_blocks), np.vstack(score_blocks)


def _random_only_candidates(model_key: str, media: str):
    """Candidate pool for cold start: no centroids, all scores zero.

    Guards against mismatched dimensions between image and video blocks (e.g.
    partial model switch or corrupt vectors) just like ``_candidate_scores`` so
    cold start never crashes on ``vstack``. Uses the first block's dimensionality.
    """
    keys: list[tuple[str, int]] = []
    rep_ts: list[float | None] = []
    blocks: list[np.ndarray] = []
    dim: int | None = None
    if media in ("all", "image"):
        ids, image_matrix = search.embedding_matrix(model_key)
        if len(ids):
            dim = image_matrix.shape[1]
            keys.extend(("image", int(image_id)) for image_id in ids)
            rep_ts.extend([None] * len(ids))
            blocks.append(image_matrix)
    if media in ("all", "video"):
        vids, ts_all, frame_matrix = search.video_frame_matrix(model_key)
        slices = _video_slices(vids)
        rows = [start + (stop - start) // 2 for start, stop in slices.values()]
        if rows and dim in (None, frame_matrix.shape[1]):
            keys.extend(("video", int(video_id)) for video_id in slices)
            rep_ts.extend(float(ts_all[row]) for row in rows)
            blocks.append(frame_matrix[rows])
    if not keys:
        return [], [], np.zeros((0, 1), dtype=np.float32), np.zeros((0, 1))
    return keys, rep_ts, np.vstack(blocks), np.zeros((len(keys), 1))


def _allocate(total: int, shares: list[float]) -> list[int]:
    """Allocate slots proportionally by largest remainder, guaranteeing >=1 per cluster when possible."""
    if total <= 0 or not shares:
        return [0] * len(shares)
    counts = [0] * len(shares)
    if total >= len(shares):
        counts = [1] * len(shares)
        total -= len(shares)
    raw = [share * total for share in shares]
    floors = [int(value) for value in raw]
    for index, value in enumerate(floors):
        counts[index] += value
    remainder = total - sum(floors)
    order = sorted(range(len(shares)), key=lambda i: -(raw[i] - floors[i]))
    for index in order[:max(0, remainder)]:
        counts[index] += 1
    return counts


def _allocate_capped(total: int, shares: list[float], cap: int) -> list[int]:
    """Like ``_allocate``, capping each cluster at ``cap`` and redistributing excess.

    Plain ``min(cap, ...)`` would leak capped core slots into the random bucket.
    Instead, iterate to redistribute trimmed quota proportionally among uncapped
    clusters until exhausted or every cluster hits ``cap``.
    """
    quota = [0] * len(shares)
    remaining = total
    active = [index for index in range(len(shares)) if cap > 0]
    while remaining > 0 and active:
        weights = [shares[index] for index in active]
        base = sum(weights)
        weights = [weight / base for weight in weights] if base > 0 \
            else [1.0 / len(active)] * len(active)
        progressed = False
        for slot, wanted in enumerate(_allocate(remaining, weights)):
            target = active[slot]
            take = min(cap - quota[target], wanted)
            if take > 0:
                quota[target] += take
                remaining -= take
                progressed = True
        active = [index for index in active if quota[index] < cap]
        if not progressed:
            break
    return quota


class _Picker:
    """De-duplicates picks so near-identical items do not appear on the same page."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors
        self.taken: set[int] = set()
        self.rejected: set[int] = set()
        self.chosen: list[np.ndarray] = []

    def take(self, index: int) -> bool:
        if index in self.taken:
            return False
        vector = self.vectors[index]
        if any(float(vector @ prior) >= NEAR_DUP_COS for prior in self.chosen):
            self.rejected.add(index)   # Remember rejection to avoid recomputing on retry
            return False
        self.taken.add(index)
        self.chosen.append(vector)
        return True

    def take_relaxed(self, index: int) -> bool:
        """Backfill fallback: prefer near-duplicates over returning a half-empty page."""
        if index in self.taken:
            return False
        self.taken.add(index)
        self.chosen.append(self.vectors[index])
        return True


def _sample_pool(rng, picker: _Picker, pool: np.ndarray, wanted: int,
                 favor_top: bool) -> list[int]:
    """Sample from ``pool``; core favours top ranks while expand is uniform."""
    picked: list[int] = []
    if wanted <= 0 or len(pool) == 0:
        return picked
    weights = np.linspace(1.0, 0.25, len(pool)) if favor_top else np.ones(len(pool))
    order = rng.choice(len(pool), size=len(pool), replace=False, p=weights / weights.sum())
    for position in order:
        index = int(pool[position])
        if index in picker.taken or index in picker.rejected:
            continue
        if picker.take(index):
            picked.append(index)
            if len(picked) >= wanted:
                break
    return picked


def lucky_page(limit: int = DEFAULT_LIMIT, seed: int | None = None,
               media: str = "all", exclude: list[tuple[str, int]] | None = None) -> dict:
    """Draw one Lucky page. Same seed and data yield the exact same page."""
    limit = max(1, min(MAX_LIMIT, int(limit)))
    media = "image" if media in ("photo", "image") else "video" if media == "video" else "all"
    used_seed = int(seed) & 0x7FFFFFFF if seed is not None \
        else int(np.random.default_rng().integers(0, 2 ** 31 - 1))
    rng = np.random.default_rng(used_seed)

    profile = build_profile()
    model_key = profile["model"]
    blocked = set(profile["excluded"]) | {(str(kind), int(media_id))
                                          for kind, media_id in (exclude or [])}

    if profile["centroids"] is None:
        # Cold start: insufficient signals, serve a usable random page.
        keys, rep_ts, vectors, scores = _random_only_candidates(model_key, media)
    else:
        keys, rep_ts, vectors, scores = _candidate_scores(profile["centroids"], model_key, media)

    available = np.array([index for index, key in enumerate(keys) if key not in blocked],
                         dtype=np.int64)
    if len(available) == 0:
        return {"seed": used_seed, "items": [], "mix": {"core": 0, "expand": 0, "random": 0},
                "profile": _profile_payload(profile), "media": media}

    picker = _Picker(vectors)
    chosen: list[tuple[int, str, str]] = []      # (candidate row, bucket, reason)

    if profile["ready"]:
        core_total = int(round(limit * CORE_SHARE))
        expand_total = int(round(limit * EXPAND_SHARE))
        shares = [cluster["share"] for cluster in profile["clusters"]]
        cluster_cap = max(1, int(np.ceil(core_total * MAX_PER_CLUSTER_SHARE)))
        core_quota = _allocate_capped(core_total, shares, cluster_cap)
        expand_quota = _allocate(expand_total, shares)

        for cluster_index, cluster in enumerate(profile["clusters"]):
            ranked = available[np.argsort(-scores[available, cluster_index], kind="stable")]
            core_end = min(len(ranked), max(CORE_POOL_MIN, int(len(ranked) * CORE_POOL_RATIO)))
            expand_end = min(len(ranked),
                             max(core_end + CORE_POOL_MIN, int(len(ranked) * EXPAND_POOL_RATIO)))
            for index in _sample_pool(rng, picker, ranked[:core_end],
                                      core_quota[cluster_index], favor_top=True):
                chosen.append((index, "core", tr("貼近{name}", name=cluster["short"])))
            for index in _sample_pool(rng, picker, ranked[core_end:expand_end],
                                      expand_quota[cluster_index], favor_top=False):
                chosen.append((index, "expand", tr("{name}的外圈", name=cluster["short"])))

    # Fill remaining slots from the random bucket (fills the whole page during cold start).
    remaining = limit - len(chosen)
    if remaining > 0:
        for index in _sample_pool(rng, picker, rng.permutation(available),
                                  remaining, favor_top=False):
            chosen.append((index, "random", tr("隨機探索")))

    # On small or homogeneous libraries, dedup can leave the page half-full; relax it to fill.
    if len(chosen) < limit:
        for index in rng.permutation(available):
            if len(chosen) >= limit:
                break
            if picker.take_relaxed(int(index)):
                chosen.append((int(index), "random", tr("隨機探索")))

    rng.shuffle(chosen)                 # Interleave all three buckets instead of grouping them
    items = _hydrate(keys, rep_ts, chosen)
    mix = {bucket: sum(1 for _, kind, _ in chosen if kind == bucket)
           for bucket in ("core", "expand", "random")}
    return {"seed": used_seed, "items": items, "mix": mix,
            "profile": _profile_payload(profile), "media": media}


def _profile_payload(profile: dict) -> dict:
    return {"ready": bool(profile["ready"]),
            "model": profile["model"],
            "usable_signals": profile["usable_signals"],
            "signal_counts": profile["signal_counts"],
            "clusters": [{"label": cluster["label"], "size": cluster["size"],
                          "share": round(cluster["share"], 4)}
                         for cluster in profile["clusters"]]}


def _hydrate(keys, rep_ts, chosen: list[tuple[int, str, str]]) -> list[dict]:
    """Hydrate selected candidate indices into frontend media card dicts."""
    image_ids = [keys[index][1] for index, _, _ in chosen if keys[index][0] == "image"]
    video_ids = [keys[index][1] for index, _, _ in chosen if keys[index][0] == "video"]
    images = util.hydrate_image_meta(image_ids, "id, path, width, height, size, mtime")
    videos = util.hydrate_video_meta(video_ids)

    items = []
    for index, bucket, reason in chosen:
        kind, media_id = keys[index]
        if kind == "image":
            row = images.get(media_id)
            if row is not None:
                items.append(util.image_card(row, bucket=bucket, reason=reason))
        else:
            row = videos.get(media_id)
            if row is not None:
                items.append(util.video_card(
                    row,
                    rep_ts=rep_ts[index],
                    include_id=True,
                    include_path=True,
                    bucket=bucket,
                    reason=reason,
                ))
    return items
