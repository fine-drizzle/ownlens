"""Search & filtering: semantic text search, visual similarity, tag filters,
folder/date/filename/media filters, and hybrid ranking (CLIP similarity
blended with per-tag classifier confidence).

Filtering is recall-first throughout. A
borderline tag match is pushed to the tail of the results and flagged
"low confidence" rather than silently dropped, and NOT-exclusion only
removes *high*-confidence matches. A false positive costs the user a
glance; a false negative costs them a photo they never find — for a private
collection with a handful of labels per tag, that trade is the right one.

All ranking is brute-force cosine over an in-memory matrix — at hundreds to
a few thousand images per model this is milliseconds, so no vector index
is needed.
"""
import copy
import json
import math
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import NamedTuple

import numpy as np

from . import axes as axis_registry, db, hashing, models, search_context, util
from .i18n import N_, current_lang, tr

_cache_lock = threading.Lock()
_cache: dict[str, tuple[list[int], np.ndarray]] = {}   # model key -> (ids, matrix)

_video_cache_lock = threading.Lock()
# model key -> (video_ids[N], ts[N], matrix[N,dim]) over all frames of non-missing videos
_video_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict]] = {}
# model key -> 最後一次讀這份幀矩陣的時間(monotonic),只給 release_idle_visual_frames 用
_video_cache_used: dict[str, float] = {}

_region_cache_lock = threading.Lock()
_region_generation = 0
# (scope, space, model) -> (ref_ids, matrix) for the neighborhood axes
_region_cache: dict[tuple[str, str, str], tuple[list[int], np.ndarray]] = {}
# 幀層級的軸(場景)與「實例 → 幀」的對照。和 _region_cache 同一把鎖、同一次
# 失效:它們描述的是同一批向量,只是候選端是一張抽樣幀而不是一張照片。
_video_region_cache: dict[tuple[str, str, str], tuple] = {}
_video_instance_map_cache: dict[int, tuple[int, float]] | None = None
# pose_instances.id -> images.id, cached beside the matrices it is read with
# and cleared by the same call (see _instance_image_map).
_instance_map_cache: dict[int, int] | None = None

SOFT_MATCH_FLOOR = 0.20
EXCLUDE_HARD_SCORE = 0.70
DEFAULT_THRESHOLD = 0.35
_QUERY_SPLIT = re.compile(r"[,，、]")


# 每清一次矩陣快取就 +1。任何「拿矩陣算完東西再自己快取起來」的模組(目前是
# lucky.py 的興趣輪廓)必須把這個數字放進自己的快取鍵——否則重新索引或清除
# embeddings 之後,它手上那份用舊矩陣算出來的結果不會過期。放計數器而不是讓
# search 反過來去通知誰,是為了不讓底層知道上層是誰。
_cache_generation = 0


def cache_generation() -> int:
    return _cache_generation


def region_cache_generation() -> int:
    return _region_generation


def _bump_generation() -> None:
    global _cache_generation
    _cache_generation += 1


def invalidate_embedding_cache() -> None:
    with _cache_lock:
        _cache.clear()
        _bump_generation()
    invalidate_region_cache()
    invalidate_result_cache()


# ---------- 往下捲的排序快照 ----------
# search() 每一頁都要整份排好才能切出那 60 筆;往下捲時條件沒變,重排只是白算。
# 第一頁(offset=0)排好的結果留成快照,同一組條件的後續頁直接切片。
# 這是「快照」而不是「快取」:offset=0 永遠重算,所以每次新的搜尋都是當下的
# 結果;同一次往下捲的過程看到的是同一份排序,不會因為背景索引在寫入而前後
# 頁重複或漏掉。整個清掉矩陣(刪除、清理、換模型、測試換庫)時也一併丟棄;
# 掃描每批的 refresh_embedding_rows 不丟 —— 那正是需要它的時候。
_SNAPSHOT_TTL_SECONDS = 600.0
_SNAPSHOT_MAX = 8
_snapshot_lock = threading.Lock()
_snapshots: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()


def invalidate_result_cache() -> None:
    with _snapshot_lock:
        _snapshots.clear()


def _snapshot_key(params: dict) -> str:
    def plain(value):
        if hasattr(value, "model_dump"):
            return value.model_dump()
        return repr(value)
    # 警告是排序當下翻譯好的字串,換語言要重排;沒指定模型時跟著目前主模型。
    return json.dumps({**params, "model": params.get("model") or models.primary_model(),
                       "_lang": current_lang()},
                      sort_keys=True, ensure_ascii=False, default=plain)


def _ranking_snapshot(key: str) -> dict | None:
    with _snapshot_lock:
        hit = _snapshots.get(key)
        if hit is None:
            return None
        stored_at, state = hit
        if time.monotonic() - stored_at > _SNAPSHOT_TTL_SECONDS:
            del _snapshots[key]
            return None
        _snapshots.move_to_end(key)
        return state


def _store_snapshot(key: str, state: dict) -> None:
    with _snapshot_lock:
        _snapshots[key] = (time.monotonic(), state)
        _snapshots.move_to_end(key)
        while len(_snapshots) > _SNAPSHOT_MAX:
            _snapshots.popitem(last=False)


def refresh_embedding_rows(image_ids) -> None:
    """只把這幾張照片的向量併進已快取的矩陣,不整個丟掉重建。

    掃描每做完一批(PIPELINE_BATCH 張)就會寫入新向量;以前每批都清整個快取,
    索引期間的每一次搜尋都得把全庫向量從 SQLite 重讀一遍。這裡只讀這一批:
    有新向量的換上/加進去,沒有的(被標成 missing、向量被刪)從矩陣拿掉。
    維度對不上(換了模型)就丟掉那個模型的快取,下次照舊整個重建。
    快取裡的 (ids, matrix) 一律換新物件、不就地修改 —— 呼叫端手上可能還拿著舊的。"""
    wanted = sorted({int(i) for i in image_ids})
    if not wanted:
        return
    with _cache_lock:
        for key, (ids, matrix) in list(_cache.items()):
            fresh: dict[int, np.ndarray] = {}
            for chunk in util.in_batches(wanted, 500):
                for r in db.query(
                        f"""SELECT e.image_id, e.vector FROM embeddings e
                            JOIN images i ON i.id = e.image_id
                            WHERE i.missing = 0 AND e.model = ?
                              AND e.image_id IN ({','.join('?' * len(chunk))})""",
                        (key, *chunk)):
                    fresh[int(r["image_id"])] = util.from_f32_blob(r["vector"])
            touched = set(wanted)
            keep = np.fromiter((i not in touched for i in ids), dtype=bool, count=len(ids))
            kept_ids = [i for i, k in zip(ids, keep) if k]
            if not fresh:
                if len(kept_ids) != len(ids):
                    _cache[key] = (kept_ids, matrix[keep] if kept_ids
                                   else np.zeros((0, 1), dtype=np.float32))
                continue
            add_ids = sorted(fresh)
            add = np.vstack([fresh[i] for i in add_ids])
            if kept_ids and add.shape[1] != matrix.shape[1]:
                del _cache[key]
                continue
            if len(kept_ids) == len(ids) and (not ids or add_ids[0] > ids[-1]):
                # 掃描的常態:全是新照片、id 都比既有的大 —— 接在後面就好。
                _cache[key] = (ids + add_ids, np.vstack([matrix, add]) if ids else add)
                continue
            all_ids = kept_ids + add_ids
            merged = np.vstack([matrix[keep], add]) if kept_ids else add
            order = np.argsort(np.asarray(all_ids, dtype=np.int64), kind="stable")
            _cache[key] = ([all_ids[j] for j in order], merged[order])
        _bump_generation()
    invalidate_region_cache()


def invalidate_region_cache() -> None:
    """Just the neighborhood-axis matrices. Pose re-detection reissues
    pose_instances ids, which the clothing vectors are keyed on, so those
    matrices go stale without any CLIP/DINO vector changing."""
    global _instance_map_cache, _video_instance_map_cache, _region_generation
    with _region_cache_lock:
        _region_cache.clear()
        _video_region_cache.clear()
        _instance_map_cache = None
        _video_instance_map_cache = None
        _region_generation += 1


def invalidate_video_cache() -> None:
    with _video_cache_lock:
        _video_cache.clear()
        _bump_generation()
    invalidate_result_cache()


def _video_frames(model_key: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The cached read behind both public accessors — one query, one entry."""
    key = model_key or models.primary_model()
    with _video_cache_lock:
        if key not in _video_cache:
            rows = db.query(
                f"""SELECT f.video_id, f.ts, f.vector, f.sharpness FROM video_frames f
                   JOIN videos v ON v.id = f.video_id
                   WHERE v.missing = 0 AND f.model = ? AND {db.not_reference_frame("f")}
                   ORDER BY f.video_id, f.ts""",
                (key,))
            if rows:
                vids = np.array([r["video_id"] for r in rows], dtype=np.int64)
                ts = np.array([r["ts"] for r in rows], dtype=np.float64)
                matrix = np.vstack([util.from_f32_blob(r["vector"]) for r in rows])
            else:
                vids = np.zeros(0, dtype=np.int64)
                ts = np.zeros(0, dtype=np.float64)
                matrix = np.zeros((0, 1), dtype=np.float32)
            sharp = {(int(r["video_id"]), float(r["ts"])): float(r["sharpness"])
                     for r in rows if r["sharpness"] is not None}
            _video_cache[key] = (vids, ts, matrix, sharp)
        _video_cache_used[key] = time.monotonic()
        return _video_cache[key]


def release_idle_visual_frames(max_idle_seconds: float, *,
                               now: float | None = None) -> list[str]:
    """把閒置太久的 DINO 幀矩陣放掉(設定 › 搜尋模型常駐的 DINO 槽決定多久)。

    DINO 幀矩陣和 CLIP 幀矩陣一樣大,但只有找相似 / 整體軸用得到;低階電腦閒著時
    不該白占著。只放 DINO 的 —— CLIP 的幀矩陣每次搜尋都要,放了只是下一次重讀。
    不 bump generation:資料沒變,只是下次要用時從 SQLite 重讀(約 18 ms / 千幀)。
    呼叫端手上已經拿到的陣列不受影響。"""
    if max_idle_seconds <= 0:
        return []
    from . import visual_model
    now = time.monotonic() if now is None else now
    released = []
    with _video_cache_lock:
        for key in [k for k in _video_cache if k in visual_model.VISUAL_MODELS]:
            if now - _video_cache_used.get(key, 0.0) >= max_idle_seconds:
                del _video_cache[key]
                _video_cache_used.pop(key, None)
                released.append(key)
    return released


def video_frame_matrix(model_key: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All sampled video frames for one model: (video_ids, ts, matrix N x dim),
    cached per model until invalidated. Frames of missing videos are excluded.
    Kept entirely separate from the image embedding matrix (different rows,
    same vector space) so image and video similarity are computed the same way
    but never accidentally mixed into one array."""
    return _video_frames(model_key)[:3]


def video_frame_sharpness(model_key: str | None = None) -> dict[tuple[int, float], float]:
    """{(video_id, ts): variance-of-Laplacian} for the frames that have one.

    Rides on the same cached read as ``video_frame_matrix`` — the column is
    already in the row. Frames indexed before the column existed are simply
    absent, which is why every reader has to treat "no sharpness" as a normal
    answer rather than as zero.
    """
    return _video_frames(model_key)[3]


def embedding_matrix(model_key: str | None = None) -> tuple[list[int], np.ndarray]:
    """All embeddings for one model as (image_ids, matrix N x dim); cached
    per model until invalidated. Different models' vectors are never mixed
    into the same matrix — embedding_matrix("ViT-L-14") and
    embedding_matrix("ViT-B-16") are entirely separate spaces."""
    key = model_key or models.primary_model()
    with _cache_lock:
        if key not in _cache:
            rows = db.query(
                """SELECT e.image_id, e.vector FROM embeddings e
                   JOIN images i ON i.id = e.image_id
                   WHERE i.missing = 0 AND e.model = ?
                   ORDER BY e.image_id""",
                (key,))
            ids = [r["image_id"] for r in rows]
            if rows:
                matrix = np.vstack([util.from_f32_blob(r["vector"]) for r in rows])
            else:
                matrix = np.zeros((0, 1), dtype=np.float32)
            _cache[key] = (ids, matrix)
        return _cache[key]


# ---------- tag scoring ----------

def _tag_score_vector(ids: list[int], tag_id: int,
                      model_key: str | None = None,
                      matrix: np.ndarray | None = None) -> np.ndarray:
    """Per-image score for one tag, OR-ed across its descendants (a parent
    tag matches anything a child matches). Within each descendant, an
    explicit label overrides the classifier score for that descendant only,
    then the max is taken across descendants. Missing derived scores use the
    current scalar gate or zero-shot prompt signal when an embedding matrix is
    available, so a stale/retraining gate never removes all temporary recall.
    """
    index = {img: i for i, img in enumerate(ids)}
    out = np.zeros(len(ids), dtype=np.float64)
    for t in db.tag_descendants(tag_id):
        eff = np.zeros(len(ids), dtype=np.float64)
        seen = np.zeros(len(ids), dtype=bool)
        for r in db.query("SELECT image_id, score FROM scores WHERE tag_id=?", (t,)):
            i = index.get(r["image_id"])
            if i is not None:
                eff[i] = r["score"]
                seen[i] = True
        if model_key is not None and matrix is not None and len(ids) and not seen.all():
            from . import classifiers
            fallback = classifiers.score_semantic_vectors(
                t, model_key, matrix, entity_ids=ids)
            if fallback is not None:
                fallback_arr = np.asarray(fallback, dtype=np.float64)
                if fallback_arr.shape == eff.shape:
                    eff[~seen] = fallback_arr[~seen]
        for r in db.query("SELECT image_id, value FROM labels WHERE tag_id=?", (t,)):
            i = index.get(r["image_id"])
            if i is not None and r["value"] != 0:
                eff[i] = 1.0 if r["value"] == 1 else 0.0
        out = np.maximum(out, eff)
    return out


def _tag_vectors(ids: list[int], tag_ids: set[int],
                 model_key: str | None = None,
                 matrix: np.ndarray | None = None) -> dict[int, np.ndarray]:
    return {t: _tag_score_vector(ids, t, model_key, matrix) for t in tag_ids}


def apply_tag_filters(ids: list[int], require: list[int], any_of: list[int],
                      exclude: list[int], threshold: float,
                      tag_vecs: dict[int, np.ndarray] | None = None,
                      extra_confidence: np.ndarray | None = None,
                      match_mode: str = "explore",
                      tag_thresholds: dict[int, float] | None = None) -> tuple[set[int], set[int]]:
    """Returns (hard_ids, soft_ids). hard passes the threshold normally;
    soft is the recall-first band [0.20, threshold) appended at the tail of
    results and flagged low-confidence rather than dropped. NOT-exclusion
    only removes high-confidence matches (score>=0.70 or an explicit
    positive label) so one borderline exclude tag can't eat recall.

    extra_confidence (optional, aligned to `ids`): one more per-image
    confidence vector folded into the AND-intersection via the same min()
    require tags use — this is how `pose_like` (legacy/docs/PLAN-POSE-V2.md §P3)
    composes with tag filters without a second filtering pathway. None
    (default) reproduces today's behavior exactly, byte for byte."""
    n = len(ids)
    tag_vecs = tag_vecs if tag_vecs is not None else _tag_vectors(ids, set(require) | set(any_of) | set(exclude))

    if match_mode not in ("strict", "explore"):
        raise ValueError("match_mode must be 'strict' or 'explore'")
    tag_thresholds = tag_thresholds or {}

    def cutoff(tag_id: int) -> float:
        return float(tag_thresholds.get(tag_id, threshold))

    # Exclusion is per-tag too.  In Explore mode a borderline exclusion still
    # survives, preserving the existing recall-first behaviour.
    keep_mask = np.ones(n, dtype=bool)
    for t in exclude:
        exclude_cutoff = cutoff(t) if match_mode == "strict" else EXCLUDE_HARD_SCORE
        keep_mask &= tag_vecs[t] < exclude_cutoff

    has_require_like = bool(require) or extra_confidence is not None
    if not has_require_like and not any_of:
        hard = {ids[i] for i in range(n) if keep_mask[i]}
        return hard, set()

    require_hard = np.ones(n, dtype=bool)
    require_soft = np.ones(n, dtype=bool)
    for t in require:
        require_hard &= tag_vecs[t] >= cutoff(t)
        require_soft &= tag_vecs[t] >= SOFT_MATCH_FLOOR
    if extra_confidence is not None:
        require_hard &= extra_confidence >= threshold
        require_soft &= extra_confidence >= SOFT_MATCH_FLOOR

    any_hard = np.zeros(n, dtype=bool)
    any_soft = np.zeros(n, dtype=bool)
    for t in any_of:
        any_hard |= tag_vecs[t] >= cutoff(t)
        any_soft |= tag_vecs[t] >= SOFT_MATCH_FLOOR

    hard_mask = keep_mask & require_hard
    soft_mask = keep_mask & require_soft
    if any_of:
        hard_mask &= any_hard
        soft_mask &= any_soft
    hard = {ids[i] for i in range(n) if hard_mask[i]}
    soft = set()
    if match_mode == "explore":
        soft = {ids[i] for i in range(n) if soft_mask[i] and not hard_mask[i]}
    return hard, soft


def _combined_tag_ranking(tag_vecs: dict[int, np.ndarray], require: list[int],
                          any_of: list[int], n: int) -> np.ndarray | None:
    """AND uses min, OR uses max, and the two groups intersect via min."""
    req = None
    if require:
        req = np.ones(n, dtype=np.float64)
        for tag_id in require:
            req = np.minimum(req, tag_vecs[tag_id])
    any_score = None
    if any_of:
        any_score = np.zeros(n, dtype=np.float64)
        for tag_id in any_of:
            any_score = np.maximum(any_score, tag_vecs[tag_id])
    if req is not None and any_score is not None:
        return np.minimum(req, any_score)
    return req if req is not None else any_score


# ---------- non-tag predicates ----------

def _predicate_ids(dirs: list[int] | None, date_from: str | None, date_to: str | None,
                   name_like: str | None) -> set[int] | None:
    """None means "no restriction from this predicate" so the caller can
    skip intersecting when the user didn't ask for one."""
    if not (dirs or date_from or date_to or name_like):
        return None
    sql = "SELECT id FROM images WHERE missing=0"
    args: list = []
    if dirs:
        sql += f" AND directory_id IN ({','.join('?' * len(dirs))})"
        args += dirs
    if date_from:
        sql += " AND taken_at >= ?"
        args.append(date_from)
    if date_to:
        sql += " AND taken_at <= ?"
        args.append(date_to)
    if name_like:
        sql += " AND path LIKE ? ESCAPE '\\'"
        escaped = name_like.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        args.append(f"%{escaped}%")
    return {r["id"] for r in db.query(sql, tuple(args))}


PERSON_COUNT_CHOICES = ("1", "2", "3+")


def _person_count_image_ids(person_count: str | None) -> set[int] | None:
    """Image ids with exactly 1/2, or at least 3, detected people.

    Images without pose rows are deliberately absent rather than treated as
    zero-person results: their pose index may simply not be built yet.
    """
    if person_count is None:
        return None
    op = ">=" if person_count == "3+" else "="
    threshold = 3 if person_count == "3+" else int(person_count)
    rows = db.query(
        f"SELECT image_id FROM pose_instances GROUP BY image_id HAVING COUNT(*) {op} ?",
        (threshold,))
    return {int(r["image_id"]) for r in rows}


def _person_count_video_ids(person_count: str | None) -> set[int] | None:
    """Video ids with a sampled frame that has the requested people count."""
    if person_count is None:
        return None
    op = ">=" if person_count == "3+" else "="
    threshold = 3 if person_count == "3+" else int(person_count)
    rows = db.query(
        "SELECT video_id FROM ("
        f"SELECT video_id, ts FROM video_pose_instances GROUP BY video_id, ts HAVING COUNT(*) {op} ?"
        ") GROUP BY video_id",
        (threshold,))
    return {int(r["video_id"]) for r in rows}


# ---------- semantic scoring ----------

def _semantic_scores(model_key: str, matrix: np.ndarray, q: str) -> np.ndarray:
    """Multiple comma-separated clauses are combined with a geometric mean
    of their percentile-ranked similarities, approximating an AND across
    sub-concepts (e.g. "red dress, sitting") better than one long CLIP
    prompt does, since CLIP often confuses which attribute binds to which
    subject in a single complex sentence."""
    subs = [s.strip() for s in _QUERY_SPLIT.split(q) if s.strip()]
    if not subs:
        subs = [q.strip()]
    per_clause = [util.percentile_rank(matrix @ search_context.embed_text(model_key, s)) for s in subs]
    if len(per_clause) == 1:
        return per_clause[0]
    prod = np.ones(len(per_clause[0]))
    for r in per_clause:
        prod *= np.clip(r, 1e-6, 1.0)
    return prod ** (1.0 / len(per_clause))


# 找相似(照片 → 圖庫、影片幀 → 圖庫)的 CLIP / DINO 加權 RRF 權重。照片與影片幀
# 共用同一組,兩條路「像」的定義才一致。DINO 多給一點:找相似問的是「長得像」,
# CLIP 偏「叫得出同一個名字」。見 legacy/docs/PLAN-FRAME-SIMILAR-DINO.md。
SIMILAR_CLIP_WEIGHT = 0.35
SIMILAR_DINO_WEIGHT = 0.65
SIMILAR_RRF_K = 60.0


def _route_ranks(sims: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """1-based rank of each candidate among the valid ones; 0 = not ranked."""
    ranks = np.zeros(len(sims), dtype=np.int64)
    idx = np.flatnonzero(valid)
    if len(idx):
        order = idx[np.argsort(-sims[idx], kind="stable")]
        ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def _weighted_rrf(routes: list[tuple[str, float, np.ndarray, np.ndarray]]
                  ) -> tuple[np.ndarray | None, list[tuple[str, float, np.ndarray, np.ndarray]]]:
    """Weighted reciprocal-rank fusion over routes aligned to the same candidates.

    ``routes`` = [(name, weight, cosine[N], valid[N])]. Raw cosines of two models
    are not calibrated to each other, so only each route's ordering is used. A
    candidate a route has no vector for (valid False) simply gets no term from
    it. Weights are renormalised over the routes that have anything, and the
    sum is divided by the theoretical best (rank 1 in every route), so the
    result lies in [0, 1]. Returns (score[N] | None, [(name, weight, ranks, cosine)]).
    """
    live = [(name, weight, sims, valid) for name, weight, sims, valid in routes
            if weight > 0 and len(valid) and valid.any()]
    if not live:
        return None, []
    total = sum(weight for _, weight, _, _ in live)
    final = np.zeros(len(live[0][2]), dtype=np.float64)
    used = []
    for name, weight, sims, valid in live:
        w = weight / total
        ranks = _route_ranks(sims, valid)
        hit = ranks > 0
        final[hit] += w / (SIMILAR_RRF_K + ranks[hit])
        used.append((name, w, ranks, sims))
    final *= SIMILAR_RRF_K + 1.0         # weights sum to 1 → best possible is 1/(k+1)
    return final, used


def _dino_sims(targets, dino_key: str, dino_vec: np.ndarray, *,
               scope: str = "image") -> tuple[np.ndarray, np.ndarray]:
    """DINO cosine of each photo or sampled frame to ``dino_vec``, plus found mask."""
    if scope == "image":
        ids = targets
        out = np.zeros(len(ids), dtype=np.float32)
        found = np.zeros(len(ids), dtype=bool)
        dino_ids, dino_matrix = embedding_matrix(dino_key)
        if not len(ids) or not dino_matrix.shape[0] or dino_matrix.shape[1] != dino_vec.shape[0]:
            return out, found
        full = dino_matrix @ dino_vec          # 先乘再挑列:不複製一份矩陣
        a = np.asarray(ids, dtype=np.int64)
        b = np.asarray(dino_ids, dtype=np.int64)
        pos = np.minimum(np.searchsorted(b, a), len(b) - 1)
        found = b[pos] == a
        out[found] = full[pos[found]]
        return out, found

    vids, ts = targets
    out = np.zeros(len(vids), dtype=np.float32)
    found = np.zeros(len(vids), dtype=bool)
    dvids, dts, dmatrix = video_frame_matrix(dino_key)
    if not len(vids) or not dmatrix.shape[0] or dmatrix.shape[1] != dino_vec.shape[0]:
        return out, found
    full = dmatrix @ dino_vec
    if len(dvids) == len(vids) and np.array_equal(dvids, vids) and np.array_equal(dts, ts):
        return full.astype(np.float32, copy=False), np.ones(len(vids), dtype=bool)
    rows = _frame_rows(vids, ts, dino_key)
    found = rows >= 0
    out[found] = full[rows[found]]
    return out, found


def _fuse_clip_dino(clip_sims: np.ndarray, dino_sims: np.ndarray | None = None,
                    dino_found: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Similarity of every candidate to a query that is *not* itself a candidate
    (a video frame), on the percentile scale the rest of search uses.

    Fused with weighted RRF like photo similarity, then put back through
    percentile_rank: _merge_hits' hit_min_score and the photo/video interleave
    both assume a rank-percentile score, and the raw RRF value is not one.
    DINO's weight is scaled by its coverage, so a half-done backfill neither
    breaks the query nor lets DINO dominate a ranking it can only half see.
    """
    n = len(clip_sims)
    routes = [("clip", SIMILAR_CLIP_WEIGHT, clip_sims, np.ones(n, dtype=bool))]
    info: dict = {"fusion": "clip_only", "dino_coverage": None}
    if dino_sims is not None and dino_found is not None:
        coverage = float(dino_found.mean()) if n else 0.0
        info["dino_coverage"] = round(coverage, 4)
        routes.append(("dino", SIMILAR_DINO_WEIGHT * coverage, dino_sims, dino_found))
    fused, used = _weighted_rrf(routes)
    if fused is None:
        return np.zeros(n, dtype=np.float64), info
    if len(used) > 1:
        info["fusion"] = "weighted_rrf"
    return util.percentile_rank(fused), info


def _similar_frame_scores(clip_key: str, clip_vec: np.ndarray, dino_key: str | None,
                          dino_vec: np.ndarray | None) -> tuple[np.ndarray | None, dict]:
    """Per-frame similarity for _video_results (aligned to video_frame_matrix(clip_key))."""
    vids, ts, matrix = video_frame_matrix(clip_key)
    if not matrix.shape[0] or matrix.shape[1] != clip_vec.shape[0]:
        return None, {"fusion": "clip_only", "dino_coverage": None}
    dino_sims = dino_found = None
    if dino_key and dino_vec is not None:
        dino_sims, dino_found = _dino_sims((vids, ts), dino_key, dino_vec, scope="frame")
    return _fuse_clip_dino(matrix @ clip_vec, dino_sims, dino_found)


def _frame_dino_warning(info: dict, dino_key: str | None) -> str | None:
    coverage = info.get("dino_coverage")
    if not dino_key or coverage is None or coverage >= 0.999:
        return None
    return tr("影片幀的 {key} 視覺向量仍在補建；目前覆蓋 {coverage}，"
              "影片部分已自動降低 DINO 權重。",
              key=dino_key, coverage=f"{coverage:.0%}")


def _fused_image_similarity(image_id: int, clip_key: str, ids: list[int],
                            clip_matrix: np.ndarray) -> tuple[
                                np.ndarray | None, dict[int, dict], list[str]]:
    """Fuse CLIP semantics and DINO visual structure with weighted RRF.

    Raw cosine values from the two models are not calibrated to each other,
    so adding them is unstable. RRF only depends on each model's ordering.
    DINO gets the larger share when fully indexed (SIMILAR_DINO_WEIGHT vs
    SIMILAR_CLIP_WEIGHT), while its weight automatically shrinks during a
    partial backfill. With DINO disabled or unavailable this becomes ordinary
    CLIP similarity.
    """
    from . import visual_model

    if not ids:
        return None, {}, []
    warnings: list[str] = []
    not_self = np.asarray(ids, dtype=np.int64) != image_id
    routes: list[tuple[str, float, np.ndarray, np.ndarray]] = []

    clip_query = db.query(
        "SELECT vector FROM embeddings WHERE image_id=? AND model=?",
        (image_id, clip_key))
    if clip_query:
        qvec = util.from_f32_blob(clip_query[0]["vector"])
        if clip_matrix.shape[1] == qvec.shape[0]:
            routes.append(("clip", SIMILAR_CLIP_WEIGHT, clip_matrix @ qvec, not_self))

    dino_key = visual_model.active_key()
    if dino_key:
        dino_query = db.query(
            "SELECT vector FROM embeddings WHERE image_id=? AND model=?",
            (image_id, dino_key))
        if dino_query:
            qvec = util.from_f32_blob(dino_query[0]["vector"])
            dino_sims, dino_found = _dino_sims(ids, dino_key, qvec, scope="image")
            dino_coverage = float(dino_found.mean())
            routes.append(("dino", SIMILAR_DINO_WEIGHT * dino_coverage,
                           dino_sims, dino_found & not_self))
            if dino_coverage < 0.999:
                warnings.append(
                    tr("{key} 視覺向量仍在補建；目前覆蓋 {coverage}，"
                       "融合已自動降低 DINO 權重。",
                       key=dino_key, coverage=f"{dino_coverage:.0%}"))
        else:
            warnings.append(
                tr("這張圖片尚無 {key} 向量；本次相似影像暫時只使用 CLIP。",
                   key=dino_key))

    final, used = _weighted_rrf(routes)
    if final is None:
        return None, {}, warnings
    final[~not_self] = 0.0
    fusion = "weighted_rrf" if len(used) > 1 else f"{used[0][0]}_only"
    details: dict[int, dict] = {}
    for i in np.flatnonzero(not_self):
        detail = {"fusion": fusion}
        for name, weight, ranks, sims in used:
            if ranks[i]:
                detail[f"{name}_rank"] = int(ranks[i])
                detail[f"{name}_cosine"] = round(float(sims[i]), 4)
                detail[f"{name}_weight"] = round(weight, 3)
        details[int(ids[i])] = detail
    return final, details, warnings


# ---------- video results ----------

# Within this much of a segment's best score, two frames are answering the
# question equally well and the choice between them is free — so spend it on
# the one that is in focus. Wider than this and the sharper frame is genuinely
# a worse answer, and the thumbnail would stop matching what was searched for.
REP_SCORE_SLACK = 0.02
# A moment's searchable frame sits within this of the moment (frame_capture.SNAP_SEC).
MOMENT_SNAP_SEC = 0.1


def _moment_times() -> dict[int, list[float]]:
    from . import video_bookmarks
    try:
        return video_bookmarks.moment_times()
    except Exception:       # the representative frame is cosmetic; never fail a search on it
        return {}


def _moment_frame_mask(vids: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """「只搜時刻收藏」:對齊 video_frame_matrix 的布林遮罩,True = 這一幀就是某個
    收藏的那一刻(moment_sync 補的幀,或收藏時吸附到的既有幀,都在 MOMENT_SNAP_SEC 內)。
    矩陣照 video_id, ts 排好,所以每支有收藏的影片只是一段 searchsorted。
    收藏還在排隊補幀的(moment_sync 還沒跑到)暫時搜不到。"""
    mask = np.zeros(len(vids), dtype=bool)
    for vid, times in _moment_times().items():
        lo = int(np.searchsorted(vids, vid, side="left"))
        hi = int(np.searchsorted(vids, vid, side="right"))
        if hi <= lo:
            continue
        marks = np.asarray(times, dtype=np.float64)
        gaps = np.abs(ts[lo:hi, None] - marks[None, :]).min(axis=1)
        mask[lo:hi] = gaps <= MOMENT_SNAP_SEC + 1e-6
    return mask


def _frame_rows(vids: np.ndarray, ts: np.ndarray,
                model_key: str | None = None) -> np.ndarray:
    """Row of each (video_id, ts) in the frame matrix, -1 when it is not there.

    The matrix is read back ``ORDER BY video_id, ts``, so this is two binary
    searches rather than a {(vid, ts): row} dict — the dict would be as large as
    the library and would have to be rebuilt on every invalidation, while a
    query only ever asks about the few hundred frames it actually ranked.
    """
    all_vids, all_ts, _ = video_frame_matrix(model_key)
    rows = np.full(len(vids), -1, dtype=np.int64)
    if len(all_vids) == 0:
        return rows
    lo = np.searchsorted(all_vids, vids, side="left")
    hi = np.searchsorted(all_vids, vids, side="right")
    for k in range(len(vids)):
        a, b = int(lo[k]), int(hi[k])
        if a >= b:
            continue
        j = a + int(np.searchsorted(all_ts[a:b], ts[k]))
        if j < b and all_ts[j] == ts[k]:
            rows[k] = j
    return rows


def _frame_vectors(vids: np.ndarray, ts: np.ndarray,
                   model_key: str | None = None) -> np.ndarray:
    """The frame vectors behind a hit list, aligned to it row for row.

    A frame that cannot be found gets a zero vector rather than being dropped:
    a zero vector is at cosine 0 from everything, so it is never called a
    duplicate and never makes anything else one. "No vector" has to mean "no
    opinion" here, or a frame the matrix has forgotten would quietly change
    which hits survive.
    """
    _, _, matrix = video_frame_matrix(model_key)
    out = np.zeros((len(vids), matrix.shape[1] if matrix.size else 1),
                   dtype=np.float32)
    rows = _frame_rows(vids, ts, model_key)
    found = rows >= 0
    if found.any():
        out[found] = matrix[rows[found]]
    return out


def _drop_near_duplicate_hits(frames: list[tuple[float, float, int]],
                              vectors: np.ndarray,
                              threshold: float) -> list[tuple[float, float, int]]:
    """One shot is one hit, however many times it scored well.

    Entries are ``(ts, score, row)``, one per *segment* — the segment's
    best-scoring frame stands for it. Greedy from the best score down, so the
    survivor of a group is the highest-scoring one, which is the user's rule
    verbatim. Deliberately compares every kept entry, not just the previous
    one: the case this exists for is "the same room again three minutes later",
    which any time-based rule (merge_gap_sec, the sampler's own adjacent-frame
    de-duplication) is blind to by construction.
    """
    kept: list[tuple[float, float, int]] = []
    kept_rows: list[int] = []
    for frame in sorted(frames, key=lambda f: -f[1]):
        v = vectors[frame[2]]
        if kept_rows and float(np.max(vectors[kept_rows] @ v)) > threshold:
            continue
        kept.append(frame)
        kept_rows.append(frame[2])
    return kept


def _merge_hits(vids: np.ndarray, ts: np.ndarray, scores: np.ndarray,
                gap: float, top_k: int, min_score: float,
                sharpness: dict[tuple[int, float], float] | None = None,
                vectors: np.ndarray | None = None,
                dedup_cosine: float = 1.0,
                moments: dict[int, list[float]] | None = None) -> dict:
    """Group the top hit frames into per-video segments: within a video,
    frames sorted by ts and split whenever the gap exceeds `gap` seconds.
    Returns {video_id: {"best": float, "segments": [{start,end,score,rep_ts}]}}
    with segments sorted by score desc. A segment's score is its max frame
    score; rep_ts is that max frame's timestamp (used as the playback start).

    ``sharpness`` (from ``video_frame_sharpness``) only ever breaks a tie: among
    the frames within ``REP_SCORE_SLACK`` of the segment's best score, the
    sharpest one becomes rep_ts. The segment's score is untouched — this
    chooses which frame *represents* a hit, never whether it is one. Frames
    indexed before the column existed are missing from the dict and simply lose
    the tiebreak, so an old library keeps exactly today's behaviour.

    ``moments`` (video_id -> 時刻收藏的時間) wins that same tie before sharpness
    does: a frame the user picked by hand is the best picture of that stretch
    there is (使用者 2026-10-05). Same rule — score untouched, ties only.

    ``vectors`` (aligned to the input arrays, from ``_frame_vectors`` or the
    ranked matrix itself) plus ``dedup_cosine`` collapse a video's visually
    near-identical hits down to the best-scoring one. ``dedup_cosine`` of 1.0 —
    the default — is off. It runs on **whole segments, after they are cut**, not
    on loose frames: dropping frames first would shrink a near-still shot's own
    span to the two-second minimum, and the shots this exists for are exactly
    the ones whose span the user is about to play."""
    if len(scores) == 0:
        return {}
    eligible = np.flatnonzero(scores >= min_score)
    global_top = list(np.argsort(-scores)[:top_k])
    # A global top-k can be monopolized by one long/highly repetitive video.
    # Always include each eligible video's best frame so an indexed video does
    # not become impossible to find merely because another video has more hits.
    best_by_video: dict[int, int] = {}
    for i in eligible:
        vid = int(vids[i])
        if vid not in best_by_video or scores[i] > scores[best_by_video[vid]]:
            best_by_video[vid] = int(i)
    order = list(dict.fromkeys([*global_top, *best_by_video.values()]))
    by_video: dict[int, list[tuple[float, float, int]]] = {}
    for i in order:
        if scores[i] < min_score:
            continue
        by_video.setdefault(int(vids[i]), []).append(
            (float(ts[i]), float(scores[i]), int(i)))
    dedup = vectors is not None and dedup_cosine < 1.0
    marks = moments or {}
    out: dict[int, dict] = {}
    for vid, frames in by_video.items():
        frames.sort()                       # by ts
        segments = []
        cur = [frames[0]]
        for frame in frames[1:]:
            if frame[0] - cur[-1][0] <= gap:
                cur.append(frame)
            else:
                segments.append(cur)
                cur = [frame]
        segments.append(cur)
        seg_dicts = []
        seg_keys = []               # (rep_ts, score, row) — one entry per segment
        seg_sizes = []
        for seg in segments:
            best = max(seg, key=lambda f: f[1])
            best_t, best_s = best[0], best[1]
            if (sharpness or marks) and len(seg) > 1:
                near = [f for f in seg if f[1] >= best_s * (1.0 - REP_SCORE_SLACK)]
                if len(near) > 1:
                    best_t = max(near, key=lambda f: (
                        any(abs(f[0] - m) <= MOMENT_SNAP_SEC for m in marks.get(vid, ())),
                        (sharpness or {}).get((vid, f[0]), -1.0)))[0]
            start = seg[0][0]
            end = max(seg[-1][0], start) + min(gap, 2.0)   # pad so a 1-frame hit isn't 0s
            seg_dicts.append({"start": round(start, 2), "end": round(end, 2),
                              "score": round(best_s, 4), "rep_ts": float(best_t)})
            seg_keys.append((float(best_t), float(best_s), int(best[2])))
            seg_sizes.append(len(seg))
        keep = list(range(len(seg_dicts)))
        if dedup and len(seg_dicts) > 1:
            survivors = {k[2] for k in
                         _drop_near_duplicate_hits(seg_keys, vectors, dedup_cosine)}
            keep = [j for j in keep if seg_keys[j][2] in survivors]
        chosen = [seg_dicts[j] for j in keep]
        chosen.sort(key=lambda d: -d["score"])
        out[vid] = {"best": chosen[0]["score"], "segments": chosen,
                    "frames": sum(seg_sizes[j] for j in keep)}
    return out


def _video_frame_tag_scores(model_key: str, matrix: np.ndarray, tag_id: int,
                            vids: np.ndarray | None = None,
                            ts: np.ndarray | None = None) -> np.ndarray:
    """Canonical image-equivalent tag scoring plus frame-label overrides.

    Descendants are max-combined exactly like image tags. Multiprompt,
    zero-shot/classifier blending and exact classifier-model matching all live
    in classifiers.score_semantic_vectors, so image and video behavior cannot
    silently diverge again.
    """
    from . import classifiers
    out = np.zeros(matrix.shape[0], dtype=np.float64)
    descendants = db.tag_descendants(tag_id)
    for descendant in descendants:
        scores = classifiers.score_semantic_vectors(
            descendant, model_key, matrix, entity_ids=vids, frame_ts=ts)
        if scores is not None:
            out = np.maximum(out, scores)

    if vids is not None and ts is not None and len(vids) == len(out):
        placeholders = ",".join("?" * len(descendants))
        rows = db.query(
            f"SELECT video_id, ts, value FROM frame_labels "
            f"WHERE tag_id IN ({placeholders}) AND value IN (1,-1)",
            tuple(descendants))
        explicit: dict[tuple[int, float], int] = {}
        # A positive descendant wins over a negative sibling for its parent.
        for row in rows:
            key = (int(row["video_id"]), float(row["ts"]))
            explicit[key] = max(explicit.get(key, -1), int(row["value"]))
        for i, (video_id, frame_ts) in enumerate(zip(vids, ts)):
            value = explicit.get((int(video_id), float(frame_ts)))
            if value is not None:
                out[i] = 1.0 if value == 1 else 0.0
    return out


def _video_results(model_key: str, q: str | None, similar_vec: np.ndarray | None,
                   require: list[int], any_of: list[int], exclude: list[int],
                   threshold: float, dirs: list[int] | None, name_like: str | None,
                   match_mode: str,
                   album_videos: set[int] | None,
                   person_ids: list[int] | None = None,
                   person_count: str | None = None,
                   exposure=None,
                   browse_sort: str | None = None,
                   ocr_videos: dict[int, dict] | None = None,
                   similar_frame_scores: np.ndarray | None = None,
                   moments_only: bool = False) -> tuple[list[tuple[int, bool, float]], dict[int, dict]]:
    """Returns (entries, items). entries = [(video_id, is_hard, sort_score)];
    items = {video_id: item dict}. Recall-first tag filtering identical to
    images; videos have no taken_at so the date predicate doesn't restrict
    them. album_videos: the album filter's video ids (None = no album filter).
    ocr_videos: ocr_index.video_hits() — the 圖中文字 filter (None = no filter);
    with no other ranking signal the matched frames become the segments.
    similar_frame_scores: 找相似已經算好的逐幀分數(_similar_frame_scores,CLIP/DINO
    融合後的百分位),對齊 video_frame_matrix(model_key);有給就取代 similar_vec。
    moments_only:只看時刻收藏的那幾幀 —— 沒有收藏的影片不是候選,命中片段、
    標籤分數都只從收藏幀來(其餘幀的分數照全庫算好再遮掉,門檻和平常同一把尺)。"""
    from . import classifiers, video as video_mod
    if album_videos is not None and not album_videos:
        return [], {}
    tag_ids_needed = set(require) | set(any_of) | set(exclude)
    needs_vectors = bool(q or similar_vec is not None or similar_frame_scores is not None
                         or tag_ids_needed)
    preview_column = ""
    moment_mask = None
    if needs_vectors or moments_only:
        if needs_vectors:
            vids, ts, matrix = video_frame_matrix(model_key)
        else:
            # 收藏瀏覽要比對幀的時間，純時間比對不需讀取向量。
            frames = db.query(
                f"""SELECT f.video_id, f.ts FROM video_frames f
                    JOIN videos v ON v.id = f.video_id
                    WHERE v.missing=0 AND f.model=? AND {db.not_reference_frame("f")}
                    ORDER BY f.video_id, f.ts""", (model_key,))
            vids = np.array([r["video_id"] for r in frames], dtype=np.int64)
            ts = np.array([r["ts"] for r in frames], dtype=np.float64)
        if not len(vids):
            return [], {}
        moment_mask = _moment_frame_mask(vids, ts) if moments_only else None
        if moment_mask is not None and not moment_mask.any():
            return [], {}
        frame_ids, first_positions = np.unique(vids, return_index=True)
        preview_times = {int(v): float(ts[i]) for v, i in zip(frame_ids, first_positions)}
    else:
        # (video_id, ts, model) already has an index. Stop at the first eligible frame.
        preview_column = f""", (SELECT f.ts FROM video_frames f
                             WHERE f.video_id=v.id AND f.model=? AND {db.not_reference_frame("f")}
                             ORDER BY f.ts LIMIT 1) AS preview_ts"""
    vrows = {r["id"]: r for r in db.query(
        f"""SELECT id, path, directory_id, duration, mtime, indexed_at, play_status,
                   vcodec, acodec, width, height {preview_column}
            FROM videos v WHERE missing=0 ORDER BY v.id""",
        (model_key,) if preview_column else ())}
    if preview_column:
        preview_times = {vid: float(r["preview_ts"]) for vid, r in vrows.items()
                         if r["preview_ts"] is not None}
    cand = [vid for vid in set(int(v) for v in preview_times) if vid in vrows]
    if dirs:
        dirset = set(dirs)
        cand = [vid for vid in cand if vrows[vid]["directory_id"] in dirset]
    if name_like:
        nl = name_like.lower()
        cand = [vid for vid in cand if nl in vrows[vid]["path"].lower()]
    if album_videos is not None:
        cand = [vid for vid in cand if vid in album_videos]
    if person_ids:
        from . import face as face_mod
        person_videos = face_mod.person_video_ids(person_ids)
        cand = [vid for vid in cand if vid in person_videos]
    count_videos = _person_count_video_ids(person_count)
    if count_videos is not None:
        cand = [vid for vid in cand if vid in count_videos]
    if exposure is not None:
        # NudeNet 裸露篩選:三態(無/有露點、全裸)以整支影片最露的那一幀為準,
        # 舊的程度/部位篩選才是任一取樣幀符合就算(見 nudenet_index.video_ids)。
        from . import nudenet_index
        exposed_videos = nudenet_index.video_ids(exposure)
        cand = [vid for vid in cand if vid in exposed_videos]
    if ocr_videos is not None:
        cand = [vid for vid in cand if vid in ocr_videos]
    if moment_mask is not None:
        moment_videos = set(int(v) for v in vids[moment_mask])
        cand = [vid for vid in cand if vid in moment_videos]
    if not cand:
        return [], {}
    cand_set = set(cand)

    # per-frame semantic score (for ranking + segment merge)
    frame_scores = None
    if q:
        frame_scores = _semantic_scores(model_key, matrix, q)
    elif similar_frame_scores is not None and len(similar_frame_scores) == matrix.shape[0]:
        frame_scores = similar_frame_scores
    elif similar_vec is not None:
        frame_scores = util.percentile_rank(matrix @ similar_vec)
    # One indexed frame is necessarily the best available frame.  A raw
    # percentile rank has no spread at N=1 and returns zero, which used to
    # make small/new video libraries fail the hit threshold entirely.
    if frame_scores is not None and len(frame_scores) == 1:
        frame_scores = np.ones(1, dtype=np.float64)
    if frame_scores is not None and moment_mask is not None:
        frame_scores = np.where(moment_mask, frame_scores, -1.0)

    hits = {}
    cover_times = {}
    if frame_scores is not None:
        vcfg = video_mod.config()
        hits = _merge_hits(vids, ts, frame_scores,
                           gap=float(vcfg["merge_gap_sec"]),
                           top_k=int(vcfg["hit_top_k"]),
                           min_score=float(vcfg["hit_min_score"]),
                           sharpness=video_frame_sharpness(model_key),
                           moments=_moment_times(),
                           vectors=matrix,
                           dedup_cosine=float(vcfg["hit_dedup_cosine"]))
    else:
        from . import video_bookmarks
        try:
            cover_times = video_bookmarks.cover_times()
        except Exception:
            pass

    # tag filtering over candidate videos (recall-first, same as images)
    hard_set, soft_set = cand_set, set()
    tag_rank: dict[int, float] | None = None      # 純標籤搜尋時,影片照標籤信心排序
    if tag_ids_needed:
        cand_list = list(cand)
        candidate_pos = {vid: j for j, vid in enumerate(cand_list)}
        per_video_tag: dict[int, np.ndarray] = {}
        for t in tag_ids_needed:
            fs = _video_frame_tag_scores(model_key, matrix, t, vids, ts)
            arr = np.zeros(len(cand_list), dtype=np.float64)
            pos = candidate_pos
            # per-video max over its frames
            best: dict[int, float] = {}
            for k, vid in enumerate(vids):
                vid = int(vid)
                if moment_mask is not None and not moment_mask[k]:
                    continue
                if vid in pos and fs[k] > best.get(vid, -1):
                    best[vid] = fs[k]
            for vid, j in pos.items():
                arr[j] = best.get(vid, 0.0)
            per_video_tag[t] = arr
        hard, soft = apply_tag_filters(cand_list, require, any_of, exclude,
                                       threshold, per_video_tag,
                                       match_mode=match_mode,
                                       tag_thresholds=_gate_thresholds(tag_ids_needed))
        hard_set, soft_set = hard & cand_set, soft & cand_set
        if frame_scores is None and (require or any_of):
            ranking = _combined_tag_ranking(per_video_tag, require, any_of, len(cand_list))
            tag_rank = {vid: float(ranking[j]) for vid, j in candidate_pos.items()}

    entries: list[tuple[int, bool, float]] = []
    items: dict[int, dict] = {}
    for vid in cand:
        if vid not in hard_set and vid not in soft_set:
            continue
        is_hard = vid in hard_set
        row = vrows[vid]
        h = hits.get(vid)
        if frame_scores is not None:
            if h is None:
                continue                       # searched but no hit segment → drop
            sort_score = h["best"]
            segments = h["segments"]
            rep_ts = segments[0]["rep_ts"]
        elif tag_rank is not None:
            # 只有標籤條件(沒有 q / 相似圖):照片是用標籤信心(0~1)排,影片也要用同一把尺;
            # 不然 mtime(epoch 秒)會讓影片永遠排在所有照片前面,而且每個標籤的第一名都是同一支最新影片。
            sort_score = tag_rank[vid]
            segments = []
            rep_ts = cover_times.get(vid, preview_times[vid])
        elif ocr_videos is not None:
            # 只有文字條件:依辨識信心排,命中的幀就是片段。
            sort_score = ocr_videos[vid]["score"]
            segments = ocr_videos[vid]["segments"]
            rep_ts = ocr_videos[vid]["rep_ts"]
        else:
            # browse: recency, same epoch-seconds scale as the image branch so the
            # two media types interleave correctly. 影片沒有 taken_at(EXIF 是
            # 照片的東西),所以 sort="taken" 對影片就是 mtime —— 這不是退而求
            # 其次,是影片本來就只有檔案時間這一個「拍攝時間」的代理。
            sort_score = row["mtime"] or 0
            if browse_sort == "added":
                sort_score = _iso_epoch(row["indexed_at"])
                if sort_score is None:
                    sort_score = row["mtime"] or 0
            segments = []
            rep_ts = cover_times.get(vid, preview_times[vid])
        entries.append((vid, is_hard, float(sort_score)))
        items[vid] = util.video_card(
            row,
            rep_ts=rep_ts,
            segments=segments,
            mtime=row["mtime"],
            score=round(sort_score, 4) if frame_scores is not None else None,
            explain={"semantic": round(sort_score, 4) if frame_scores is not None else None,
                     "low_confidence": not is_hard},
        )
        # Video-level intersections may be supported by different frames. A
        # ranking/preview timestamp is not evidence for their conjunction.
        filter_kinds = []
        if tag_ids_needed:
            filter_kinds.append("tags")
        if person_ids:
            filter_kinds.append("person")
        if person_count:
            filter_kinds.append("person_count")
        if exposure is not None:
            filter_kinds.append("exposure")
        if ocr_videos is not None:
            filter_kinds.append("ocr")
        representative = ("semantic" if frame_scores is not None else
                          "ocr" if ocr_videos is not None and tag_rank is None else "preview")
        if representative == "preview":
            items[vid]["cover_ts"] = cover_times.get(vid)
            items[vid]["preview_ts"] = preview_times[vid]
        items[vid]["evidence"] = {
            "scope": "video_contains" if filter_kinds else
                     "sampled_frame" if frame_scores is not None else "preview",
            "filter_kinds": filter_kinds,
            "representative": representative,
            "jump_ts": rep_ts if representative != "preview" else None,
            "all_filters_at_jump": not filter_kinds and frame_scores is not None,
            "low_confidence": not is_hard,
        }
        if ocr_videos is not None:
            items[vid]["explain"]["ocr"] = {"score": ocr_videos[vid]["score"],
                                            "lines": ocr_videos[vid]["lines"],
                                            "ts": ocr_videos[vid]["rep_ts"]}
        if tag_ids_needed:
            gates = {str(t): classifiers.gate_explanation(
                t, float(per_video_tag[t][candidate_pos[vid]]),
                info=search_context.gate_info(t))
                     for t in tag_ids_needed if t in per_video_tag}
            items[vid]["explain"]["gates"] = gates
            if len(gates) == 1:
                items[vid]["explain"].update(next(iter(gates.values())))
    return entries, items


# ---------- 純瀏覽排序 ----------

# 使用者可以選的瀏覽排序。"file"(檔案時間)是不選時的預設,不接受從外面傳入
# —— 傳 None 就是它,多一個同義詞只是多一種寫錯的方式。
BROWSE_SORTS = ("taken", "added")


def _iso_epoch(raw: str | None) -> float | None:
    """ISO 字串 → epoch 秒;解析不了就回 None(呼叫端會退回 mtime)。

    ``taken_at`` 是 EXIF 來的、刻意不帶時區的字串(見 hashing.extract_taken_at),
    代表拍攝當地的牆上時間;補上系統目前時區(而非 UTC)才能與檔案 ``mtime`` 落在
    同一把時間尺上,也不會在 Windows 上對 1970 年以前的日期擲出 OSError。
    ``indexed_at`` 則本身就帶 UTC 時區,不受影響。
    """
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return ts.timestamp()


def _browse_sort_values(sort: str | None, rows: list | None = None) -> dict[int, float]:
    """{image_id: 排序用的 epoch 秒},一律新到舊(呼叫端用 -score 排)。

    退回 mtime 而不是丟到最後:沒有 EXIF 的照片(截圖、掃描檔、轉存檔)在很多
    圖庫裡是多數,把它們全部沉底等於讓「拍攝時間」這個選項變成不能用。
    """
    if rows is None:
        rows = db.query(
            "SELECT id, mtime, taken_at, indexed_at FROM images WHERE missing=0")
    out: dict[int, float] = {}
    for r in rows:
        value = None
        if sort == "taken":
            value = _iso_epoch(r["taken_at"])
        elif sort == "added":
            value = _iso_epoch(r["indexed_at"])
        out[r["id"]] = value if value is not None else float(r["mtime"] or 0.0)
    return out


# ---------- main search ----------

# ---------- 文字＋圖:文字決定誰有資格,圖決定順序 ----------
#
# 搜尋條件同時有語意文字與圖時,文字只篩候選、相似度排序(使用者 2026-09-28 選的 b,
# 2026-10-03 擴到 /api/search 與截圖)。候選怎麼切(2026-10-03 取代固定 500 筆):
#
# 固定筆數在兩個方向都錯 —— 寬泛的詞(「海邊」在大圖庫有幾千張)會把真正最像的那張
# 切掉,冷門的詞(只有幾十張)會硬湊幾百張無關的進來,而其中剛好很像的會排第一。
# 所以改看「這張和這句話的分數,在整個圖庫裡突不突出」:對每句話算全庫的 CLIP 餘弦,
# 用中位數與 MAD(中位絕對偏差)做穩健 z 分數。大部分的圖和一句話無關,它們構成分布的
# 主體,中位數/MAD 就是在量這個「雜訊」;真的對上的圖是右側的離群值。用穩健統計而不是
# 平均/標準差,是因為寬泛的詞會讓很多張一起偏高,平均與標準差會被拉著走,門檻跟著上移。
# 3σ 是離群值的慣用界線:常態雜訊只有約 0.1% 過得去,寬泛的詞自然收得多、冷門的收得少。
#
# - z ≥ 3:明顯對上 → 候選,照相似排。
# - 2 ≤ z < 3:可能相關 → 只在探索模式收,排在所有明顯對上的後面(low_confidence),
#   和標籤的「低於門檻但可能相關」是同一個觀念。
# - 兩段加起來不到 TEXT_MIN_POOL 時(抽象的詞,沒有任何圖突出),文字前幾名補進
#   「可能相關」,結果不會整個消失;嚴格模式不補。
# - 多句(逗號分隔)是「且」:每句各算 z,取最小的那句。影片取最突出的那一幀,
#   一幀要同時滿足每一句。
TEXT_Z_HARD = 3.0
TEXT_Z_SOFT = 2.0
TEXT_MIN_POOL = 50
_MAD_TO_SIGMA = 1.4826          # 常態分布下 MAD × 1.4826 = 標準差


class CandidateScope(NamedTuple):
    """圖庫條件篩出來的候選。soft_* 是「可能相關」:有資格出現,但排在其他候選之後。"""
    images: set[int]
    videos: set[int]
    soft_images: frozenset[int] | set[int] = frozenset()
    soft_videos: frozenset[int] | set[int] = frozenset()


def _robust_z(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if reference.size == 0:
        return np.zeros_like(scores)
    med = float(np.median(reference))
    scale = float(np.median(np.abs(reference - med))) * _MAD_TO_SIGMA
    if scale < 1e-9:
        scale = float(np.std(reference))
    if scale < 1e-9:
        return np.zeros_like(scores)
    return (scores - med) / scale


@search_context.reuse_inputs()
def text_match_z(model_key: str, q: str) -> tuple[dict[int, float], dict[int, float]]:
    """每張照片、每支影片和 q 有多突出:({image_id: z}, {video_id: z})。
    分布是全庫(照片＋影片幀,同一個 CLIP 空間)算的,不受其他篩選影響。"""
    subs = [s.strip() for s in _QUERY_SPLIT.split(q) if s.strip()] or [q.strip()]
    ids, matrix = embedding_matrix(model_key)
    vids, _ts, vmatrix = video_frame_matrix(model_key)
    img_z = frame_z = None
    for sub in subs:
        t = np.asarray(search_context.embed_text(model_key, sub), dtype=np.float32)
        ci = matrix @ t if matrix.shape[0] and matrix.shape[1] == t.shape[0] else np.zeros(0)
        cf = vmatrix @ t if vmatrix.shape[0] and vmatrix.shape[1] == t.shape[0] else np.zeros(0)
        reference = np.concatenate([ci, cf])
        zi, zf = _robust_z(ci, reference), _robust_z(cf, reference)
        img_z = zi if img_z is None else np.minimum(img_z, zi)
        frame_z = zf if frame_z is None else np.minimum(frame_z, zf)
    images = ({int(i): float(z) for i, z in zip(ids, img_z)}
              if img_z is not None and img_z.size else {})
    videos: dict[int, float] = {}
    if frame_z is not None and frame_z.size:
        for vid, z in zip(vids, frame_z):
            vid = int(vid)
            if z > videos.get(vid, -math.inf):
                videos[vid] = float(z)
    return images, videos


def moment_frame_z(q: str, model_key: str | None = None) -> dict[tuple[int, float], float]:
    """時刻收藏頁的畫面搜尋:每個收藏幀 (video_id, ts) 和 q 有多突出。和 text_match_z
    同一把尺 —— 分布是全庫(照片＋影片幀)算的,所以「突出」的意思和一般搜尋一樣,
    不會因為只有幾十個收藏就把最不像的那張也排成第一名。逗號分開的子句取最小(AND)。"""
    key = model_key or models.primary_model()
    vids, ts, vmatrix = video_frame_matrix(key)
    rows = np.flatnonzero(_moment_frame_mask(vids, ts))
    if not len(rows):
        return {}
    subs = [s.strip() for s in _QUERY_SPLIT.split(q) if s.strip()] or [q.strip()]
    _ids, matrix = embedding_matrix(key)
    out = None
    for sub in subs:
        t = np.asarray(search_context.embed_text(key, sub), dtype=np.float32)
        if vmatrix.shape[1] != t.shape[0]:
            return {}
        ci = matrix @ t if matrix.shape[0] and matrix.shape[1] == t.shape[0] else np.zeros(0)
        cf = vmatrix @ t
        z = _robust_z(cf[rows], np.concatenate([ci, cf]))
        out = z if out is None else np.minimum(out, z)
    return {(int(vids[r]), float(ts[r])): float(v) for r, v in zip(rows, out)}


def text_bands(entries: list[tuple], z_images: dict[int, float], z_videos: dict[int, float],
               strict: bool = False) -> tuple[set[tuple], set[tuple]]:
    """文字那一輪排好的 entries [(kind, id, is_hard, score)] → (明顯對上, 可能相關),
    元素是 (kind, id)。其他條件(標籤…)的 soft 最多只能是「可能相關」。"""
    def z(kind, eid):
        return (z_images if kind == "image" else z_videos).get(int(eid), -math.inf)

    hard = {(k, int(i)) for k, i, h, _ in entries if h and z(k, i) >= TEXT_Z_HARD}
    if strict:
        return hard, set()
    soft = {(k, int(i)) for k, i, _h, _ in entries
            if (k, int(i)) not in hard and z(k, i) >= TEXT_Z_SOFT}
    short = TEXT_MIN_POOL - len(hard) - len(soft)
    if short > 0:
        rest = sorted(((k, int(i)) for k, i, _h, _ in entries
                       if (k, int(i)) not in hard and (k, int(i)) not in soft),
                      key=lambda key: -z(*key))
        soft.update(rest[:short])
    return hard, soft


def _gate_thresholds(tag_ids: set[int]) -> dict[int, float]:
    from . import classifiers

    thresholds = {}
    for tag_id in tag_ids:
        threshold = classifiers.gate_threshold(tag_id, info=search_context.gate_info(tag_id))
        if threshold is not None:
            thresholds[tag_id] = threshold
    return thresholds


@search_context.reuse_inputs()
def search(q: str | None = None,
           similar_to: int | None = None,
           model: str | None = None,
           require: list[int] | None = None,
           any_of: list[int] | None = None,
           exclude: list[int] | None = None,
           threshold: float = DEFAULT_THRESHOLD,
           alpha: float = 0.7,
           dirs: list[int] | None = None,
           date_from: str | None = None,
           date_to: str | None = None,
           name_like: str | None = None,
           media: str | None = None,
           collection_id: int | None = None,
           collection_ids: list[int] | None = None,
           person_ids: list[int] | None = None,
           person_count: str | None = None,
           exposure=None,
           text: str | None = None,
           pose_like: dict | None = None,
           match_mode: str = "explore",
           sort: str | None = None,
           moments_only: bool = False,
           limit: int = 60,
           offset: int = 0,
           entries_only: bool = False) -> dict:
    """entries_only:只回傳排好的 {"entries": [(kind, id, is_hard, score)]},不組卡片。
    組合搜尋拿它當「圖庫條件篩出來的候選池」(composition.library_candidates)。

    text (optional): 圖中文字(OCR)。空白分隔的詞全部都要出現在同一張照片辨識出
    的文字裡(ocr_index.match);影片是任一取樣幀的文字符合就算(ocr_index.match_frames),
    符合的幀成為它的命中片段。沒有其他排序訊號時,依辨識信心排序。

    exposure (optional): a ``nudenet_index.ExposureFilter`` (or the dict form
    ``parse_filter`` accepts) — NudeNet 裸露程度與部位(胸／陰部／臀)的篩選,照片取
    最露的那個人、影片任一取樣幀符合即可;沒有姿態人物的媒體在這個篩選開著時一律
    不出現(legacy/docs/WORK-2026-09-NUDENET.md D-4)。

    pose_like (legacy/docs/PLAN-POSE-V2.md §P3, optional): {"image_id": int,
    "space": "pose2d"|"pose", "strictness": str|None} — composes with
    require/any_of/exclude via the exact same AND-intersection
    apply_tag_filters already does for tags (see extra_confidence there).
    Image-only (videos have no pose instances).

    collection_ids (optional): 相簿篩選,多本取聯集(在任一本裡)。照片與影片都
    限縮;智慧相簿照規則算成員。collection_id 是舊的單本寫法,會併進來。

    moments_only:只搜時刻收藏的那幾幀(使用者 2026-10-29)。照片整個不看,影片只
    看收藏幀,命中片段就落在收藏的那一刻;一支影片照樣一張卡。"""
    params = dict(q=q, similar_to=similar_to, model=model, require=require, any_of=any_of,
                  exclude=exclude, threshold=threshold, alpha=alpha, dirs=dirs,
                  date_from=date_from, date_to=date_to, name_like=name_like, media=media,
                  collection_id=collection_id, collection_ids=collection_ids,
                  person_ids=person_ids, person_count=person_count, exposure=exposure,
                  text=text, pose_like=pose_like, match_mode=match_mode, sort=sort,
                  moments_only=bool(moments_only))
    if entries_only:
        state = _rank(**params)
        # video_items 已經算好了(_video_results 順手組的),一起給:智慧相簿的
        # 封面要影片的代表幀與時間,不必為了三張封面把整批卡片再組一次。
        return {"entries": state["entries"], "video_items": state["video_items"]}
    # 往下捲(offset>0)沿用第一頁排好的快照,不再整份重排;offset=0 一律重算,
    # 所以每次新的搜尋都是當下的結果。見 _ranking_snapshot。
    key = _snapshot_key(params)
    state = _ranking_snapshot(key) if offset > 0 else None
    if state is None:
        state = _rank(**params)
        _store_snapshot(key, state)
    return _page(state, offset, limit)


def _rank(q: str | None = None,
          similar_to: int | None = None,
          model: str | None = None,
          require: list[int] | None = None,
          any_of: list[int] | None = None,
          exclude: list[int] | None = None,
          threshold: float = DEFAULT_THRESHOLD,
          alpha: float = 0.7,
          dirs: list[int] | None = None,
          date_from: str | None = None,
          date_to: str | None = None,
          name_like: str | None = None,
          media: str | None = None,
          collection_id: int | None = None,
          collection_ids: list[int] | None = None,
          person_ids: list[int] | None = None,
          person_count: str | None = None,
          exposure=None,
          text: str | None = None,
          pose_like: dict | None = None,
          match_mode: str = "explore",
          sort: str | None = None,
          moments_only: bool = False) -> dict:
    """排好整份結果(search 的前半):entries 加上組卡片時要用的東西。
    參數與 search 相同,說明見那裡。

    同時有語意文字 q 與相似圖 similar_to 時:文字只篩候選、相似度排序(與組合
    搜尋的 composition.library_candidates 同一條規則)—— 先只用文字排一次,用
    text_bands 切出候選,再在候選裡照相似排;「可能相關」的排在後面。"""
    params = dict(locals())         # 第一行:此時 locals() 只有參數
    from . import classifiers, video as video_mod
    text_pool = None                # (照片 ids, 影片 ids);None = 不是「文字+圖」
    text_soft: set[tuple] = set()
    if q and similar_to is not None:
        text_state = _rank(**{**params, "similar_to": None})
        z_images, z_videos = text_match_z(model or models.primary_model(), q)
        text_hard, text_soft = text_bands(text_state["entries"], z_images, z_videos,
                                          strict=match_mode == "strict")
        keys = text_hard | text_soft
        text_pool = ({i for k, i in keys if k == "image"},
                     {i for k, i in keys if k == "video"})
        q = None
    require, any_of, exclude = require or [], any_of or [], exclude or []
    person_ids = person_ids or []
    if person_count not in (None, *PERSON_COUNT_CHOICES):
        raise ValueError("person_count must be one of: 1, 2, 3+")
    if isinstance(exposure, dict):
        from . import nudenet_index
        exposure = nudenet_index.parse_filter(**exposure)
    album_ids = list(collection_ids or [])
    if collection_id:
        album_ids.append(collection_id)
    album_scope = None              # (照片 ids, 影片 ids);None = 沒有相簿篩選
    album_warnings: list[str] = []
    if album_ids:
        from . import collections as collections_mod
        album_images, album_videos, album_warnings = collections_mod.search_scope(album_ids)
        album_scope = (album_images, album_videos)
    if text_pool is not None:
        album_scope = text_pool if album_scope is None else (
            album_scope[0] & text_pool[0], album_scope[1] & text_pool[1])
    ocr_hits = ocr_video_hits = None
    if text:
        from . import ocr_index
        ocr_hits = ocr_index.match(text)     # None when the text has no terms
        if ocr_hits is not None:
            ocr_video_hits = ocr_index.video_hits(ocr_index.match_frames(text))
    model_key = model or models.primary_model()
    tag_ids_needed = set(require) | set(any_of) | set(exclude)

    # 有任何排序訊號時,相關度一定優先 —— 使用者選的排序只在「純瀏覽」時算數。
    # 這個判斷必須在 include_images 分支之外做:media=video 時整個影像分支不會
    # 跑,分支裡的 final 也就不存在,但影片一樣需要知道要照哪個欄位排。
    # exclude 不算訊號:排除只縮小結果集,不參與 _combined_tag_ranking 的分數。
    has_ranking_signal = bool(q or similar_to is not None or pose_like
                              or require or any_of or ocr_hits is not None)
    browse_sort = None if has_ranking_signal else (sort if sort in BROWSE_SORTS else None)
    # 回應要誠實:前端靠這個欄位決定排序下拉要不要停用,所以這裡報的是「實際
    # 用了什麼」,不是「使用者要了什麼」。
    sort_kind = "relevance" if has_ranking_signal else (browse_sort or "file")

    media_l = (media or "all").lower()
    include_images = media_l in ("all", "photo") and not moments_only
    include_videos = media_l in ("all", "video") and video_mod.is_enabled()
    ocr_warnings: list[str] = []
    if ocr_hits is not None:
        from . import ocr_index
        if include_images:
            unread = len(ocr_index.pending_images())
            if unread:
                ocr_warnings.append(tr("還有 {n} 張照片沒跑文字辨識,不會出現在文字搜尋結果裡。", n=unread))
        if include_videos:
            unread = len(ocr_index.pending_frames())
            if unread:
                ocr_warnings.append(tr("還有 {n} 個影片幀沒跑文字辨識,不會出現在文字搜尋結果裡。", n=unread))

    # Query vector shared by image and video ranking (so "similar to image X"
    # can surface video segments too).
    similar_vec = None
    if similar_to is not None:
        row = db.query("SELECT vector FROM embeddings WHERE image_id=? AND model=?",
                       (similar_to, model_key))
        if row:
            similar_vec = util.from_f32_blob(row[0]["vector"])

    # entries: (kind, id, is_hard, sort_score) unified across media, then one
    # global sort (hard first, score desc) — identical to the old image-only
    # hard-then-soft ordering when there are no videos.
    entries: list[tuple] = []
    index: dict[int, int] = {}
    semantic = None
    similarity_details: dict[int, dict] = {}
    similarity_warnings: list[str] = []
    tag_vecs: dict[int, np.ndarray] = {}
    pose_conf = None

    if include_images:
        matrix = None
        browse_rows = None
        if q or similar_to is not None or tag_ids_needed:
            ids, matrix = embedding_matrix(model_key)
        else:
            browse_rows = db.query(
                """SELECT i.id, i.mtime, i.taken_at, i.indexed_at
                   FROM images i JOIN embeddings e ON e.image_id=i.id
                   WHERE i.missing=0 AND e.model=? ORDER BY i.id""", (model_key,))
            ids = [r["id"] for r in browse_rows]
        if matrix is not None or pose_like:
            index = {img: i for i, img in enumerate(ids)}
        scope = set(ids)
        pred = _predicate_ids(dirs, date_from, date_to, name_like)
        if pred is not None:
            scope &= pred
        if album_scope is not None:
            scope &= album_scope[0]
        if person_ids:
            from . import face as face_mod
            scope &= face_mod.person_image_ids(person_ids)
        count_images = _person_count_image_ids(person_count)
        if count_images is not None:
            scope &= count_images
        if exposure is not None:
            from . import nudenet_index
            scope &= nudenet_index.image_ids(exposure)
        if ocr_hits is not None:
            scope &= set(ocr_hits)

        tag_vecs = _tag_vectors(ids, tag_ids_needed, model_key, matrix)
        if pose_like:
            from . import pose as pose_mod
            pose_scores = pose_mod.similarity_scores(
                pose_like["image_id"], pose_like.get("space") or "pose2d",
                pose_like.get("strictness"))
            pose_conf = np.array([pose_scores.get(i, 0.0) for i in ids], dtype=np.float64)
        hard, soft = apply_tag_filters(
            ids, require, any_of, exclude, threshold, tag_vecs,
            extra_confidence=pose_conf, match_mode=match_mode,
            tag_thresholds=_gate_thresholds(tag_ids_needed))
        hard &= scope
        soft &= scope
        if pose_like:
            hard.discard(pose_like["image_id"])
            soft.discard(pose_like["image_id"])

        if q:
            semantic = _semantic_scores(model_key, matrix, q)
        elif similar_to is not None:
            semantic, similarity_details, similarity_warnings = _fused_image_similarity(
                similar_to, model_key, ids, matrix)
            hard.discard(similar_to)
            soft.discard(similar_to)
            if semantic is None:
                hard.clear()
                soft.clear()
                similarity_warnings.append(
                    tr("這張圖片尚無目前可用的相似向量；請先完成 CLIP 或 DINO 索引。"))

        tag_conf = _combined_tag_ranking(tag_vecs, require, any_of, len(ids))

        if semantic is not None and tag_conf is not None:
            final = alpha * semantic + (1 - alpha) * tag_conf
        elif semantic is not None:
            final = semantic
        elif tag_conf is not None:
            final = tag_conf
        else:
            final = None

        if final is None and ocr_hits is not None:
            # 只有文字條件:辨識信心高的先出來。
            score_of = lambda i: float(ocr_hits[i]["score"]) if i in ocr_hits else 0.0
        elif final is None:
            browse_values = _browse_sort_values(browse_sort, browse_rows)
            score_of = lambda i: float(browse_values.get(i, 0.0))
        else:
            score_of = lambda i: float(final[index[i]]) if i in index else 0.0
        for img_id in hard:
            entries.append(("image", img_id, True, score_of(img_id)))
        for img_id in soft:
            entries.append(("image", img_id, False, score_of(img_id)))

    video_items: dict[int, dict] = {}
    if include_videos:
        similar_frame_scores = None
        if similar_vec is not None and not q:
            # 照片找相似的影片那一側,和照片同一組 CLIP/DINO 融合。
            from . import visual_model
            dino_key = visual_model.active_key()
            dino_vec = None
            if dino_key:
                row = db.query("SELECT vector FROM embeddings WHERE image_id=? AND model=?",
                               (similar_to, dino_key))
                if row:
                    dino_vec = util.from_f32_blob(row[0]["vector"])
            similar_frame_scores, frame_info = _similar_frame_scores(
                model_key, similar_vec, dino_key, dino_vec)
            note = _frame_dino_warning(frame_info, dino_key) if dino_vec is not None else None
            if note:
                similarity_warnings.append(note)
        v_entries, video_items = _video_results(
            model_key, q, similar_vec, require, any_of, exclude,
            threshold, dirs, name_like, match_mode,
            album_scope[1] if album_scope is not None else None, person_ids, person_count,
            exposure=exposure, browse_sort=browse_sort, ocr_videos=ocr_video_hits,
            similar_frame_scores=similar_frame_scores, moments_only=moments_only)
        for vid, is_hard, s in v_entries:
            entries.append(("video", vid, is_hard, s))

    if text_soft:
        # 文字只是「可能相關」的,不論相似多高都排在明顯對上文字的後面。
        entries = [(k, i, h and (k, int(i)) not in text_soft, s) for k, i, h, s in entries]
        for k, i in text_soft:
            if k == "video" and i in video_items:
                video_items[i]["explain"]["low_confidence"] = True
    # hard before soft, then score desc — same relative order images had alone.
    entries.sort(key=lambda e: (0 if e[2] else 1, -e[3]))
    warnings = list(similarity_warnings) + ocr_warnings + album_warnings
    if include_videos:
        mismatch = db.query(
            """SELECT COUNT(*) c FROM videos v
               WHERE v.missing=0
                 AND EXISTS (SELECT 1 FROM video_frames f WHERE f.video_id=v.id)
                 AND NOT EXISTS (SELECT 1 FROM video_frames f
                                 WHERE f.video_id=v.id AND f.model=?)""", (model_key,))[0]["c"]
        if mismatch:
            warnings.append(
                tr("{n} 支影片只有其他模型的取樣幀；請用目前模型 {model} 重新索引。",
                   n=mismatch, model=model_key))
    ranked_request = bool(q or similar_to is not None or tag_ids_needed or pose_like
                          or person_ids or person_count or exposure is not None
                          or ocr_hits is not None)
    return {"entries": entries, "video_items": video_items, "index": index,
            "q": q, "similar_to": similar_to, "semantic": semantic,
            "similarity_details": similarity_details, "tag_ids_needed": tag_ids_needed,
            "tag_vecs": tag_vecs, "pose_conf": pose_conf, "ocr_hits": ocr_hits,
            "ranked_request": ranked_request, "warnings": warnings,
            "match_mode": match_mode, "sort": sort_kind}


def _timeline_months(state: dict) -> list[dict]:
    """Month anchors for the complete filtered ranking, independent of paging."""
    if state["sort"] != "taken":
        return []
    images = {r["id"]: r for r in db.query(
        "SELECT id, taken_at, mtime FROM images WHERE missing=0")}
    marks = {}
    for offset, (kind, eid, _, _) in enumerate(state["entries"]):
        item = images.get(eid) if kind == "image" else state["video_items"].get(eid)
        if item is None:
            continue
        date = None
        if kind == "image" and item["taken_at"]:
            try:
                date = datetime.fromisoformat(item["taken_at"])
            except (TypeError, ValueError):
                date = None
        if date is None and item["mtime"]:
            try:
                date = datetime.fromtimestamp(float(item["mtime"]))
            except (OSError, OverflowError, ValueError):
                date = None
        if date is None:
            continue
        month = f"{date.year}-{date.month}"
        if month not in marks:
            marks[month] = {"month": month, "year": date.year, "monthNum": date.month,
                            "offset": offset}
    return list(marks.values())


def _page(state: dict, offset: int, limit: int) -> dict:
    """排好的結果 → 一頁卡片(search 的後半)。照片的路徑、評分等每頁現讀,
    所以快照裡的照片若已被移走/改過,卡片仍是現在的樣子。"""
    from . import classifiers
    entries, video_items, index = state["entries"], state["video_items"], state["index"]
    q, similar_to, semantic = state["q"], state["similar_to"], state["semantic"]
    similarity_details, tag_ids_needed = state["similarity_details"], state["tag_ids_needed"]
    tag_vecs, pose_conf, ocr_hits = state["tag_vecs"], state["pose_conf"], state["ocr_hits"]
    ranked_request = state["ranked_request"]
    total = len(entries)
    if "timeline" not in state:
        state["timeline"] = _timeline_months(state)
    page = entries[offset:offset + limit]

    page_img_ids = [eid for (kind, eid, _, _) in page if kind == "image"]
    meta = util.hydrate_image_meta(page_img_ids, where="") if page_img_ids else {}
    tag_names = {}
    if tag_ids_needed:
        tag_names = {r["id"]: r["name"] for r in util.query_in_chunks(
            "SELECT id, name FROM tags WHERE id IN ({holes})", tag_ids_needed)}

    items = []
    for kind, eid, is_hard, _score in page:
        if kind == "video":
            # 快照裡的那份會被之後的頁再用,呼叫端改了卡片也不能改到它。
            items.append(copy.deepcopy(video_items[eid]))
            continue
        m = meta.get(eid)
        if m is None:
            continue
        i = index.get(eid)
        explain = {"low_confidence": not is_hard}
        if q and semantic is not None and i is not None:
            explain["semantic"] = round(float(semantic[i]), 4)
        elif similar_to is not None and semantic is not None and i is not None:
            explain["similarity"] = round(float(semantic[i]), 4)
            explain.update(similarity_details.get(eid, {}))
        if tag_ids_needed and i is not None:
            explain["tags"] = {tag_names.get(t, str(t)): round(float(tag_vecs[t][i]), 4)
                               for t in tag_ids_needed if t in tag_vecs}
            gate_details = {
                tag_names.get(t, str(t)): classifiers.gate_explanation(
                    t, float(tag_vecs[t][i]), info=search_context.gate_info(t))
                for t in tag_ids_needed if t in tag_vecs
            }
            explain["gates"] = gate_details
            if len(gate_details) == 1:
                explain.update(next(iter(gate_details.values())))
        if pose_conf is not None and i is not None:
            explain["pose_like"] = round(float(pose_conf[i]), 4)
        if ocr_hits is not None and eid in ocr_hits:
            explain["ocr"] = ocr_hits[eid]
        items.append(util.image_card(
            m,
            score=round(float(_score), 4) if ranked_request else None,
            explain=explain,
        ))
    return {"total": total, "items": items, "match_mode": state["match_mode"],
            "score_kind": "ranking_score", "sort": state["sort"],
            "warnings": list(state["warnings"]), "timeline": state["timeline"],
            "next_offset": min(offset + limit, total)}


def similar_visual(image_id: int, limit: int = 60) -> dict:
    """Pure image-image visual similarity over the DINOv2 space (docs/
    PLAN-VISUAL-SIMILARITY.md) — the "看起來像" counterpart to the CLIP
    "整體相似" (semantic) path, kept entirely separate so both can be
    compared side by side.

    No text, no tags, no threshold: rank the whole library by cosine against
    the query image's DINOv2 vector (already L2-normalized → dot product),
    drop the query itself, return the top `limit`. Returns a `message` (and
    empty items) when the query image or the library hasn't been embedded in
    the visual space yet, so the UI can prompt a one-time backfill instead of
    silently showing nothing."""
    from . import visual_model
    key = visual_model.active_key()
    if key is None:
        return {"total": 0, "items": [],
                "message": tr("DINOv2 目前關閉；相似影像會改用 CLIP。")}
    ids, matrix = embedding_matrix(key)
    if matrix.shape[0] == 0:
        return {"total": 0, "items": [],
                "message": tr("尚未建立視覺相似索引,請到 Settings 建立(或重新掃描)。")}
    row = db.query("SELECT vector FROM embeddings WHERE image_id=? AND model=?",
                   (image_id, key))
    if not row:
        return {"total": 0, "items": [],
                "message": tr("這張圖還沒有視覺相似向量,請到 Settings 建立視覺索引。")}
    qvec = util.from_f32_blob(row[0]["vector"])
    scores = matrix @ qvec
    order = np.argsort(-scores)
    ranked = [i for i in order if ids[i] != image_id][:limit]
    if not ranked:
        return {"total": 0, "items": []}
    picked_ids = [ids[i] for i in ranked]
    meta = util.hydrate_image_meta(
        picked_ids, "id, path, width, height, taken_at, rating", where="")
    items = []
    for i in ranked:
        m = meta.get(ids[i])
        if m is None:
            continue
        score = round(float(scores[i]), 4)
        items.append(util.image_card(
            m, score=score, explain={"visual_cosine": score, "space": "visual", "model": key}))
    return {"total": len(items), "items": items}


# ---------- the visual neighborhood (multi-axis similarity) ----------

NEIGHBORHOOD_AXES = axis_registry.neighborhood_axes()
DEFAULT_NEIGHBORHOOD_WEIGHTS = {"overall": 1.0}

# What an axis is *for* in one query. "similar" is the original behaviour: the
# axis ranks. The other two never rank -- they decide which candidates are
# allowed to be ranked at all:
#
#   lock    keep only what this axis already agrees with ("pose stays like this")
#   differ  drop what this axis agrees with              ("but not these clothes")
#
# A weight cannot express either. Weighting pose up does not hold the pose
# fixed, it just makes pose-similar results win -- and they arrive similar in
# every other respect too, which is the opposite of "same pose, different
# scene". `differ` is also why there are still no negative weights: reciprocal
# ranks are always positive, so a negative weight penalises everything the axis
# can see, including what it ranked last. Exclusion says the same thing and can
# be explained (D6 in legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md).
AXIS_MODES = ("similar", "lock", "differ")
MODE_NOUN = {"lock": N_("鎖定"), "differ": N_("排除")}
# Both cuts are shares of what the axis actually ranked, never absolute counts:
# an absolute floor would make a lock a silent no-op on a small library and a
# guillotine on a large one, which is the one thing a constraint must not be.
# The two modes are mirror images of one constant: at weight 1.0 a lock keeps
# the axis's most-similar 10% and a differ keeps its *least*-similar 10% -- it
# drops the top 90%. A differ that could only ever drop a quarter cannot reach
# "same scene, but a completely different pose", which is where the map's
# outward walk is supposed to end up.
LOCK_TIGHTEST = 0.10        # weight 1.0 keeps the axis's top 10%
DIFFER_WIDEST = 1.0 - LOCK_TIGHTEST   # weight 1.0 drops the axis's top 90%

# 候選的鍵。照片是 ("image", image_id);影片是 ("video", video_id, ts) ——
# 一個**幀**,不是一支影片。這是刻意的:七根軸講的必須是同一個瞬間,否則一支
# 影片可以拿第 10 幀的姿勢配第 900 幀的場景,而那個畫面在影片裡根本不存在。
# 「一支影片一張卡」是最後一步(_collapse_video_frames)才收,不是一開始就收。
CAND_IMAGE = "image"
CAND_VIDEO = "video"

# 看得見影片幀的軸。整體/姿勢/人物三根一直都是;場景、穿著程度與
# 衣著從 2026-09 起在抽樣當下就算,舊影片靠補跑接回來,所以「看不看得見」
# 要問資料(frame_capable_axes()),不是一個常數。只剩互動還沒有影片幀向量。
#
# 這個差別必須被當成「這根軸還沒看過影片」,而不是「這支影片不像」:融合時
# 影片的分母只算得到看得見影片的那幾根軸(_rrf_fuse 的 renormalize 講的正是
# 這件事——技術性缺席不該被懲罰)。否則只要使用者開了場景軸,影片就會因為一件
# 與它自身無關的事被永遠壓在所有照片下面,「包含影片」就變成一句空話。
FRAME_CAPABLE_ALWAYS = axis_registry.frame_capable_always()


def frame_capable_axes() -> tuple[str, ...]:
    """哪幾根軸**現在**看得見影片幀。

    刻意不是常數。整體/姿勢/人物三根從一開始就有幀的資料;場景與穿著程度是
    2026-09-09 才開始在抽樣時算的,舊的影片要等補跑,而補跑可以跑到一半。
    寫死成常數的話,只有兩種錯法:說有(於是每支還沒補跑的影片在那根軸上缺席,
    而缺席會被 RRF 分母當成「不像」),或說沒有(於是已經算好的向量沒有人讀)。
    問資料就沒有這個問題 —— 矩陣本來就有快取,這裡不會多一次查詢。

    衣著在原生解析度的階段 B 完成後也在這裡;目前只剩互動不在。
    """
    from . import regions, visual_model

    out = list(FRAME_CAPABLE_ALWAYS)
    key = visual_model.active_key()
    scene_recipe, _ = regions.effective_recipe(regions.AXIS_SCENE, True, True)
    if key and video_frame_region_matrix(regions.scene_space(scene_recipe),
                                         key)[2].shape[0]:
        out.append("scene")
    cover = regions.cover_spec(
        regions.effective_recipe(regions.AXIS_EXPOSURE, True, True)[0])
    if region_matrix(cover["space"], cover["model"],
                     scope="video_pose_instance")[1].shape[0]:
        out.append("exposure")
    # 衣著有六個 space,而顏色是唯一「只要有任何一個編碼器成功就一定寫得出來」
    # 的那一個(D-10 的階段 B:兩個編碼器都失敗就整組不存),所以問它最誠實。
    cloth_recipe, _ = regions.effective_recipe(regions.AXIS_CLOTHING, True, True)
    if any(region_matrix(regions.cloth_space(part, "color", cloth_recipe),
                         regions.COLOR_MODEL,
                         scope="video_pose_instance")[1].shape[0]
           for part in regions.cloth_parts(cloth_recipe)):
        out.append("clothing")
    return tuple(out)
MEDIA_CHOICES = ("all", "photo", "video")
# 給使用者看的軸名。warnings/notes 是直接顯示在畫面上的句子,不能只丟英文鍵。
AXIS_NOUN = axis_registry.axis_nouns()


def _image_cand(image_id) -> tuple:
    return (CAND_IMAGE, int(image_id))


def _frame_cand(video_id, ts) -> tuple:
    return (CAND_VIDEO, int(video_id), float(ts))


def _image_keyed(result: tuple) -> tuple:
    """把 image_id 為鍵的軸結果換成候選鍵。只看得到照片的軸共用這一段。"""
    scores, warning, meta = result
    return {_image_cand(k): v for k, v in scores.items()}, warning, meta


def _media_split(media: str | None) -> tuple[bool, bool]:
    """media → (要不要照片, 要不要影片)。與 search()/search_by_image() 同一套
    字彙,因為使用者看到的就是同一個「全部／照片／影片」切換。"""
    from . import video as video_mod

    media_l = (media or "all").lower()
    if media_l not in MEDIA_CHOICES:
        raise ValueError(tr("media 必須是 all、photo 或 video"))
    return (media_l in ("all", "photo"),
            media_l in ("all", "video") and video_mod.is_enabled())


def _constraint_cut(mode: str, weight: float,
                    ranked: dict[int, int]) -> tuple[set[int], int]:
    """The ids a constraint axis speaks about, and the rank it cut at.

    For `lock` that set is what survives; for `differ` it is what is removed.
    The weight doubles as the strength -- it is the 0-1 knob the UI already
    has, and "how much do I mean it" is the only extra thing a constraint needs
    to say. `LOCK_TIGHTEST` is a starting point, not a measured value.

    `differ` cuts a *prefix* of the ranking rather than selecting a suffix, and
    that is deliberate: the far tail of any embedding ranking is where the
    detector failures and broken crops live, so "give me the bottom 10%" would
    serve them first. Cutting a prefix leaves the whole tail and lets `overall`
    order it, so those only surface if they are genuinely similar overall. The
    resulting semantics is "at least this different", not "as different as
    possible" -- results cluster just past the boundary, which is the
    minimal-change navigation the map wants.
    """
    n = len(ranked)
    if mode == "lock":
        cut = max(1, math.ceil(n * (1.0 - (1.0 - LOCK_TIGHTEST) * weight)))
    else:
        cut = max(1, math.ceil(n * DIFFER_WIDEST * weight))
    return {cand for cand, rank in ranked.items() if rank <= cut}, cut


def _rank_map(scores: dict[int, float]) -> dict[int, int]:
    """{id: score} → {id: rank} with rank 1 = highest score."""
    return {cand: rank for rank, cand in
            enumerate(sorted(scores, key=lambda c: -scores[c]), start=1)}


def _frame_overall_vector(video_id: int, ts: float, model: str) -> np.ndarray | None:
    """一張抽樣幀在某個模型底下的整體向量。

    整體軸的 DINO 向量不住在 region 那幾張表,而是 `video_frames` 同一個瞬間的
    **第二列**(model 是 DINO 的 key)—— 所以這裡的條件是 model,不是 space。
    """
    row = db.query(
        "SELECT vector FROM video_frames WHERE video_id=? AND ts=? AND model=?",
        (int(video_id), float(ts), model))
    return util.from_f32_blob(row[0]["vector"]) if row else None


def _overall_space(include_frames: bool, centre: tuple[int, float] | None = None
                   ) -> tuple[str, str, tuple | None, list[str]]:
    """整體軸走哪個空間,以及影片幀那一側的候選矩陣。**兩種中心共用**。

    規則是 D-7,而且是全有全無的選擇:參與這次查詢的幀全部都有 DINO 才走 visual,
    否則整根軸(連照片候選都算在內)退回 CLIP,並出一則說還差幾張的 note。少數幀
    沒有向量時,它們不是排在後面而是整個從這根軸消失,於是使用者看到的是「這支
    影片在整體軸上沒有名次」—— 一句關於索引進度的話,被講成了一句關於像不像的話。

    中心是幀時多一個條件(``centre``):中心自己也要有 DINO 向量,否則沒有查詢
    向量可用。除此之外兩種中心一個字都不分岔。這不是為了整齊 —— 地圖的核心互動
    是「點一張,它就變成新的中心」,中心從一張照片挪到旁邊那張幀時如果尺換了,
    整串結果會重排一次:使用者以為自己走了一步,其實是整張地圖換了座標系。
    """
    from . import visual_model
    clip_key = models.primary_model()
    key = visual_model.active_key() or clip_key
    space = "visual" if key != clip_key else "semantic"
    notes: list[str] = []
    frames = None
    if (key != clip_key and centre is not None
            and _frame_overall_vector(centre[0], centre[1], key) is None):
        key, space = clip_key, "semantic"
        notes.append(tr("這一幀還沒有 DINO 向量,整體軸改用 CLIP 空間比對"
                        "(可在設定頁補跑影片幀的視覺軸)"))
    if include_frames:
        vids, fts, fmatrix = video_frame_matrix(clip_key)
        if fmatrix.shape[0] > 0 and key != clip_key:
            dvids, dts, dmatrix = video_frame_matrix(key)
            if dmatrix.shape[0] == fmatrix.shape[0]:
                vids, fts, fmatrix = dvids, dts, dmatrix
            else:
                missing = fmatrix.shape[0] - dmatrix.shape[0]
                key, space = clip_key, "semantic"
                notes.append(tr("包含影片時改用 CLIP 空間比對(還有 {n} 張抽樣幀"
                                "沒有 DINO 向量,可在設定頁補跑)", n=missing))
        if fmatrix.shape[0] > 0:
            frames = (vids, fts, fmatrix)
    return key, space, frames, notes


def _axis_overall(image_id: int | None = None, include_images: bool = True,
                  include_frames: bool = False, *,
                  frame: tuple[int, float] | None = None
                  ) -> tuple[dict[tuple, float], str | None, dict]:
    """Whole-frame look (photo or frame centre). DINOv2 when it is on, otherwise primary CLIP."""
    key, space, frames, notes = _overall_space(include_frames, centre=frame)
    meta = {"space": space, "model": key}
    if notes:
        meta["notes"] = notes
    if frame is None:
        empty = (tr("還沒有已建立取樣幀索引的影片。") if not include_images
                 else tr("圖庫還沒有可用的整體向量。"))
        ids, matrix = (embedding_matrix(key) if include_images
                       else ([], np.zeros((0, 1), dtype=np.float32)))
        if matrix.shape[0] == 0 and frames is None:
            return {}, empty, meta
        row = db.query("SELECT vector FROM embeddings WHERE image_id=? AND model=?",
                       (image_id, key))
        if not row:
            return {}, tr("這張圖沒有整體向量(尚未索引)。"), meta
        qvec = util.from_f32_blob(row[0]["vector"])
    else:
        empty = (tr("還沒有其他已建立取樣幀索引的影片。") if not include_images
                 else tr("圖庫還沒有可以和這一幀比對的向量。"))
        qvec = _frame_overall_vector(frame[0], frame[1], key)
        if qvec is None:
            return {}, tr("這一幀沒有整體向量(尚未索引)。"), meta
        ids, matrix = (embedding_matrix(key) if include_images
                       else ([], np.zeros((0, 1), dtype=np.float32)))

    scores: dict[tuple, float] = {}
    if matrix.shape[0] > 0:
        if qvec.shape[0] != matrix.shape[1]:
            return {}, tr("整體向量維度不符,請重建索引。"), meta
        sims = matrix @ qvec
        scores = {_image_cand(ids[i]): float(sims[i])
                  for i in range(len(ids)) if frame is not None or ids[i] != image_id}
    if frames is not None:
        vids, fts, fmatrix = frames
        if qvec.shape[0] != fmatrix.shape[1]:
            notes.append(tr("影片幀向量維度不符,這次不參與整體軸"))
            meta["notes"] = notes
        else:
            fsims = fmatrix @ qvec
            meta["frame_candidates"] = int(len(vids))
            for i in range(len(vids)):
                scores[_frame_cand(vids[i], fts[i])] = float(fsims[i])
    if frame is not None:
        scores.pop(_frame_cand(*frame), None)
    if not scores:
        return {}, empty, meta
    meta["coverage"] = 1.0
    return scores, None, meta


def _axis_region(image_id: int | None, space: str, include_images: bool = True,
                 include_frames: bool = False, *,
                 frame: tuple[int, float] | None = None
                 ) -> tuple[dict[tuple, float], str | None, dict]:
    """One region axis (scene, interaction): plain cosine inside that space,
    plus the coverage warning the UI needs to explain a short result list. The
    wording per space lives in regions.SPACE_WORDING so the axes stay one code
    path.

    照片與抽樣幀的向量寫在**同一個 space**(regions.store / store_frame),所以
    這裡是一支查詢向量、兩份矩陣、一份名次;差別只在候選鍵怎麼寫。一根軸有沒有
    幀可比是資料的問題:`video_frame_region_matrix` 空的,這根軸就只是照片軸,
    不需要任何開關。

    ``frame``(video_id, ts)把**中心**也換成一張抽樣幀。同一個空間、同一支查詢
    向量、同一份名次 —— 換中心只換「向量從哪一張表拿」,排名的規則一條都不分岔,
    否則兩條路徑會各自漂成兩個意思。中心自己會被 `_neighborhood` 收掉,所以這裡
    不必再排除一次。"""
    from . import regions, visual_model
    words = regions.SPACE_WORDING[space]
    noun = words["noun"]
    model = visual_model.active_key()
    meta = {"space": space, "model": model}
    if model is None:
        return {}, tr("DINOv2 關閉,{axis}軸無法使用。", axis=tr(noun)), meta
    ids, matrix = region_matrix(space, model)
    # Coverage = how much of the library this axis has looked at, not how many
    # vectors it produced. Most photos have no pair of people and plenty have
    # no scene; counting vectors would nag "coverage 5%" about a finished index.
    # 幀不算進覆蓋率:那個數字回答的是「圖庫建到哪裡」,而建置按鈕也是照片的。
    info = regions.reach(words["axis"], len(ids))
    meta["coverage"] = info["coverage"]
    meta["vectors"] = info["images"]
    meta["reach"] = info["state"]
    meta["reach_note"] = info["text"]
    if not include_images:
        ids, matrix = [], np.zeros((0, 1), dtype=np.float32)
    fvids, fts, fmatrix = ((np.zeros(0, dtype=np.int64), np.zeros(0), matrix[:0])
                           if not include_frames
                           else video_frame_region_matrix(space, model))
    if matrix.shape[0] == 0 and fmatrix.shape[0] == 0:
        # Not "尚未建立索引" — that is only true when reach says `unbuilt`. An
        # axis that is finished and simply sees nothing has no button to offer.
        return {}, (info["text"] if include_images
                    else tr("還沒有抽樣幀的{axis}向量。", axis=tr(noun))), meta
    qvec = (regions.get_vector(regions.SCOPE_IMAGE, image_id, space, model)
            if frame is None
            else regions.get_frame_vector(frame[0], frame[1], space, model))
    if qvec is None:
        # Same sentence the direction panel shows, and for the same reason:
        # 「可能還沒建索引」 is answerable per centre, so answer it.
        return {}, (_no_vector_note(space, image_id, info) if frame is None
                    else _no_frame_vector_note(
                        words["axis"], noun, frame[0], frame[1],
                        tr("這一幀沒有{axis}向量:看過了,但這一幀量不出來。",
                           axis=tr(noun)))), meta
    if matrix.shape[0] and qvec.shape[0] != matrix.shape[1]:
        return {}, tr("{axis}向量維度不符,請重建索引。", axis=tr(noun)), meta
    scores: dict[tuple, float] = {}
    if matrix.shape[0]:
        sims = matrix @ qvec
        scores = {_image_cand(ids[i]): float(sims[i])
                  for i in range(len(ids)) if ids[i] != image_id}
    if fmatrix.shape[0]:
        if qvec.shape[0] != fmatrix.shape[1]:
            meta["notes"] = list(meta.get("notes") or ()) + [
                tr("影片幀的{axis}向量維度不符,這次不參與", axis=tr(noun))]
        else:
            fsims = fmatrix @ qvec
            meta["frame_candidates"] = int(len(fvids))
            for i in range(len(fvids)):
                scores[_frame_cand(fvids[i], fts[i])] = float(fsims[i])
    # `narrow` is not a warning: it is a fact about the library with no action
    # attached, so it stays in meta and the caller reports it as a note.
    return scores, (info["text"] if info["state"] == "unbuilt" else None), meta


def _scene_region(image_id: int | None, include_images: bool = True,
                  include_frames: bool = False, *,
                  frame: tuple[int, float] | None = None
                  ) -> tuple[dict[tuple, float], str | None, dict]:
    """The scene axis under whichever recipe this query resolves to.

    Every scene call goes through here so the box/SAM2 choice is made in one
    place, once per query, and reported in ``meta`` (plan §3.4: 搜尋回應增加
    證據來源、版本). A query never mixes the two spaces.
    """
    from . import regions
    recipe, note = regions.effective_recipe(regions.AXIS_SCENE, include_images,
                                            include_frames)
    scores, warning, meta = _axis_region(image_id, regions.scene_space(recipe),
                                         include_images, include_frames, frame=frame)
    meta.update(regions.recipe_meta(regions.AXIS_SCENE, recipe, note))
    if note:
        meta["notes"] = list(meta.get("notes") or ()) + [note]
    return scores, warning, meta


def _axis_pose(image_id: int | None = None, strictness: str | None = None,
               include_images: bool = True, include_frames: bool = False, *,
               frame: tuple[int, float] | None = None
               ) -> tuple[dict[tuple, float], str | None, dict]:
    """姿勢軸。照片與影片幀用同一套描述子(pose_instances /
    video_pose_instances 存的是同樣的 desc2d/conf2d/quality2d),距離同一把尺,
    所以兩邊的分數可以直接放進同一個名次表。"""
    from . import pose as pose_mod
    meta = {"space": "pose2d", "strictness": strictness}
    scores: dict[tuple, float] = {}
    if include_images:
        img_scores = (pose_mod.similarity_scores(image_id, space="pose2d", strictness=strictness)
                      if frame is None
                      else pose_mod.similarity_scores_from_frame(frame[0], frame[1], strictness))
        scores.update({
            _image_cand(k): float(v)
            for k, v in img_scores.items()
            if frame is not None or int(k) != image_id})
    if include_frames:
        frames = (pose_mod.video_frame_similarity_scores(image_id, strictness=strictness)
                  if frame is None
                  else pose_mod.video_frame_similarity_scores_from_frame(
                      frame[0], frame[1], strictness))
        meta["frame_candidates"] = len(frames)
        scores.update({_frame_cand(video_id, ts): float(v)
                       for (video_id, ts), v in frames.items()})
    if not scores:
        msg = (tr("這張圖沒有可比對的姿態(未偵測到人、品質不足或尚未建立姿態索引)。")
               if frame is None
               else tr("這一幀沒有可比對的姿態(未偵測到人、品質不足或尚未建立姿態索引)。"))
        return {}, msg, meta
    return scores, None, meta


def _axis_person(image_id: int | None = None, include_images: bool = True,
                 include_frames: bool = False, *,
                 frame: tuple[int, float] | None = None
                 ) -> tuple[dict[tuple, float], str | None, dict]:
    from . import face as face_mod
    meta = {"space": "face"}
    if not face_mod.is_enabled():
        return {}, tr("人臉辨識未啟用,人物軸無法使用。"), meta
    scores: dict[tuple, float] = {}
    if include_images:
        img_scores = (face_mod.similarity_scores(image_id)
                      if frame is None
                      else face_mod.similarity_scores_from_frame(frame[0], frame[1]))
        scores.update({_image_cand(k): float(v) for k, v in img_scores.items()})
    if include_frames:
        frames = (face_mod.frame_similarity_scores(image_id)
                  if frame is None
                  else face_mod.frame_similarity_scores_from_frame(frame[0], frame[1]))
        meta["frame_candidates"] = len(frames)
        scores.update({_frame_cand(video_id, ts): float(v)
                       for (video_id, ts), v in frames.items()})
    if not scores:
        msg = (tr("這張圖沒有已索引的人臉。") if frame is None
               else tr("這一幀沒有已索引的人臉。"))
        return {}, msg, meta
    return scores, None, meta


# ---------- 中心是一張影片抽樣幀 ----------
#
# 地圖式導覽的核心互動是「點一張,它就變成新的中心」,而結果裡本來就會有影片幀
# (A-12 做的是候選端)。中心換成幀之後,能答得出話的仍然只有整體/姿勢/人物
# 三根軸(FRAME_CAPABLE_AXES)—— 其餘四根整類都還沒有幀向量(階段 5c),那是
# **還沒索引**,不是「這個方向沒東西」,所以它們要照實說,不可以靜靜略過,更不
# 可以為了讓面板看起來完整而生一個假向量出來。
#
# 幀的身分一律是 (video_id, ts):video_pose_instances.id 之類的 row id 會在重跑
# 偵測時重發,時間點不會(同 frame_labels 的理由)。


def _frame_exists(video_id: int, ts: float) -> bool:
    """這支影片在這一秒真的有一張抽樣幀嗎(而且影片還在)。

    刻意不做「最接近的一幀」的吸附:中心是使用者剛剛點的那一張卡上的 rep_ts,
    本來就是取樣點。把一個不存在的時間點默默挪到別的地方,和「偷偷放寬約束」
    是同一種謊——使用者以為自己站在這裡,系統其實把他放到了別處。
    """
    return bool(db.query(
        "SELECT 1 FROM video_frames f JOIN videos v ON v.id = f.video_id "
        "WHERE f.video_id=? AND f.ts=? AND v.missing=0 LIMIT 1",
        (int(video_id), float(ts))))


def _axis_overall_frame(video_id: int, ts: float, include_images: bool = True,
                        include_frames: bool = True
                        ) -> tuple[dict[tuple, float], str | None, dict]:
    """整體軸,中心是一張抽樣幀。"""
    return _axis_overall(None, include_images, include_frames, frame=(video_id, ts))


def _axis_pose_frame(video_id: int, ts: float, strictness: str | None,
                     include_images: bool = True, include_frames: bool = True
                     ) -> tuple[dict[tuple, float], str | None, dict]:
    return _axis_pose(None, strictness, include_images, include_frames, frame=(video_id, ts))


def _axis_person_frame(video_id: int, ts: float, include_images: bool = True,
                       include_frames: bool = True
                       ) -> tuple[dict[tuple, float], str | None, dict]:
    return _axis_person(None, include_images, include_frames, frame=(video_id, ts))


# 這根軸對一張幀說不出話 —— 而且理由必須說得出來。「還沒索引」與「這個方向
# 沒東西」是兩件事,共用一句話就是 A-8 要殺掉的那種謊:前者之後會變好(階段
# 5c 的後半),後者不會。這裡也刻意不生假向量、不靜靜略過,否則使用者會以為自己
# 已經沿著那個方向走過了,而其實那一步從來沒有發生。
#
# 場景、穿著程度與衣著**不**在這裡:它們的幀向量已經真的存在,所以它們
# 的「有沒有」是逐幀的資料問題,由 `_axis_region` / `exposure_scores_from_frame`
# 各自回答。列在這裡會讓補跑完成之後的幀被講成「還沒索引」,而 `frame_capable_axes()`
# 同時說它看得見 —— 同一次查詢裡兩句互相矛盾的話。
FRAME_BLIND_AXIS_SPACE = {"interaction": "pair_union_dino"}
# 「這根軸整類還沒有幀向量」。刻意不用 axis_availability 那邊的 "index":那個值的
# 意思是設定頁有一顆按鈕按得出來;互動目前沒有任何按鈕做得出幀向量。
# 混用會讓 UI 長出一顆按不出東西的按鈕,而那正是 A-8 要消滅的那種話。
REASON_FRAMES = "frames"


def _axis_frame_unindexed(axis: str) -> tuple[dict, str, dict]:
    return {}, (tr("影片幀還沒有{axis}向量,這個方向還看不到以幀為中心的"
                   "問題(索引還沒做到影片)。", axis=tr(AXIS_NOUN[axis]))), {
        "space": FRAME_BLIND_AXIS_SPACE.get(axis), "reason": REASON_FRAMES}


def _frame_center_axis(video_id: int, ts: float, axis: str, strictness: str | None,
                       include_images: bool, include_frames: bool
                       ) -> tuple[dict, str | None, dict]:
    """中心是幀時的軸分派。"""
    frame = (video_id, ts)
    if axis == "overall":
        return _axis_overall(None, include_images, include_frames, frame=frame)
    if axis == "pose":
        return _axis_pose(None, strictness, include_images, include_frames, frame=frame)
    if axis == "person":
        return _axis_person(None, include_images, include_frames, frame=frame)
    if axis == "scene":
        return _scene_region(None, include_images, include_frames, frame=frame)
    if axis == "exposure":
        return exposure_scores(None, include_images, include_frames, frame=frame)
    if axis == "clothing":
        return clothing_scores(None, include_images, include_frames, frame=frame)
    return _axis_frame_unindexed(axis)


def _validate_frame_center(video_id: int, ts: float) -> tuple:
    if not math.isfinite(float(ts)) or float(ts) < 0:
        raise LookupError(tr("影片時間位置無效。"))
    if not _frame_exists(video_id, ts):
        raise LookupError(tr("這支影片在這個時間點沒有取樣幀。"))
    return _frame_cand(video_id, ts)


def _neighborhood_for_source(image_id: int | None = None, *,
                             video_id: int | None = None, ts: float | None = None,
                             weights: dict[str, float] | None = None,
                             limit: int = 60, strictness: str | None = None,
                             modes: dict[str, str] | None = None,
                             media: str | None = None) -> dict:
    center = (_validate_frame_center(video_id, ts)
              if video_id is not None else _image_cand(image_id))
    return _neighborhood(center, weights, limit=limit,
                         strictness=strictness, modes=modes, media=media)


def neighborhood(image_id: int, weights: dict[str, float] | None = None,
                 limit: int = 60, strictness: str | None = None,
                 modes: dict[str, str] | None = None,
                 media: str | None = None) -> dict:
    """Rank the library around one image along several axes at once."""
    return _neighborhood_for_source(image_id, weights=weights, limit=limit,
                                    strictness=strictness, modes=modes, media=media)


def neighborhood_from_frame(video_id: int, ts: float,
                            weights: dict[str, float] | None = None,
                            limit: int = 60, strictness: str | None = None,
                            modes: dict[str, str] | None = None,
                            media: str | None = None) -> dict:
    """同 neighborhood(),但中心是一支影片的某一秒(一張抽樣幀)。"""
    return _neighborhood_for_source(video_id=video_id, ts=ts, weights=weights,
                                    limit=limit, strictness=strictness,
                                    modes=modes, media=media)


def _neighborhood(center: tuple, weights: dict[str, float] | None = None,
                  limit: int = 60, strictness: str | None = None,
                  modes: dict[str, str] | None = None,
                  media: str | None = None) -> dict:
    """兩種中心(照片 / 抽樣幀)共用的那一段:算分、融合、約束、收卡、組回應。

    只有「每根軸怎麼算」會因為中心是什麼而不同(_frame_center_axis);排名層次
    的規則一條都不該分岔,否則同一句「看不見不等於不像」很快就會在兩條路徑上
    各自漂成兩個意思。

    四段是分開的函式(`_score_axes` → `_routes_for` → `_fuse_pool` → `_cards`),
    因為地圖(`neighborhood_map`)要的是**同一批分數、好幾組權重**:五支手臂與
    「現在站的位置」讀同一次 `_score_axes`,差別只在誰是路線、誰是約束。
    """
    include_images, include_videos = _media_split(media)
    requested = {k: float(v) for k, v in (weights or DEFAULT_NEIGHBORHOOD_WEIGHTS).items()
                 if k in NEIGHBORHOOD_AXES and float(v) > 0}
    if not requested:
        raise ValueError(tr("至少要有一個權重大於 0 的方向"))
    modes = {k: v for k, v in (modes or {}).items() if k in requested}
    for axis, mode in modes.items():
        if mode not in AXIS_MODES:
            raise ValueError(tr("{axis} 的模式 {mode} 不存在", axis=axis, mode=repr(mode)))

    # 一次問完:補跑可能正在跑,同一次查詢裡的五個判斷必須看到同一個答案,
    # 否則融合的分母會和軸的可用性說法對不起來。
    frame_axes = frame_capable_axes()
    scored = _score_axes(center, list(requested), strictness,
                         include_images, include_videos, frame_axes)
    return _assemble(center, requested, modes, scored, frame_axes, limit,
                     include_images, include_videos, media, collapse=True)


# ---------- 四段:算分 / 路線 / 融合 / 收卡 ----------

class _Scored:
    """`_score_axes` 的結果:每根軸的原始分數與名次,以及軸自己想說的話。

    meta 裡**沒有** weight / mode —— 那是查詢的事,不是軸的事。同一批分數可以餵給
    好幾個不同的查詢(地圖的每一支手臂),每個查詢自己拿一份 meta 的淺拷貝去填。
    """
    __slots__ = ("raw", "ranks", "meta", "warnings", "notes")

    def __init__(self):
        self.raw: dict[str, dict[tuple, float]] = {}
        self.ranks: dict[str, dict[tuple, int]] = {}
        self.meta: dict[str, dict] = {}
        self.warnings: list[str] = []
        self.notes: list[str] = []


def _score_one_axis(center: tuple, axis: str, strictness: str | None,
                    include_images: bool, include_videos: bool
                    ) -> tuple[dict[tuple, float], str | None, dict]:
    """一根軸對一個中心的原始分數。只有照片中心走得到下面那條 if/elif 階梯,
    幀中心整批交給 _frame_center_axis。"""
    from . import regions as regions_mod
    if center[0] == CAND_VIDEO:
        scores, warning, meta = _frame_center_axis(
            center[1], center[2], axis, strictness, include_images, include_videos)
    else:
        image_id = center[1]
        if axis == "overall":
            scores, warning, meta = _axis_overall(image_id, include_images, include_videos)
        elif axis == "pose":
            scores, warning, meta = _axis_pose(image_id, strictness,
                                               include_images, include_videos)
        elif axis == "person":
            scores, warning, meta = _axis_person(image_id, include_images, include_videos)
        elif axis == "scene":
            scores, warning, meta = _scene_region(
                image_id, include_images, include_videos)
        elif axis == "exposure":
            scores, warning, meta = exposure_scores(
                image_id, include_images, include_videos)
        elif axis == "interaction":
            if include_images:
                scores, warning, meta = _axis_region(
                    image_id, regions_mod.PAIR_SPACE, include_images, include_videos)
            else:
                # 互動是最後一根還只看得到照片的軸。
                scores, warning, meta = {}, None, {}
        else:
            scores, warning, meta = clothing_scores(
                image_id, include_images, include_videos)
    # 中心不是自己的鄰居。照片端的每根軸本來就各自排除了查詢那一張,但
    # 「每根軸都記得排除」是一條遲早會漏掉的規則,所以在這裡收成一句。
    scores.pop(center, None)
    return scores, warning, meta


def _score_axes(center: tuple, axes: list[str], strictness: str | None,
                include_images: bool, include_videos: bool,
                frame_axes: tuple[str, ...]) -> _Scored:
    out = _Scored()
    for axis in axes:
        scores, warning, meta = _score_one_axis(center, axis, strictness,
                                                include_images, include_videos)
        meta["available"] = bool(scores)
        meta["candidates"] = len(scores)
        # 這根軸看不看得見影片幀。UI 要靠它解釋「為什麼這支影片在這個方向上
        # 沒有名次」——是還沒索引,不是不像。
        meta["frames"] = axis in frame_axes
        out.meta[axis] = meta
        if warning:
            out.warnings.append(f"{axis}:{warning}")
        elif meta.get("reach_note"):
            out.notes.append(f"{axis}:{meta['reach_note']}")
        # An axis may also have something to say about *this* query rather than
        # about the library — "there is barely any cloth here to compare".
        # Still a note: it is a fact with no button attached.
        for extra in meta.get("notes") or ():
            out.notes.append(f"{axis}:{extra}")
        if scores:
            out.raw[axis] = scores
            out.ranks[axis] = _rank_map(scores)
    return out


def _routes_for(requested: dict[str, float], modes: dict[str, str], scored: _Scored,
                axes_meta: dict[str, dict], warnings: list[str]
                ) -> tuple[list[tuple[str, float, dict]], list[tuple[str, str, float, dict]]]:
    """權重與模式 → 排序路線與約束。分數已經算好了;這裡只決定每根軸在**這次**
    查詢裡是什麼角色。`axes_meta` 是這次查詢自己的那一份(淺拷貝)。"""
    routes: list[tuple[str, float, dict]] = []
    # (axis, mode, weight, ranked) -- applied to the candidate set after the
    # ranking routes are known, because a constraint has nothing to constrain
    # until something has proposed candidates.
    constraints: list[tuple[str, str, float, dict]] = []
    for axis, weight in requested.items():
        mode = modes.get(axis, "similar")
        axes_meta[axis]["weight"] = weight
        axes_meta[axis]["mode"] = mode
        if axis in scored.ranks:
            if mode == "similar":
                routes.append((axis, weight, scored.ranks[axis]))
            else:
                constraints.append((axis, mode, weight, scored.ranks[axis]))
        elif mode != "similar":
            # A constraint on an axis with no data is not applied. Locking to a
            # pose this photo does not have would empty the result, and
            # "different clothes" from no clothing data excludes nothing --
            # either way the query silently stops being the one that was asked.
            warnings.append(tr("{axis}:沒有資料,{mode}沒有套用。",
                               axis=axis, mode=tr(MODE_NOUN[mode])))
    return routes, constraints


def _blind_note(requested: dict[str, float], modes: dict[str, str],
                frame_axes: tuple[str, ...], axes_meta: dict[str, dict],
                include_images: bool, include_videos: bool
                ) -> tuple[list[str], str | None]:
    """哪幾根方向軸看不見影片。這句話一定要說出來,否則影片排在後面看起來像是
    「比較不像」,實際上是「這根軸還沒看過影片」。"""
    blind_axes = [a for a in requested
                  if a not in frame_axes and modes.get(a, "similar") == "similar"]
    frame_axes_used = [a for a in requested if a in frame_axes
                       and modes.get(a, "similar") == "similar"]
    frames_seen = any(axes_meta[a].get("frame_candidates") for a in requested)
    if not (include_videos and blind_axes and (frames_seen or not include_images)):
        return blind_axes, None
    sep = tr("、")
    blind_words = sep.join(tr(AXIS_NOUN[a]) for a in blind_axes)
    if frame_axes_used:
        return blind_axes, tr("影片:{blind}軸還沒有影片幀的向量,影片只用{used}排序。",
                              blind=blind_words,
                              used=sep.join(tr(AXIS_NOUN[a]) for a in frame_axes_used))
    return blind_axes, tr("影片:{blind}軸還沒有影片幀的向量,這次沒有影片可以排。",
                          blind=blind_words)


def _fuse_pool(routes: list, constraints: list, frame_axes: tuple[str, ...],
               axes_meta: dict[str, dict], warnings: list[str]
               ) -> tuple[dict, str | None]:
    """融合 + 約束。回 (fused, message);message 不是 None 就是沒有結果,而且
    三種空狀態各說各的話(A-9)。"""
    if not routes:
        return {}, (tr("只有限制、沒有方向:鎖定與排除不負責排序,請至少留一根軸當相似方向。")
                    if constraints else tr("所選的方向目前都沒有資料可以比對。"))
    weight_total = sum(weight for _, weight, _ in routes)
    routes = [(name, weight / weight_total, ranked) for name, weight, ranked in routes]
    pool = {cand for _, _, ranked in routes for cand in ranked}
    video_pool = {cand for cand in pool if cand[0] == CAND_VIDEO}
    for axis, mode, weight, ranked in constraints:
        before = len(pool)
        touched, cut = _constraint_cut(mode, weight, ranked)
        # A candidate this axis never saw fails a lock (nothing says it matches)
        # and survives a differ (nothing says it is the same).
        pool = (pool & touched) if mode == "lock" else (pool - touched)
        if video_pool and axis not in frame_axes:
            # 但「沒看過影片幀」不是「沒有匹配」。這根軸對影片什麼都沒說,所以
            # 它既不能鎖住影片、也不能排除影片 —— 與上面「沒有資料的軸不套用
            # 約束」是同一條規則,只是這次缺的是影片那一半的資料。
            pool |= video_pool if mode == "lock" else set()
            warnings.append(tr("{axis}:看不到影片幀,{mode}只套用在照片上。",
                               axis=axis, mode=tr(MODE_NOUN[mode])))
        video_pool &= pool
        axes_meta[axis]["cut_rank"] = cut
        axes_meta[axis]["removed"] = before - len(pool)
    if not pool:
        return {}, tr("限制太緊,沒有結果同時滿足所有鎖定與排除。")

    image_pool = pool - video_pool
    fused = _rrf_fuse(routes, sorted(image_pool)) if image_pool else {}
    if video_pool:
        # 影片的分母只算看得見影片的那幾根軸(frame_capable_axes()):照片要贏
        # 四根軸才拿得到 1.0,影片贏三根就拿得到,這是刻意的偏袒——另一邊的
        # 選擇是讓影片為了一根它看不見的軸永遠出不了頭,那才是錯的答案。
        frame_routes = [route for route in routes if route[0] in frame_axes]
        fused.update(_rrf_fuse(frame_routes, sorted(video_pool)))
    return fused, None


def _cards(picked: list[tuple[float, tuple]], fused: dict, videos: dict | None,
           scored: _Scored, blind_axes: list[str]) -> list[dict]:
    """名次 → 卡片。`videos` 是 `_collapse_video_frames` 的結果(一支影片一張卡);
    給 None 表示**不收卡**,影片候選以幀出現(`type: "frame"`,A-16)。"""
    image_ids = [cand[1] for _, cand in picked if cand[0] == CAND_IMAGE]
    meta_rows = util.hydrate_image_meta(
        image_ids, "id, path, width, height, taken_at, rating", where=""
    ) if image_ids else {}
    video_ids = sorted({cand[1] for _, cand in picked if cand[0] == CAND_VIDEO})
    video_rows = util.hydrate_video_meta(video_ids) if video_ids else {}

    def _axis_explain(cand: tuple, explain: dict) -> dict:
        for axis, scores in scored.raw.items():
            if cand in scores:
                explain[f"{axis}_score"] = round(scores[cand], 4)
                # Constraint axes have no route, so _rrf_fuse never recorded
                # their rank -- but "why is this here" needs it just as much.
                explain.setdefault(f"{axis}_rank", scored.ranks[axis][cand])
        return explain

    items = []
    for score, cand in picked:
        if cand[0] == CAND_VIDEO:
            row = video_rows.get(cand[1])
            if row is None:
                continue
            if videos is None:
                # 幀級候選:一秒一張,身分是 (video_id, ts)。
                explain = _axis_explain(cand, {"space": "neighborhood", **fused[cand][1],
                                               "axes_without_frames": blind_axes})
                items.append(util.video_card(
                    row, card_type="frame", ts=cand[2],
                    score=round(score, 4), explain=explain))
                continue
            info = videos[cand[1]]
            explain = _axis_explain(info["best"], {
                "space": "neighborhood", **fused[info["best"]][1],
                # 這支影片是靠哪一幀進來的、有幾幀進了候選,以及哪幾根方向根本
                # 看不到影片 —— 「為什麼排在這裡」對影片要能答完這三件事。
                "frame_ts": info["best"][2], "frames": info["frames"],
                "axes_without_frames": blind_axes,
            })
            items.append(util.video_card(
                row, rep_ts=info["best"][2], segments=info["segments"],
                score=round(score, 4), explain=explain))
            continue
        row = meta_rows.get(cand[1])
        if row is None:
            continue
        explain = _axis_explain(cand, {"space": "neighborhood", **fused[cand][1]})
        items.append(util.image_card(row, score=round(score, 4), explain=explain))
    return items


def _center_source(center: tuple) -> dict:
    # source 要說得出中心是什麼。詞彙沿用 to_kind/to_id 那一套(image | video),
    # 影片再多一個 ts —— 一幀的身分是 (video_id, ts),不是任何一個 row id。
    return ({"image_id": center[1]} if center[0] == CAND_IMAGE
            else {"kind": CAND_VIDEO, "video_id": center[1], "ts": center[2]})


def _assemble(center: tuple, requested: dict[str, float], modes: dict[str, str],
              scored: _Scored, frame_axes: tuple[str, ...], limit: int,
              include_images: bool, include_videos: bool, media: str | None,
              *, collapse: bool, with_source: bool = True) -> dict:
    """一組權重/模式 → 一份完整的 neighborhood 回應。`_neighborhood` 呼叫一次,
    `neighborhood_map` 對每支手臂各呼叫一次,讀的是同一個 `scored`。"""
    axes_meta = {a: dict(scored.meta[a]) for a in requested}
    warnings = list(scored.warnings)
    notes = list(scored.notes)
    routes, constraints = _routes_for(requested, modes, scored, axes_meta, warnings)
    blind_axes, blind = _blind_note(requested, modes, frame_axes, axes_meta,
                                    include_images, include_videos)
    if blind:
        notes.append(blind)
    fused, message = _fuse_pool(routes, constraints, frame_axes, axes_meta, warnings)
    if message:
        return {"total": 0, "items": [], "axes": axes_meta, "warnings": warnings,
                "notes": notes, "message": message}

    if collapse:
        videos = _collapse_video_frames(fused)
        entries = [(fused[cand][0], cand) for cand in fused if cand[0] == CAND_IMAGE]
        entries += [(info["score"], (CAND_VIDEO, video_id))
                    for video_id, info in videos.items()]
    else:
        videos = None
        entries = [(fused[cand][0], cand) for cand in fused]
    entries.sort(key=lambda entry: -entry[0])
    picked = entries[:limit]
    if not picked:
        return {"total": 0, "items": [], "axes": axes_meta, "warnings": warnings,
                "notes": notes}

    items = _cards(picked, fused, videos, scored, blind_axes)
    out = {"total": len(items), "items": items, "axes": axes_meta,
           "warnings": warnings, "notes": notes}
    if with_source:
        source = _center_source(center)
        source.update({"media": (media or "all").lower(),
                       "weights": {a: axes_meta[a]["weight"] for a in axes_meta},
                       "modes": {a: axes_meta[a]["mode"] for a in axes_meta}})
        out["source"] = source
    return out


# ---------- 地圖:一次查詢,軸算一次,手臂各自融合(A-16) ----------

# 羅盤上的四根平面軸。穿著程度是垂直的那一層、互動是 chip,都不在平面上。
MAP_PLANE_AXES = ("clothing", "pose", "scene", "person")
# r 的三段(A-14 的表):近 = 其他軸還在一起排序、中 = 不管、遠 = 要求不同。
MAP_R_NEAR = 1.0 / 3.0
MAP_R_FAR = 2.0 / 3.0


def map_position_query(theta: str, r: float, z: float) -> tuple[dict[str, float], dict[str, str]]:
    """(θ, r, z) → 這次「站的位置」要問的權重與模式。A-14 的 r 表,一格一格對:

    | r | 方向軸 | 其他平面軸 | overall |
    |---|---|---|---|
    | 0 | — | — | similar, w=1 |
    | 近 | lock, w=z | similar, w 漸降 | similar, w=1 |
    | 中 | lock, w=z | 不參與 | similar, w=1 |
    | 遠 | lock, w=z | differ, w=z·(r−⅔)/⅓ | similar, w=1 |

    overall 永遠是 similar、永遠不當 lock/differ:它是半徑不是方向(A-14)。斜向是
    兩根軸一起 lock,不是各佔 50% 的權重。
    """
    directions = [a for a in theta.split("+") if a]
    for a in directions:
        if a not in MAP_PLANE_AXES:
            raise ValueError(tr("theta 只能是羅盤上的軸:{axes}",
                                axes=tr("、").join(MAP_PLANE_AXES)))
    r = min(1.0, max(0.0, float(r)))
    z = min(1.0, max(0.0, float(z)))
    weights = {"overall": 1.0}
    modes: dict[str, str] = {}
    if r <= 0.0:
        return weights, modes
    for a in directions:
        weights[a] = z
        modes[a] = "lock"
    others = [a for a in MAP_PLANE_AXES if a not in directions]
    if r < MAP_R_NEAR:
        fade = 1.0 - r / MAP_R_NEAR
        for a in others:
            weights[a] = fade
    elif r >= MAP_R_FAR:
        width = z * min(1.0, (r - MAP_R_FAR) / (1.0 - MAP_R_FAR))
        for a in others:
            weights[a] = width
            modes[a] = "differ"
    # 中段:其他軸不參與 —— 不放進 weights 就是不參與。
    weights = {a: w for a, w in weights.items() if w > 0}
    modes = {a: m for a, m in modes.items() if a in weights}
    return weights, modes


def _neighborhood_map(center: tuple, *, limit: int = 12, strictness: str | None = None,
                      media: str | None = None, frames: bool = False,
                      theta: str | None = None, r: float = 0.0, z: float = 0.5) -> dict:
    """地圖的一次查詢。halo(overall)+ 四支手臂(各一根軸 similar)+ interaction chip,
    都是第一階段那五支請求的同義詞;`position` 是 (θ, r, z) 的融合結果。

    全部讀同一次 `_score_axes`:五格必須看到同一個索引狀態,而每根軸的分數在
    這次請求裡只該算一次。
    """
    include_images, include_videos = _media_split(media)
    position_weights: dict[str, float] = {}
    position_modes: dict[str, str] = {}
    if theta and r > 0:
        position_weights, position_modes = map_position_query(theta, r, z)
    axes = ["overall", *MAP_PLANE_AXES, "interaction"]
    for a in position_weights:
        if a not in axes:
            axes.append(a)
    frame_axes = frame_capable_axes()
    scored = _score_axes(center, axes, strictness, include_images, include_videos,
                         frame_axes)

    def one(weights: dict[str, float], modes: dict[str, str]) -> dict:
        return _assemble(center, weights, modes, scored, frame_axes, limit,
                         include_images, include_videos, media,
                         collapse=not frames, with_source=False)

    out = {
        "center": _center_source(center),
        "halo": one({"overall": 1.0}, {}),
        "arms": {axis: one({axis: 1.0}, {}) for axis in MAP_PLANE_AXES},
        "interaction": one({"interaction": 1.0}, {}),
        "frames": bool(frames),
    }
    if position_weights:
        position = one(position_weights, position_modes)
        position.update({"theta": theta, "r": float(r), "z": float(z),
                         "weights": position_weights, "modes": position_modes})
        out["position"] = position
    return out


def neighborhood_map(image_id: int, **kw) -> dict:
    return _neighborhood_map(_image_cand(image_id), **kw)


def neighborhood_map_from_frame(video_id: int, ts: float, **kw) -> dict:
    """同上,中心是一張抽樣幀。找不到那一幀時丟 LookupError(HTTP 404),和
    `neighborhood_from_frame` 同一條規則。"""
    return _neighborhood_map(_validate_frame_center(video_id, ts), **kw)


def _collapse_video_frames(fused: dict) -> dict[int, dict]:
    """幀候選 → 一支影片一張卡。

    代表幀是融合分數最高的那一幀,其餘進了候選的幀併成片段,用的是文字搜尋
    影片結果的同一個 ``_merge_hits`` —— 卡片上的「N 個命中片段」在兩條路徑上
    因此是同一件事,而不是兩套各自解釋的東西。

    這一步刻意放在融合之後:融合前收成影片,等於允許一支影片拿第 10 幀的姿勢
    配第 900 幀的場景,而那個畫面並不存在。
    """
    from . import video as video_mod

    frames = [(cand, score) for cand, (score, _detail) in fused.items()
              if cand[0] == CAND_VIDEO]
    if not frames:
        return {}
    vids = np.array([cand[1] for cand, _ in frames], dtype=np.int64)
    ts = np.array([cand[2] for cand, _ in frames], dtype=np.float64)
    scores = np.array([score for _, score in frames], dtype=np.float64)
    # top_k 給滿、min_score 給 0:候選已經是融合挑過的,而 video_config 的
    # hit_min_score 是為百分位分數定的門檻,RRF 分數搬過去只會被誤砍。
    vcfg = video_mod.config()
    merged = _merge_hits(vids, ts, scores,
                         gap=float(vcfg["merge_gap_sec"]),
                         top_k=len(frames), min_score=0.0,
                         sharpness=video_frame_sharpness(),
                         moments=_moment_times(),
                         vectors=_frame_vectors(vids, ts),
                         dedup_cosine=float(vcfg["hit_dedup_cosine"]))
    out: dict[int, dict] = {}
    for video_id, info in merged.items():
        best = _frame_cand(video_id, info["segments"][0]["rep_ts"])
        # 「幾幀進了候選」報的是**去重之後**的數字:卡片上寫 40 幀、片段只有 2 個,
        # 那個 40 就變成一個解釋不了的數字。
        out[video_id] = {"best": best, "score": fused[best][0],
                         "segments": info["segments"],
                         "frames": info["frames"]}
    return out


# ---------- 「這張照片,這個方向答得出來嗎」 ----------

# reason 的五個值。UI 只需要分辨一件事:這個「不可用」背後有沒有按鈕。
#   ok     可用
#   off    功能被關掉(DINOv2、人臉辨識)—— 有按鈕,在設定頁
#   index  索引還沒建 —— 有按鈕,在設定頁
#   image  索引好好的,是這張照片在這個方向上沒有東西(人物填滿畫面就沒有場景)
#   empty  索引好好的,是整個圖庫沒有東西可比
def _no_vector_note(space: str, image_id: int, info: dict) -> str:
    """Why *this* image has no vector on this axis — indexer or subject.

    "可能還沒建索引,或畫面幾乎被人物填滿" is two answers because the caller
    used to know neither; `images.<axis>_indexed_at` knows which one it is, so
    the message says one thing and the panel and the result banner agree.
    """
    from . import regions
    words = regions.SPACE_WORDING[space]
    if regions.image_axis_done(words["axis"], image_id):
        return tr(words["no_vector_done"])
    return info.get("text") or tr("這張圖還沒建到{axis}索引(設定頁可一鍵建立)。",
                                  axis=tr(words["noun"]))


def _no_frame_vector_note(axis: str, noun: str, video_id: int, ts: float,
                          done_text: str) -> str:
    """為什麼**這一幀**在這根軸上沒有向量 —— 還沒補跑,還是補跑過了答不出來。

    和照片端的 `_no_vector_note` 同一個道理,而在幀這一側更要緊:抽樣幀的軸是
    可以「跑到一半」的,所以同一句話會同時對兩批幀說出來,而只有其中一批按得動
    設定頁那顆按鈕。

    `done_text` 由呼叫端給,不從 `SPACE_WORDING` 查:那張表只有兩個 image-scoped
    的 space,穿著程度不在裡面,而且那裡的句子講的是「這張圖」。
    """
    from . import regions
    if regions.video_frame_axis_done(axis, video_id, ts):
        return done_text
    return tr("這一幀還沒建到{axis}索引(設定頁的「影片幀的視覺軸」可以補跑)。",
              axis=tr(noun))


FIXABLE_REASONS = ("off", "index")


def _axis_note(available: bool, reason: str, note: str) -> dict:
    return {"available": available, "reason": reason, "note": note}


def axis_availability(image_id: int, strictness: str | None = None) -> dict:
    """Per-axis "can this direction answer *for this photo*", before it is asked.

    The neighborhood panel offers six directions, and until now it could only
    say whether each axis was built *at all*. That is the wrong sentence for
    the most common disappointment: the scene axis is built, finished and
    working, and this particular photo still has no scene vector because a
    person fills the frame. Offering "同一個場景" there and returning nothing
    teaches the user that the feature is broken.

    So each axis reports availability *and whose fault it is* — `reason` in
    FIXABLE_REASONS means there is a button in Settings behind it, and the
    other reasons mean there is nothing to press and the UI must not pretend
    otherwise (see regions.reach for the same distinction library-wide).

    Deliberately cheap — existence queries and counts, no matrices, no cosines:
    this runs every time an image is opened, not once per search.
    """
    from . import face as face_mod, pose as pose_mod, regions as regions_mod, visual_model

    out: dict[str, dict] = {}

    # ---- 整體 ----
    key = visual_model.active_key()
    if key is None:
        key = models.primary_model()
    others = db.query(
        "SELECT COUNT(*) c FROM embeddings e JOIN images i ON i.id = e.image_id "
        "WHERE e.model=? AND i.missing=0 AND e.image_id<>?", (key, image_id))[0]["c"]
    mine = db.query("SELECT 1 FROM embeddings WHERE image_id=? AND model=? LIMIT 1",
                    (image_id, key))
    if not mine:
        out["overall"] = _axis_note(False, "index", tr("這張圖還沒有整體向量(尚未索引)。"))
    elif not others:
        out["overall"] = _axis_note(False, "empty", tr("圖庫裡沒有其他已索引的照片可以比。"))
    else:
        out["overall"] = _axis_note(True, "ok", tr("永遠可用"))

    # ---- 姿勢 ----
    min_quality = float(pose_mod.strictness_params(strictness)["min_quality"])
    lib_pose = db.query(
        "SELECT COUNT(DISTINCT p.image_id) c FROM pose_instances p "
        "JOIN images i ON i.id = p.image_id "
        "WHERE i.missing=0 AND p.image_id<>?", (image_id,))[0]["c"]
    mine_pose = db.query(
        "SELECT COUNT(*) c FROM pose_instances WHERE image_id=? AND quality2d>=?",
        (image_id, min_quality))[0]["c"]
    if not lib_pose:
        out["pose"] = _axis_note(False, "index", tr("姿態索引還沒建立,這個方向沒有資料。"))
    elif not mine_pose:
        out["pose"] = _axis_note(
            False, "image",
            tr("這張圖沒有可比對的姿態:沒有偵測到人,或偵測品質不到目前的嚴格度。"))
    else:
        out["pose"] = _axis_note(
            True, "ok", tr("這張圖有 {n} 個可比對的人物姿態。", n=mine_pose))

    # ---- 人物 ----
    if not face_mod.is_enabled():
        out["person"] = _axis_note(False, "off", tr("人臉辨識沒有開啟。"))
    else:
        mine_faces = db.query("SELECT COUNT(*) c FROM faces WHERE image_id=?",
                              (image_id,))[0]["c"]
        others_faces = db.query(
            "SELECT COUNT(*) c FROM faces f JOIN images i ON i.id = f.image_id "
            "WHERE i.missing=0 AND f.image_id<>?", (image_id,))[0]["c"]
        if not mine_faces:
            out["person"] = _axis_note(False, "image", tr("這張圖沒有已索引的人臉。"))
        elif not others_faces:
            out["person"] = _axis_note(False, "empty", tr("圖庫裡沒有其他已索引的人臉。"))
        else:
            out["person"] = _axis_note(
                True, "ok", tr("這張圖有 {n} 張已索引的人臉。", n=mine_faces))

    # ---- 場景、互動(image-scoped region 空間) ----
    visual_key = visual_model.active_key()
    # The direction panel answers for the default "all media" query, so the
    # recipe is resolved the way that query would resolve it.
    scene_recipe, _ = regions_mod.effective_recipe(regions_mod.AXIS_SCENE, True, True)
    cloth_recipe, _ = regions_mod.effective_recipe(regions_mod.AXIS_CLOTHING, True, True)
    cover_recipe, _ = regions_mod.effective_recipe(regions_mod.AXIS_EXPOSURE, True, True)
    cover = regions_mod.cover_spec(cover_recipe)
    for axis, space in (("scene", regions_mod.scene_space(scene_recipe)),
                        ("interaction", regions_mod.PAIR_SPACE)):
        words = regions_mod.SPACE_WORDING[space]
        if visual_key is None:
            out[axis] = _axis_note(False, "off", tr("DINOv2 關閉,{axis}軸無法使用。",
                                                    axis=tr(words["noun"])))
            continue
        info = regions_mod.reach(words["axis"], regions_mod.indexed_count(space, visual_key))
        # 「這張圖建到了沒」問的是這一張,不是整個圖庫的覆蓋率:索引差一張沒建
        # 也會讓 reach 說 unbuilt,但那跟這張已經建完的特寫無關。
        if not regions_mod.image_axis_done(words["axis"], image_id):
            out[axis] = _axis_note(False, "index", info["text"] or
                                   tr("這張圖還沒建到{axis}索引(設定頁可一鍵建立)。",
                                      axis=tr(words["noun"])))
            continue
        if info["state"] == "empty":
            out[axis] = _axis_note(False, "empty", info["text"])
            continue
        mine_region = db.query(
            "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? "
            "AND model=? LIMIT 1",
            (regions_mod.SCOPE_IMAGE, image_id, space, visual_key))
        if not mine_region:
            out[axis] = _axis_note(False, "image", tr(words["no_vector_done"]))
        else:
            out[axis] = _axis_note(True, "ok", info["text"] or tr(
                "這張圖有{axis}向量。", axis=tr(words["noun"])))

    # ---- 衣著、穿著程度(pose_instance-scoped) ----
    instances = [int(r["id"]) for r in db.query(
        "SELECT id FROM pose_instances WHERE image_id=?", (image_id,))]
    cloth_spaces = [regions_mod.cloth_space(part, "dino", cloth_recipe)
                    for part in regions_mod.cloth_parts(cloth_recipe)]
    cloth_reach = (regions_mod.cloth_image_reach(visual_key, cloth_recipe)
                   if visual_key else 0)
    for axis, spaces, model_key, reach_count, empty_note in (
            ("clothing", cloth_spaces, visual_key, cloth_reach,
             tr("這張圖沒有可用的衣著裁切(背影,或人物在畫面裡太小)。")),
            ("exposure", [cover["space"]], cover["model"],
             regions_mod.cover_image_reach(cover_recipe),
             tr("這張圖量不到可比的身體區域(人太小,或只有半身)。"))):
        if model_key is None:
            # 只有衣著吃 DINO;穿著程度的 model_key 是演算法名稱,永遠不是 None。
            out[axis] = _axis_note(False, "off", tr("DINOv2 關閉,衣著軸無法使用。"))
            continue
        axis_name = (cover["axis"] if axis != "clothing"
                     else regions_mod.SAM2_AXIS_OF[regions_mod.AXIS_CLOTHING]
                     if cloth_recipe == regions_mod.RECIPE_SAM2
                     else regions_mod.AXIS_CLOTHING)
        info = regions_mod.reach(axis_name, reach_count)
        if not regions_mod.image_axis_done(axis_name, image_id):
            out[axis] = _axis_note(False, "index", info["text"] or
                                   tr("這張圖還沒建到這個索引(設定頁可一鍵建立)。"))
            continue
        if info["state"] == "empty":
            out[axis] = _axis_note(False, "empty", info["text"])
            continue
        if not instances:
            out[axis] = _axis_note(False, "image", tr("這張圖沒有偵測到人。"))
            continue
        mine_cloth = db.query(
            f"SELECT 1 FROM region_embeddings WHERE scope=? AND model=? "
            f"AND space IN ({','.join('?' * len(spaces))}) "
            f"AND ref_id IN ({','.join('?' * len(instances))}) LIMIT 1",
            (regions_mod.SCOPE_POSE_INSTANCE, model_key, *spaces, *instances))
        out[axis] = (_axis_note(True, "ok", info["text"] or tr("這張圖有可比的裁切。"))
                     if mine_cloth else _axis_note(False, "image", empty_note))
    return out


# ---------- screenshot → source (查詢圖片來自圖庫外部) ----------

# 和找相似同一組權重(見 SIMILAR_*):截圖找出處也是「長得像」的問題。
BY_IMAGE_CLIP_WEIGHT = SIMILAR_CLIP_WEIGHT
BY_IMAGE_DINO_WEIGHT = SIMILAR_DINO_WEIGHT
BY_IMAGE_RERANK_MIN = 60          # never re-rank fewer than this many candidates
BY_IMAGE_RERANK_MAX = 200         # …nor more (each frame costs one DINO forward)
BY_IMAGE_FRAME_BATCH = 16        # bound DINO activations without shrinking the pool
_RRF_K = 60.0


_REGION_SCOPE_SQL = {
    "image": """SELECT r.ref_id, r.vector FROM region_embeddings r
                JOIN images i ON i.id = r.ref_id
                WHERE r.scope='image' AND i.missing = 0
                  AND r.space = ? AND r.model = ?
                ORDER BY r.ref_id""",
    "video_pose_instance": """SELECT r.ref_id, r.vector FROM region_embeddings r
                              JOIN video_pose_instances p ON p.id = r.ref_id
                              JOIN videos v ON v.id = p.video_id
                              WHERE r.scope='video_pose_instance' AND v.missing = 0
                                AND r.space = ? AND r.model = ?
                              ORDER BY r.ref_id""",
    "pose_instance": """SELECT r.ref_id, r.vector FROM region_embeddings r
                        JOIN pose_instances p ON p.id = r.ref_id
                        JOIN images i ON i.id = p.image_id
                        WHERE r.scope='pose_instance' AND i.missing = 0
                          AND r.space = ? AND r.model = ?
                        ORDER BY r.ref_id""",
}


def _stack_blob_vectors(rows) -> np.ndarray:
    return (np.vstack([util.from_f32_blob(r["vector"]) for r in rows])
            if rows else np.zeros((0, 1), dtype=np.float32))


def region_matrix(space: str, model: str,
                  scope: str = "image") -> tuple[list[int], np.ndarray]:
    """One neighborhood axis as (ref_ids, matrix N x dim), cached like the CLIP
    and video matrices. Every axis is its own space: a scene vector (pooled
    patch tokens) and a whole-frame vector (CLS) are never comparable, so they
    are never loaded into the same matrix.

    `scope='pose_instance'` returns per-person rows (clothing); the ref_ids are
    pose_instances.id, and search.py maps them back to images.
    `scope='video_pose_instance'` is the same thing for one person in one
    sampled video frame — ref_ids are video_pose_instances.id, mapped back to
    a **frame** (video_id, ts) rather than to a video."""
    key = (scope, space, model)
    with _region_cache_lock:
        if key not in _region_cache:
            sql = _REGION_SCOPE_SQL.get(scope, _REGION_SCOPE_SQL["pose_instance"])
            rows = db.query(sql, (space, model))
            ids = [int(r["ref_id"]) for r in rows]
            _region_cache[key] = (ids, _stack_blob_vectors(rows))
        return _region_cache[key]


def video_frame_region_matrix(space: str, model: str
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One axis over sampled video frames: (video_ids, timestamps, matrix).

    The photo side of the same axis lives in `region_matrix`; this one is
    separate because a frame has no id to be a ref_id — `video_frames` is
    written with INSERT OR REPLACE (REPLACE reissues the rowid) and the same
    instant already has two rows, one per model. The vectors are in the *same*
    `space` as the photos', so the two matrices rank against one query vector
    and the scores are directly comparable; only the addressing differs.
    """
    key = ("video_frame", space, model)
    with _region_cache_lock:
        hit = _video_region_cache.get(key)
        if hit is None:
            rows = db.query(
                f"""SELECT r.video_id, r.ts, r.vector FROM video_frame_regions r
                   JOIN videos v ON v.id = r.video_id
                   WHERE v.missing = 0 AND r.space = ? AND r.model = ?
                     AND {db.not_reference_frame("r")}
                   ORDER BY r.video_id, r.ts""", (space, model))
            vids = np.array([int(r["video_id"]) for r in rows], dtype=np.int64)
            ts = np.array([float(r["ts"]) for r in rows], dtype=np.float64)
            hit = (vids, ts, _stack_blob_vectors(rows))
            _video_region_cache[key] = hit
        return hit


def _video_instance_frame_map() -> dict[int, tuple[int, float]]:
    """video_pose_instances.id -> (video_id, ts), for frames still on disk.

    The counterpart of `_instance_image_map`, and cached the same way: a
    person-scoped axis has to collapse onto whatever the candidate really is,
    and for video that is a frame, never a whole video. Collapsing to the video
    here would let one instant's clothing answer for another's.
    """
    global _video_instance_map_cache
    with _region_cache_lock:
        if _video_instance_map_cache is None:
            _video_instance_map_cache = {
                int(r["id"]): (int(r["video_id"]), float(r["ts"])) for r in db.query(
                    "SELECT p.id, p.video_id, p.ts FROM video_pose_instances p "
                    "JOIN videos v ON v.id = p.video_id WHERE v.missing = 0 "
                    f"AND {db.not_reference_frame('p')}")}
        return _video_instance_map_cache


def _instance_image_map() -> dict[int, int]:
    """pose_instances.id → images.id for non-missing images.

    Cached with the region matrices, and invalidated with them: every clothing
    query needs the whole map to collapse person scores onto photos, and a full
    scan of pose_instances per query is the one part of that axis that grows
    with the library rather than with the answer.
    """
    global _instance_map_cache
    with _region_cache_lock:
        if _instance_map_cache is None:
            _instance_map_cache = {int(r["id"]): int(r["image_id"]) for r in db.query(
                "SELECT p.id, p.image_id FROM pose_instances p "
                "JOIN images i ON i.id = p.image_id WHERE i.missing = 0")}
        return _instance_map_cache


# Per-part coverage mismatch penalty and whole-body exposure-profile weight used
# by _clothing_family_instance_scores. Kept bounded so cosine similarities are
# shifted monotonically via ``(s + 1) * f - 1`` rather than flipping negative
# cosines, and stay bit-identical (f == 1.0) when exposure is unbuilt or equal.
CLOTH_PART_MISMATCH_PENALTY = 0.15
CLOTH_PARTIAL_NUDITY_THRESHOLD = 0.70
CLOTH_EXPOSURE_PROFILE_WEIGHT = 0.18
CLOTH_EXPOSURE_CLOTHED_WEIGHT = 0.10


def _merge_sam2_coverage(box_vec: np.ndarray | None,
                         sam2_vec: np.ndarray) -> np.ndarray:
    """Lift a 4-d SAM2 coverage vector ``(upper, lower)`` into the 8-d
    ``(upper, arms, lower, legs)`` layout, retaining ``arms`` and ``legs`` from
    ``box_vec`` when available so sleeve/glove/stocking coverage is preserved.
    """
    out = (box_vec.astype(np.float32).copy()
           if box_vec is not None and len(box_vec) == 8
           else np.zeros(8, dtype=np.float32))
    # COVER_PARTS_SAM2 = ("upper", "lower") -> indices 0 and 2 in COVER_PARTS.
    for sam_idx, full_idx in ((0, 0), (1, 2)):
        if float(sam2_vec[2 + sam_idx]) >= 0.5:
            out[full_idx] = float(sam2_vec[sam_idx])
            out[4 + full_idx] = 1.0
    return out


def _coverage_by_instance(scope: str = "pose_instance",
                          recipe: str = "box") -> dict[int, np.ndarray]:
    """{instance_id: coverage vector} from the exposure axis, or empty.

    Empty is the normal case until that axis is built, and every caller must
    keep working then — the clothing axis existed first and must not start
    depending on a backfill nobody has run.

    **一個 scope 一份。** `pose_instances.id` 和 `video_pose_instances.id` 是兩條
    各自的序號,5 號可能同時是某張照片裡的人和某一幀裡的人 —— 合成一份的話,
    一張照片的覆蓋率會拿去替一張幀的衣著加權,而且不會有任何錯誤訊息。
    """
    from . import regions
    def read(space: str, model: str, dim: int) -> dict[int, np.ndarray]:
        ids, matrix = region_matrix(space, model, scope=scope)
        if matrix.shape[0] == 0 or matrix.shape[1] != dim:
            return {}
        return {int(ref): matrix[i] for i, ref in enumerate(ids)}

    box = read(regions.COVER_SPACE, regions.COVER_MODEL, regions.COVER_DIM)
    if recipe != regions.RECIPE_SAM2:
        return box
    # Prefer the silhouette measurement for upper/lower, while keeping arms/legs
    # from the box measurement when present so limb garments (gloves, sleeves,
    # stockings) remain visible to partial-nudity co-ranking.
    sam2 = read(regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2,
                regions.COVER_DIM_SAM2)
    if not sam2:
        return box
    merged = dict(box)
    for ref_id, svec in sam2.items():
        merged[ref_id] = _merge_sam2_coverage(box.get(ref_id), svec)
    return merged


def _instance_confidence(coverage: dict[int, np.ndarray], instance_id: int,
                         part: str) -> float | None:
    """How much of `part` is covered on one person — None if never measured.

    None and 0.0 are different answers ("we did not look" vs "bare"), so this
    never collapses them: the callers weight with 1.0 on None, which is exactly
    the behaviour from before there was an exposure axis.
    """
    from . import regions
    vector = coverage.get(instance_id)
    if vector is None:
        return None
    parts = (regions.COVER_PARTS_SAM2
             if len(vector) == regions.COVER_DIM_SAM2 else regions.COVER_PARTS)
    if part == regions.CLOTH_PERSON_PART:
        vals = []
        for idx, name in enumerate(parts):
            if float(vector[len(parts) + idx]) >= 0.5 and name in regions.CLOTH_PARTS:
                vals.append(float(vector[idx]))
        limb_vals = [float(vector[idx]) for idx, name in enumerate(parts)
                     if float(vector[len(parts) + idx]) >= 0.5
                     and name not in regions.CLOTH_PARTS]
        if not vals and not limb_vals:
            return None
        core_mean = sum(vals) / len(vals) if vals else 0.0
        limb_peak = max(limb_vals) * 0.75 if limb_vals else 0.0
        return max(core_mean, limb_peak) if vals else max(limb_vals)
    if part not in parts:
        return None
    i = parts.index(part)
    if float(vector[len(parts) + i]) < 0.5:
        return None                       # this region was not measurable
    return float(vector[i])


def _max_confidence(coverage: dict[int, np.ndarray], instance_ids: list[int],
                    part: str) -> float | None:
    """The query photo's coverage for one part: the most-covered person in it.

    max, not mean, because the clothing axis already takes the best-matching
    person; averaging in a bystander cropped at the shoulder would understate
    how much garment the query really offers.
    """
    values = [c for c in (_instance_confidence(coverage, i, part)
                          for i in instance_ids) if c is not None]
    return max(values) if values else None


def _cloth_confidence(query: float | None, candidate: float | None) -> float:
    """Weight for one part of one comparison: min of the two sides, floored.

    min because evidence about a garment needs cloth on *both* people — a
    jacket compared against a bare torso is not a comparison of jackets. The
    floor keeps two bare torsos comparable to each other (all weights equal =
    the old unweighted average) instead of dividing by zero.
    """
    from . import regions
    if query is None or candidate is None:
        return 1.0
    return max(min(query, candidate), regions.CLOTH_MIN_CONFIDENCE)


def _cloth_part_agreement(query: float | None, candidate: float | None) -> float:
    """Monotonic factor in ``[1 - CLOTH_PART_MISMATCH_PENALTY, 1.0]`` penalising
    one side being dressed while the other is bare.

    Without this, ``total / counts`` cancels out ``_cloth_confidence`` whenever
    only one part is shared or both parts are equally bare, letting a bare
    skeleton crop score at full strength against a jacket.
    """
    if query is None or candidate is None:
        return 1.0
    return 1.0 - CLOTH_PART_MISMATCH_PENALTY * abs(float(query) - float(candidate))


def _to_8d_profile(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    if len(vec) == 8:
        return vec
    if len(vec) == 4:
        return _merge_sam2_coverage(None, vec)
    return None


def _exposure_profile_factor(q_raw: np.ndarray | None,
                             c_raw: np.ndarray | None) -> float:
    """Whole-body coverage consistency factor between query person ``q`` and
    candidate person ``c``, supporting arbitrary partial-nudity + partial-dress
    combinations (not limited to an upper/lower split).

    Combines three complementary signals on ``(upper, arms, lower, legs)``:
      * ``region_sim``: agreement on regions *both* photos actually show (never
        penalises an out-of-frame limb/torso);
      * ``min_core``: minimum coverage on visible core regions (``upper``,
        ``lower``) — captures whether partial/full nudity is present anywhere on
        the torso or hips, even if upper vs lower is swapped;
      * ``max_any``: peak coverage across *all* visible regions including arms
        and legs — captures localized wear (gloves, sleeves, stockings, open
        jackets, aprons) so full nudes do not outrank partial outfits.
    """
    qv = _to_8d_profile(q_raw)
    cv = _to_8d_profile(c_raw)
    if qv is None or cv is None:
        return 1.0
    qr, qp = qv[:4], qv[4:] >= 0.5
    cr, cp = cv[:4], cv[4:] >= 0.5
    if not qp.any() or not cp.any():
        return 1.0
    shared = qp & cp
    region_sim: float | None = None
    if shared.any():
        region_sim = 1.0 - float(np.abs(qr[shared] - cr[shared]).mean())

    q_core_present = qp[[0, 2]]
    q_min_core = (float(qr[[0, 2]][q_core_present].min())
                  if q_core_present.any() else None)
    partial_nude = q_min_core is not None and q_min_core < CLOTH_PARTIAL_NUDITY_THRESHOLD

    if not partial_nude:
        if region_sim is None:
            return 1.0
        return (1.0 - CLOTH_EXPOSURE_CLOTHED_WEIGHT) + CLOTH_EXPOSURE_CLOTHED_WEIGHT * region_sim

    c_core_present = cp[[0, 2]]
    c_min_core = (float(cr[[0, 2]][c_core_present].min())
                  if c_core_present.any() else float(cr[cp].min()))
    q_max_any = float(qr[qp].max())
    c_max_any = float(cr[cp].max())
    min_core_sim = 1.0 - abs(q_min_core - c_min_core)
    max_any_sim = 1.0 - abs(q_max_any - c_max_any)
    if region_sim is None:
        profile_sim = 0.5 * min_core_sim + 0.5 * max_any_sim
    else:
        profile_sim = 0.50 * region_sim + 0.25 * min_core_sim + 0.25 * max_any_sim
    return (1.0 - CLOTH_EXPOSURE_PROFILE_WEIGHT) + CLOTH_EXPOSURE_PROFILE_WEIGHT * profile_sim


def _scale_cosine(score: float, factor: float) -> float:
    """Monotonically scale a cosine in ``[-1, 1]`` by ``factor`` in ``(0, 1]``.

    Plain multiplication ``score * factor`` raises negative cosines toward zero;
    shifting through ``[-1, 1] -> [0, 2]`` keeps ordering monotonic everywhere
    and is the exact identity at ``factor == 1.0``.
    """
    if factor >= 1.0 - 1e-9:
        return score
    return (score + 1.0) * factor - 1.0


def _cloth_color_reliability(query: float | None, candidate: float | None) -> float:
    """How much a colour match should affect rank, not just the part average."""
    from . import regions
    if query is None or candidate is None:
        return 1.0
    return max(regions.CLOTH_COLOR_MIN_ROUTE_SCALE,
               min(1.0, min(query, candidate) / regions.CLOTH_LOW_CONFIDENCE))


def _clothing_sides(include_images: bool, include_frames: bool,
                    recipe: str = "box") -> list[tuple]:
    """候選的兩側:(scope, instance→owner, coverage, owner→候選鍵)。

    照片那一側與抽樣幀那一側**從頭到尾分開走**,只在候選鍵那一層才合流:兩張表
    的 id 是兩條各自的序號,提早合併會讓 5 號照片人的分數安靜地掛到 5 號幀人身上。
    """
    from . import regions
    sides: list[tuple] = []
    if include_images:
        sides.append((regions.SCOPE_POSE_INSTANCE, _instance_image_map(),
                      _coverage_by_instance(regions.SCOPE_POSE_INSTANCE, recipe),
                      _image_cand))
    if include_frames:
        sides.append((regions.SCOPE_VIDEO_POSE_INSTANCE, _video_instance_frame_map(),
                      _coverage_by_instance(regions.SCOPE_VIDEO_POSE_INSTANCE, recipe),
                      lambda owner: _frame_cand(*owner)))
    return sides


def _clothing_query_coverage(centre_scope: str, query_instances: list[int],
                             meta: dict, frame: bool, recipe: str = "box"
                             ) -> dict[str, float | None]:
    """查詢那幾個人每個部位有多少布可比(來自穿著程度軸),並把「露出比例高」
    的提醒寫進 meta。那根軸沒建時每個值都是 None,下游的權重全是 1.0。"""
    from . import regions
    centre_coverage = _coverage_by_instance(centre_scope, recipe)
    meta["coverage_recipe"] = recipe
    region_measured = {part: _max_confidence(centre_coverage, query_instances, part)
                       for part in regions.CLOTH_PARTS}
    measured = {p: c for p, c in region_measured.items() if c is not None}
    parts = regions.cloth_parts(recipe)
    query_confidence = {part: _max_confidence(centre_coverage, query_instances, part)
                        for part in parts}
    if measured:
        meta["query_coverage"] = {p: round(c, 3) for p, c in measured.items()}
        effective_vals = [c for c in query_confidence.values() if c is not None]
        mean_cover = (sum(effective_vals) / len(effective_vals)
                      if effective_vals else sum(measured.values()) / len(measured))
        meta["low_confidence"] = mean_cover < regions.CLOTH_LOW_CONFIDENCE
        if meta["low_confidence"]:
            # The user's own observation, and the reason the exposure axis
            # exists: with this little cloth in the crop, DINO and CLIP are
            # describing skin and body shape, and the axis should say so rather
            # than present a confident ranking of the wrong thing.
            meta.setdefault("notes", []).append(
                tr("這一幀露出的比例高,衣著方向能比對的布料很少 ——"
                   "結果比較接近「身形與膚色相近」,不是「穿得像」。") if frame else
                tr("這張圖露出的比例高,衣著方向能比對的布料很少 ——"
                   "結果比較接近「身形與膚色相近」,不是「穿得像」。"))
    return query_confidence


def _all_exposed_in_nudenet(scope: str, instance_ids: list[int]) -> bool:
    """True when NudeNet indexed at least one of ``instance_ids`` and saw only
    exposed body parts (zero covered parts) on every indexed person."""
    if not instance_ids:
        return False
    placeholders = ",".join("?" * len(instance_ids))
    rows = db.query(
        f"SELECT breast, genitalia, buttocks, belly, anus FROM nudenet_persons "
        f"WHERE scope=? AND error IS NULL AND ref_id IN ({placeholders})",
        (scope, *(int(i) for i in instance_ids)))
    if not rows:
        return False
    saw_exposed = False
    for r in rows:
        vals = [int(r[col] or 0) for col in ("breast", "genitalia", "buttocks", "belly", "anus")]
        if any(v == 1 for v in vals):
            return False
        if any(v == 2 for v in vals):
            saw_exposed = True
        else:
            return False
    return saw_exposed


def _no_clothing_crop_reason(scope: str, instance_ids: list[int], recipe: str,
                             *, frame: bool = False,
                             single_person: bool = False) -> str:
    """Explain honestly why a person or media item produced no clothing vector."""
    from . import regions
    if _all_exposed_in_nudenet(scope, instance_ids):
        if recipe == regions.RECIPE_SAM2:
            if single_person:
                return tr("這個人物沒有可用的衣著裁切(偵測到的區域幾乎全為裸露；若要找相似裸露狀態請改用「穿著程度」方向)。")
            return (tr("這一幀沒有可用的衣著裁切(偵測到的區域幾乎全為裸露；若要找相似裸露狀態請改用「穿著程度」方向)。")
                    if frame else
                    tr("這張圖沒有可用的衣著裁切(偵測到的區域幾乎全為裸露；若要找相似裸露狀態請改用「穿著程度」方向)。"))
        if single_person:
            return tr("這個人物沒有可用的衣著裁切(偵測到的部位皆為裸露、無遮蔽衣物框；建議改用「穿著程度」，或若有局部穿搭可將衣著切換為 SAM2 輪廓版)。")
        return (tr("這一幀沒有可用的衣著裁切(偵測到的部位皆為裸露、無遮蔽衣物框；建議改用「穿著程度」，或若有局部穿搭可將衣著切換為 SAM2 輪廓版)。")
                if frame else
                tr("這張圖沒有可用的衣著裁切(偵測到的部位皆為裸露、無遮蔽衣物框；建議改用「穿著程度」，或若有局部穿搭可將衣著切換為 SAM2 輪廓版)。"))
    if single_person:
        return tr("這個人物沒有可用的衣著裁切(背影,或人物在畫面裡太小)。")
    return (tr("這一幀沒有可用的衣著裁切(背影,或人物在畫面裡太小)。")
            if frame else
            tr("這張圖沒有可用的衣著裁切(背影,或人物在畫面裡太小)。"))


def _clothing_family_weights(query_confidence: dict[str, float | None]) -> dict[str, float]:
    """RRF weights after reducing colour when the query contains little cloth."""
    from . import regions
    weights = dict(regions.CLOTH_FAMILY_WEIGHTS)
    measured = [c for c in query_confidence.values() if c is not None]
    if measured:
        scale = max(regions.CLOTH_COLOR_MIN_ROUTE_SCALE,
                    min(1.0, (sum(measured) / len(measured))
                        / regions.CLOTH_LOW_CONFIDENCE))
        weights["color"] *= scale
    return weights


def _clothing_family_instance_scores(centre_scope: str, centre_owner,
                                     query_instances: list[int],
                                     query_confidence: dict[str, float | None],
                                     sides: list[tuple], recipe: str = "box"
                                     ) -> dict[str, dict[tuple[str, int], tuple[float, object]]]:
    """三個 family 各自對**每個候選人物**的分數:
    {family: {(scope, instance_id): (score, owner)}}。

    這是衣著軸唯一算相似度的地方,兩個呼叫端共用:`clothing_scores` 把它收成
    媒體(一張圖任一人像就算像,與姿勢軸同一條規則);`clothing_instance_scores`
    留在人物層,先在同一個人身上把三個 family 融合完,再交給組合搜尋 ——
    否則甲的 DINO 配乙的顏色會被算成同一個人的良好匹配。

    每個查詢人物各自與候選人物完成上下半身加權與遮露狀態一致性評分後,再跨查詢人物
    取最大值 —— 避免多人查詢時候選人的上身配查詢甲、下身配查詢乙。
    """
    from . import regions, visual_model
    model = visual_model.active_key()
    family_models = {"dino": model, "clip": models.primary_model(),
                     "color": regions.COLOR_MODEL}
    query_set = set(query_instances)
    placeholders = ",".join("?" * len(query_instances))
    centre_coverage = _coverage_by_instance(centre_scope, recipe)
    parts = regions.cloth_parts(recipe)
    out: dict[str, dict[tuple[str, int], tuple[float, object]]] = {}
    for family, family_model in family_models.items():
        if family_model is None:
            continue
        # Fetch query vectors keyed by (query_instance_id, part) so multi-person
        # queries never stitch Person A's top onto Person B's bottom.
        q_by_person: dict[int, dict[str, np.ndarray]] = {}
        for part in parts:
            space = regions.cloth_space(part, family, recipe)
            qrows = db.query(
                "SELECT ref_id, vector FROM region_embeddings "
                "WHERE scope=? AND space=? AND model=? "
                f"AND ref_id IN ({placeholders})",
                (centre_scope, space, family_model, *query_instances))
            for r in qrows:
                q_by_person.setdefault(int(r["ref_id"]), {})[part] = np.frombuffer(
                    r["vector"], dtype=np.float32)
        if not q_by_person:
            continue

        per_instance: dict[tuple[str, int], tuple[float, object]] = {}
        for scope, owner_of, coverage, _to_cand in sides:
            part_matrices: dict[str, tuple[list[int], np.ndarray]] = {}
            for part in parts:
                space = regions.cloth_space(part, family, recipe)
                ids, matrix = region_matrix(space, family_model, scope=scope)
                if matrix.shape[0] > 0:
                    part_matrices[part] = (ids, matrix)
            if not part_matrices:
                continue

            best_for_cand: dict[int, float] = {}
            for q_id, q_parts in q_by_person.items():
                q_raw_cov = centre_coverage.get(q_id)
                q_part_cov = {
                    part: (_instance_confidence(centre_coverage, q_id, part)
                           if q_raw_cov is not None else query_confidence.get(part))
                    for part in parts
                }
                sums: dict[int, float] = {}
                counts: dict[int, float] = {}
                color_reliability: dict[int, float] = {}
                color_parts: dict[int, int] = {}
                for part, qvec in q_parts.items():
                    entry = part_matrices.get(part)
                    if entry is None:
                        continue
                    ids, matrix = entry
                    if qvec.shape[0] != matrix.shape[1]:
                        continue
                    sims = matrix @ qvec
                    qp_cov = q_part_cov.get(part)
                    for i, instance_id in enumerate(ids):
                        if scope == centre_scope and instance_id in query_set:
                            continue
                        candidate_confidence = _instance_confidence(coverage, instance_id, part)
                        weight = _cloth_confidence(qp_cov, candidate_confidence)
                        agree = _cloth_part_agreement(qp_cov, candidate_confidence)
                        adj_sim = _scale_cosine(float(sims[i]), agree)
                        sums[instance_id] = sums.get(instance_id, 0.0) + weight * adj_sim
                        counts[instance_id] = counts.get(instance_id, 0.0) + weight
                        if family == "color":
                            color_reliability[instance_id] = color_reliability.get(instance_id, 0.0) + \
                                _cloth_color_reliability(qp_cov, candidate_confidence)
                            color_parts[instance_id] = color_parts.get(instance_id, 0) + 1
                for instance_id, total in sums.items():
                    owner = owner_of.get(instance_id)
                    if owner is None or (scope == centre_scope and owner == centre_owner):
                        continue
                    score = total / counts[instance_id]
                    prof_factor = _exposure_profile_factor(q_raw_cov, coverage.get(instance_id))
                    score = _scale_cosine(score, prof_factor)
                    if family == "color":
                        rel = color_reliability[instance_id] / color_parts[instance_id]
                        score = _scale_cosine(score, rel) if score < 0 else score * rel
                    prev = best_for_cand.get(instance_id)
                    if prev is None or score > prev:
                        best_for_cand[instance_id] = score

            for instance_id, score in best_for_cand.items():
                per_instance[(scope, int(instance_id))] = (score, owner_of[instance_id])
        if per_instance:
            out[family] = per_instance
    return out


def _clothing_meta(recipe: str = "box", note: str | None = None
                   ) -> tuple[dict, dict | None, str | None]:
    """衣著軸的 meta 與 reach。model 是 None 時第三個值是給使用者看的原因。

    ``recipe`` 決定讀哪一組 space、reach 用哪一根軸的進度記號;meta 會帶上
    版本資訊,讓回應說得出「這次是哪一版的衣著特徵」。"""
    from . import regions, visual_model
    model = visual_model.active_key()
    clip_key = models.primary_model()
    # Not "weights": neighborhood() adds its own "weight" (this axis's share of
    # the query) to the same dict, and two near-identical keys meaning
    # different things is a trap for whoever reads the API.
    meta = {"space": "clothing", "model": model, "clip_model": clip_key,
            "family_weights": dict(regions.CLOTH_FAMILY_WEIGHTS)}
    meta.update(regions.recipe_meta(regions.AXIS_CLOTHING, recipe, note))
    if note:
        meta["notes"] = list(meta.get("notes") or ()) + [note]
    if model is None:
        return meta, None, tr("DINOv2 關閉,衣著軸無法使用。")
    reach_axis = (regions.SAM2_AXIS_OF[regions.AXIS_CLOTHING]
                  if recipe == regions.RECIPE_SAM2 else regions.AXIS_CLOTHING)
    info = regions.reach(reach_axis, regions.cloth_image_reach(model, recipe))
    meta["coverage"] = info["coverage"]
    meta["vectors"] = info["images"]
    meta["reach"] = info["state"]
    meta["reach_note"] = info["text"]
    return meta, info, None


def clothing_scores(image_id: int | None = None, include_images: bool = True,
                    include_frames: bool = False, *,
                    frame: tuple[int, float] | None = None
                    ) -> tuple[dict[tuple, float], str | None, dict]:
    """Photo/frame candidate scores for "wearing something like this".

    Three families answer three different questions about the same garment
    crops, and they are combined at the rank level with the weights in
    regions.CLOTH_FAMILY_WEIGHTS (0.50 masked look / 0.40 wording / 0.10 colour):

      dino   how it looks — cut, texture, folds
      clip   what it would be called — "black dress", "denim jacket"
      color  the actual hue histogram, because both embeddings routinely treat
             black and navy as the same thing

    Upper and lower body are averaged over whatever both sides actually have,
    so a photo cropped at the waist still matches on its top. Person-level
    scores collapse to the image with max(), matching the existing pose rule
    that any one person matching makes the photo a match.

    The average is weighted by garment coverage (the exposure axis), because
    this axis has one systematic failure: when someone wears very little, the
    crop is skin and body shape, and "same clothes" quietly becomes "same
    amount of bare skin". Weighting by min(coverage) per part demotes the
    evidence that is not really about a garment, and when the whole query is
    like that, `meta` says so instead of presenting a confident ranking of the
    wrong thing. With the exposure axis unbuilt every weight is 1.0 and this is
    the same function it was before.

    相似度本身算在 `_clothing_family_instance_scores`(人物層);這裡只做
    「收成媒體 → 三個 family 在媒體層融合」,與它剛出現時逐位元相同。
    """
    from . import regions

    recipe, recipe_note = regions.effective_recipe(regions.AXIS_CLOTHING,
                                                   include_images, include_frames)
    meta, info, off = _clothing_meta(recipe, recipe_note)
    if off:
        return {}, off, meta

    # 中心是照片還是一張抽樣幀 —— 只換「查詢那幾個人從哪一張表拿」,比較的算術
    # 一行都不動(照片與幀的衣著向量寫在同一組 space、同一組模型)。
    if frame is None:
        centre_scope, centre_owner = regions.SCOPE_POSE_INSTANCE, image_id
        query_instances = [int(r["id"]) for r in db.query(
            "SELECT id FROM pose_instances WHERE image_id=?", (image_id,))]
        empty_centre = tr("這張圖沒有偵測到人,無法比對衣著。")
    else:
        centre_scope = regions.SCOPE_VIDEO_POSE_INSTANCE
        centre_owner = (int(frame[0]), float(frame[1]))
        query_instances = [int(r["id"]) for r in db.query(
            "SELECT id FROM video_pose_instances WHERE video_id=? AND ts=?",
            centre_owner)]
        empty_centre = tr("這一幀沒有偵測到人,無法比對衣著。")
    if not query_instances:
        return {}, empty_centre, meta

    query_confidence = _clothing_query_coverage(
        centre_scope, query_instances, meta, frame is not None, recipe)
    family_weights = _clothing_family_weights(query_confidence)
    meta["family_weights"] = family_weights
    meta["color_route_scale"] = round(
        family_weights["color"] / regions.CLOTH_FAMILY_WEIGHTS["color"], 3)
    sides = _clothing_sides(include_images, include_frames, recipe)
    to_cand = {scope: fn for scope, _owner_of, _coverage, fn in sides}
    by_family = _clothing_family_instance_scores(
        centre_scope, centre_owner, query_instances, query_confidence, sides, recipe)

    routes: list[tuple[str, float, dict]] = []
    for family, per_instance in by_family.items():
        per_cand: dict[tuple, float] = {}
        for (scope, _instance_id), (score, owner) in per_instance.items():
            cand = to_cand[scope](owner)
            per_cand[cand] = max(per_cand.get(cand, -1.0), score)
        routes.append((family, family_weights[family],
                       _rank_map(per_cand)))
    meta["families"] = sorted(by_family)
    if not routes:
        # Only blame the index when the index is actually behind.
        return {}, (info["text"] if info["state"] == "unbuilt"
                    else _no_clothing_crop_reason(
                        centre_scope, query_instances, recipe,
                        frame=frame is not None)), meta
    fused = _rrf_fuse(routes, sorted({c for _, _, r in routes for c in r}))
    return ({cand: score for cand, (score, _) in fused.items()},
            (info["text"] if info["state"] == "unbuilt" else None), meta)


def clothing_instance_scores(scope: str, instance_id: int,
                             include_images: bool = True,
                             include_frames: bool = False
                             ) -> tuple[dict[tuple[str, int], float], str | None, dict]:
    """人物層的衣著分數(組合搜尋用):一個查詢人物 → {(scope, instance_id): 分數}。

    三個 family 先在**同一個候選人物**身上以 rank-level RRF 融合,然後直接交出去,
    不收成媒體 —— 收成媒體是呼叫端的事,而且組合搜尋要先把這個人的衣著、姿勢、
    穿著程度綁在一起之後才會收。查詢端也是一個指定的人物,不是「參考裡最像的
    任何一個人」:使用者說的是「B 的衣著」,B 是哪一位由他指定。

    warning 不是 None 就是這個參考在衣著這根軸上沒有東西可比,呼叫端該要求換一個
    參考。meta 與 `clothing_scores` 同一組欄位。
    """
    from . import regions

    if scope not in (regions.SCOPE_POSE_INSTANCE, regions.SCOPE_VIDEO_POSE_INSTANCE):
        raise ValueError(f"unknown clothing scope: {scope!r}")
    recipe, recipe_note = regions.effective_recipe(regions.AXIS_CLOTHING,
                                                   include_images, include_frames)
    meta, info, off = _clothing_meta(recipe, recipe_note)
    if off:
        return {}, off, meta
    is_frame = scope == regions.SCOPE_VIDEO_POSE_INSTANCE
    if is_frame:
        rows = db.query("SELECT video_id, ts FROM video_pose_instances WHERE id=?",
                        (int(instance_id),))
        centre_owner = ((int(rows[0]["video_id"]), float(rows[0]["ts"]))
                        if rows else None)
    else:
        rows = db.query("SELECT image_id FROM pose_instances WHERE id=?",
                        (int(instance_id),))
        centre_owner = int(rows[0]["image_id"]) if rows else None
    if centre_owner is None:
        return {}, tr("找不到這個人物(可能已重新偵測)。"), meta
    query_instances = [int(instance_id)]
    query_confidence = _clothing_query_coverage(
        scope, query_instances, meta, is_frame, recipe)
    family_weights = _clothing_family_weights(query_confidence)
    meta["family_weights"] = family_weights
    meta["color_route_scale"] = round(
        family_weights["color"] / regions.CLOTH_FAMILY_WEIGHTS["color"], 3)
    sides = _clothing_sides(include_images, include_frames, recipe)
    by_family = _clothing_family_instance_scores(
        scope, centre_owner, query_instances, query_confidence, sides, recipe)
    routes = [(family, family_weights[family],
               _rank_map({key: score for key, (score, _owner) in per_instance.items()}))
              for family, per_instance in by_family.items()]
    meta["families"] = sorted(by_family)
    if not routes:
        return {}, (info["text"] if info["state"] == "unbuilt"
                    else _no_clothing_crop_reason(
                        scope, query_instances, recipe,
                        frame=is_frame, single_person=True)), meta
    fused = _rrf_fuse(routes, sorted({c for _, _, r in routes for c in r}))
    return ({key: score for key, (score, _) in fused.items()},
            (info["text"] if info["state"] == "unbuilt" else None), meta)


def exposure_scores(image_id: int | None = None, include_images: bool = True,
                    include_frames: bool = False, *,
                    frame: tuple[int, float] | None = None
                    ) -> tuple[dict[tuple, float], str | None, dict]:
    """Image-level or frame-level "wearing about this much" scores — the 穿著程度 axis."""
    from . import regions

    if frame is None:
        spec, meta, info = _exposure_meta(include_images, include_frames)
        query_instances = [int(r["id"]) for r in db.query(
            "SELECT id FROM pose_instances WHERE image_id=?", (image_id,))]
        if not query_instances:
            return {}, tr("這張圖沒有偵測到人,無法比較穿著程度。"), meta
        qvecs = _exposure_query_vectors(regions.SCOPE_POSE_INSTANCE, query_instances, spec)
        if not qvecs:
            return {}, tr("這張圖量不到可用的身體區域(人物太小,或只拍到頭部)。"), meta
        return _exposure_ranked(qvecs, meta, info, include_images, include_frames, spec,
                                skip_instances=set(query_instances), skip_image=image_id)

    video_id, ts = frame
    # 中心是一幀,所以這個查詢必然碰到幀:幀端沒建完就整個留在人物框版。
    spec, meta, info = _exposure_meta(include_images, True)
    query_instances = [int(r["id"]) for r in db.query(
        "SELECT id FROM video_pose_instances WHERE video_id=? AND ts=?",
        (int(video_id), float(ts)))]
    if not query_instances:
        return {}, tr("這一幀沒有偵測到人,無法比較穿著程度。"), meta
    qvecs = _exposure_query_vectors(regions.SCOPE_VIDEO_POSE_INSTANCE, query_instances,
                                    spec)
    if not qvecs:
        return {}, _no_frame_vector_note(
            spec["axis"], N_("穿著程度"), video_id, ts,
            tr("這一幀量不到可用的身體區域(人物太小,或只拍到頭部)。")), meta
    return _exposure_ranked(qvecs, meta, info, include_images, include_frames, spec,
                            skip_frame=(int(video_id), float(ts)))


def exposure_scores_from_frame(video_id: int, ts: float, include_images: bool = True,
                               include_frames: bool = True
                               ) -> tuple[dict[tuple, float], str | None, dict]:
    """穿著程度軸,中心是一張抽樣幀。"""
    return exposure_scores(None, include_images, include_frames, frame=(video_id, ts))


def _exposure_meta(include_images: bool = True, include_frames: bool = False
                   ) -> tuple[dict, dict, dict]:
    """這一次查詢用穿著程度的哪一版(`regions.cover_spec`),以及 meta 與 reach。

    兩種中心報的是同一組數字(圖庫建到哪裡)。版本在這裡決定一次,之後查詢向量、
    候選矩陣、進度記號都從同一個 spec 讀 —— 人物框版是 8 維、輪廓版是 4 維,
    混著讀只會被維度檢查安靜地擋成「沒有結果」。"""
    from . import regions
    recipe, note = regions.effective_recipe(regions.AXIS_EXPOSURE, include_images,
                                            include_frames)
    spec = regions.cover_spec(recipe)
    info = regions.reach(spec["axis"], regions.cover_image_reach(recipe))
    meta = {"space": spec["space"], "model": spec["model"],
            "parts": list(spec["parts"]), "coverage": info["coverage"],
            "vectors": info["images"], "reach": info["state"],
            "reach_note": info["text"]}
    meta.update(regions.recipe_meta(regions.AXIS_EXPOSURE, recipe, note))
    if note:
        meta["notes"] = list(meta.get("notes") or ()) + [note]
    return spec, meta, info


def _exposure_query_vectors(scope: str, instance_ids: list[int],
                            spec: dict | None = None) -> list[np.ndarray]:
    """中心那幾個人的覆蓋向量。維度不符的直接丟掉:那是舊索引的殘骸,拿它去比
    只會安靜地算出一個沒有意義的名次。"""
    from . import regions
    spec = spec or regions.cover_spec(regions.RECIPE_BOX)
    if not instance_ids:
        return []
    rows = db.query(
        f"SELECT vector FROM region_embeddings WHERE scope=? AND space=? AND model=? "
        f"AND ref_id IN ({','.join('?' * len(instance_ids))})",
        (scope, spec["space"], spec["model"], *instance_ids))
    return [v for v in (util.from_f32_blob(r["vector"]) for r in rows)
            if v.shape[0] == spec["dim"]]


def _exposure_best_of(qvecs: list[np.ndarray], matrix: np.ndarray,
                      spec: dict | None = None) -> np.ndarray | None:
    """每一列(一個候選人物)對查詢那幾個人的最佳穿著程度分數;無法比較之處是
    NaN,不是 0。維度不符(舊索引)回 None。

    距離 = 兩邊**都量到**的區域上 |a−b| 的平均;沒有共同區域就是 NaN,因為
    「無法比較」和「完全不同」是兩個答案,只有一個屬於排名。"""
    from . import regions
    spec = spec or regions.cover_spec(regions.RECIPE_BOX)
    parts = len(spec["parts"])
    if matrix.shape[0] == 0 or matrix.shape[1] != spec["dim"]:
        return None
    ratios, present = matrix[:, :parts], matrix[:, parts:]
    best = np.full(matrix.shape[0], np.nan, dtype=np.float32)
    for qvec in qvecs:
        shared = present * qvec[parts:]
        shared_count = shared.sum(axis=1)
        distance = (np.abs(ratios - qvec[:parts]) * shared).sum(axis=1)
        # NaN, not 0, where nothing is shared — and np.fmax then lets any
        # other person in the query photo answer for it.
        score = np.where(shared_count > 0,
                         1.0 - distance / np.maximum(shared_count, 1.0), np.nan)
        best = np.fmax(best, score)
    return best


def exposure_instance_scores(scope: str, instance_id: int,
                             include_images: bool = True,
                             include_frames: bool = False
                             ) -> tuple[dict[tuple[str, int], float], str | None, dict]:
    """人物層的穿著程度分數(組合搜尋用):一個查詢人物 → {(scope, instance_id): 分數}。

    與 `_exposure_ranked` 同一段算術(`_exposure_best_of`),差別只在不收成媒體:
    組合搜尋要先確認「穿這麼多的」和「衣著像的」是同一個人。量不到共同區域的
    候選人物不在 dict 裡(那是 unknown,不是 0)。

    warning 不是 None 就是這個參考在這根軸上量不到,呼叫端該要求換一個參考。
    """
    from . import regions

    if scope not in (regions.SCOPE_POSE_INSTANCE, regions.SCOPE_VIDEO_POSE_INSTANCE):
        raise ValueError(f"unknown exposure scope: {scope!r}")
    spec, meta, info = _exposure_meta(
        include_images, include_frames or scope == regions.SCOPE_VIDEO_POSE_INSTANCE)
    qvecs = _exposure_query_vectors(scope, [int(instance_id)], spec)
    if not qvecs:
        return {}, tr("這個人物量不到可用的身體區域(人物太小,或只拍到頭部)。"), meta
    out: dict[tuple[str, int], float] = {}
    sides = []
    if include_images:
        sides.append(regions.SCOPE_POSE_INSTANCE)
    if include_frames:
        sides.append(regions.SCOPE_VIDEO_POSE_INSTANCE)
    rows_seen = 0
    for side in sides:
        ids, matrix = region_matrix(spec["space"], spec["model"], scope=side)
        rows_seen += matrix.shape[0]
        best = _exposure_best_of(qvecs, matrix, spec)
        if best is None:
            if matrix.shape[0]:
                return {}, tr("穿著程度向量的維度不符,請重建這個軸的索引。"), meta
            continue
        for i, cand_id in enumerate(ids):
            if side == scope and int(cand_id) == int(instance_id):
                continue
            if np.isnan(best[i]):
                continue
            out[(side, int(cand_id))] = float(best[i])
    if rows_seen == 0:
        return {}, info["text"], meta
    if not out:
        return {}, (info["text"] if info["state"] == "unbuilt"
                    else tr("沒有其他人物量得到可以比較的身體區域。")), meta
    return out, (info["text"] if info["state"] == "unbuilt" else None), meta


def _exposure_ranked(qvecs: list[np.ndarray], meta: dict, info: dict,
                     include_images: bool, include_frames: bool,
                     spec: dict | None = None, *,
                     skip_instances: set | None = None,
                     skip_image: int | None = None,
                     skip_frame: tuple[int, float] | None = None
                     ) -> tuple[dict[tuple, float], str | None, dict]:
    """照片與抽樣幀對同一組查詢向量的排名。兩種中心共用,所以「哪裡算得出分數」
    這條規則不會在兩條路上各自長出第二個版本。"""
    from . import regions
    spec = spec or regions.cover_spec(regions.RECIPE_BOX)

    def best_of(matrix: np.ndarray) -> np.ndarray | None:
        return _exposure_best_of(qvecs, matrix, spec)

    scores: dict[tuple, float] = {}
    ids, matrix = region_matrix(spec["space"], spec["model"], scope="pose_instance")
    photo_rows = matrix.shape[0] if include_images else 0
    if photo_rows and matrix.shape[1] != spec["dim"]:
        return {}, tr("穿著程度向量的維度不符,請重建這個軸的索引。"), meta
    if photo_rows:
        best = best_of(matrix)
        instance_image = _instance_image_map()
        query_set = skip_instances or set()
        for i, instance_id in enumerate(ids):
            if instance_id in query_set or np.isnan(best[i]):
                continue
            target = instance_image.get(instance_id)
            if target is None or target == skip_image:
                continue
            cand = _image_cand(target)
            scores[cand] = max(scores.get(cand, -1.0), float(best[i]))

    frame_rows = 0
    if include_frames:
        fids, fmatrix = region_matrix(spec["space"], spec["model"],
                                      scope="video_pose_instance")
        frame_rows = fmatrix.shape[0]
        best = best_of(fmatrix)
        if best is not None:
            instance_frame = _video_instance_frame_map()
            meta["frame_candidates"] = frame_rows
            for i, instance_id in enumerate(fids):
                if np.isnan(best[i]):
                    continue
                frame = instance_frame.get(instance_id)
                if frame is None or frame == skip_frame:
                    continue
                cand = _frame_cand(*frame)
                scores[cand] = max(scores.get(cand, -1.0), float(best[i]))

    if photo_rows == 0 and frame_rows == 0:
        return {}, info["text"], meta
    if not scores:
        if info["state"] == "unbuilt":
            empty = info["text"]
        elif not include_frames:
            empty = tr("沒有其他照片量得到可以比較的身體區域。")
        elif not include_images:
            empty = tr("沒有其他抽樣幀量得到可以比較的身體區域。")
        else:
            empty = tr("沒有其他照片或抽樣幀量得到可以比較的身體區域。")
        return {}, empty, meta
    return scores, (info["text"] if info["state"] == "unbuilt" else None), meta


def similar_region(image_id: int, space: str, limit: int = 60) -> dict:
    """Nearest neighbors along one axis of the visual neighborhood.

    Same contract as similar_visual: raw cosine ranking, no threshold, the
    query excluded, and a `message` (with empty items) when the axis has not
    been built yet so the UI can offer the one-time backfill instead of showing
    an empty grid. Images with no vector in this space are simply absent — for
    the scene axis that means "the people fill this frame", for the interaction
    axis "there is no pair of people here", which are honest answers, not
    errors.
    """
    from . import regions, visual_model

    if space not in regions.ALL_SPACES:
        raise ValueError(f"unknown region space {space}")
    noun = regions.SPACE_WORDING[space]["noun"]
    model = visual_model.active_key()
    if model is None:
        return {"total": 0, "items": [],
                "message": tr("DINOv2 目前關閉,無法使用{axis}等視覺軸。",
                              axis=tr(noun))}
    ids, matrix = region_matrix(space, model)
    info = regions.reach(regions.SPACE_WORDING[space]["axis"], len(ids))
    if matrix.shape[0] == 0:
        # `empty` means finished-and-nothing-to-see; there is no button.
        return {"total": 0, "items": [], "message": info["text"],
                "reach": info["state"]}
    qvec = regions.get_vector(regions.SCOPE_IMAGE, image_id, space, model)
    if qvec is None:
        return {"total": 0, "items": [],
                "message": _no_vector_note(space, image_id, info)}
    if qvec.shape[0] != matrix.shape[1]:
        return {"total": 0, "items": [],
                "message": tr("{axis}向量維度不符,請重建索引。", axis=tr(noun))}

    scores = matrix @ qvec
    order = [i for i in np.argsort(-scores) if ids[i] != image_id][:limit]
    if not order:
        return {"total": 0, "items": []}
    picked = [ids[i] for i in order]
    meta = util.hydrate_image_meta(
        picked, "id, path, width, height, taken_at, rating", where="")
    items = []
    for i in order:
        m = meta.get(ids[i])
        if m is None:
            continue
        score = round(float(scores[i]), 4)
        items.append(util.image_card(
            m, score=score, explain={"region_cosine": score, "space": space, "model": model}))
    out = {"total": len(items), "items": items, "reach": info["state"],
           "note": info["text"]}
    if space in (regions.SCENE_SPACE, regions.SCENE_SPACE_SAM2):
        recipe = (regions.RECIPE_SAM2 if space == regions.SCENE_SPACE_SAM2
                  else regions.RECIPE_BOX)
        out.update(regions.recipe_meta(regions.AXIS_SCENE, recipe, None))
    return out


def _axis_result(scores: dict[int, float], warning: str | None, meta: dict,
                 space: str, limit: int, explain: dict | None = None) -> dict:
    """One person-scoped axis's scores as a standalone result list.

    Shared by the single-axis entries so they cannot drift apart: same contract
    as similar_visual / similar_region — no threshold, the query already
    excluded, `reach` + `note` always present, and a `message` only when the
    axis could not answer at all.
    """
    if not scores:
        return {"total": 0, "items": [], "message": warning,
                "reach": meta.get("reach")}
    ranked = sorted(scores, key=lambda cand: -scores[cand])[:limit]
    rows = util.hydrate_image_meta(
        ranked, "id, path, width, height, taken_at, rating", where="")
    items = []
    for cand in ranked:
        row = rows.get(cand)
        if row is None:
            continue
        score = round(scores[cand], 4)
        items.append(util.image_card(
            row, score=score,
            explain={"space": space, f"{space}_score": score, **(explain or {})}))
    # Same pair as similar_region: `reach` says whether a build button belongs
    # on this empty-ish result, `note` is the one sentence to show.
    result = {"total": len(items), "items": items,
              "reach": meta.get("reach"), "note": meta.get("reach_note")}
    # Things this axis wants to say about *this query* rather than about the
    # library (e.g. "there is barely any cloth here to compare").
    if meta.get("notes"):
        result["notes"] = list(meta["notes"])
    for key in ("recipe", "recipe_label", "selected_recipe", "recipe_note"):
        if key in meta:
            result[key] = meta[key]
    if warning:
        result["message"] = warning
    return result


def similar_clothing(image_id: int, limit: int = 60) -> dict:
    """"Wearing something like this" as a standalone ranking."""
    scores, warning, meta = clothing_scores(image_id)
    scores = {cand[1]: v for cand, v in scores.items() if cand[0] == CAND_IMAGE}
    explain = {"families": meta.get("families", [])}
    if "low_confidence" in meta:
        # Only present once the exposure axis has been built; the UI fades the
        # whole direction on it, so it must not be invented when unknown.
        explain["low_confidence"] = meta["low_confidence"]
    return _axis_result(scores, warning, meta, "clothing", limit, explain)


def similar_exposure(image_id: int, limit: int = 60) -> dict:
    """"Dressed about like this" as a standalone ranking (穿著程度)."""
    scores, warning, meta = exposure_scores(image_id)
    return _axis_result({cand[1]: v for cand, v in scores.items()},
                        warning, meta, "exposure", limit,
                        {"parts": meta.get("parts", [])})


def _rrf_fuse(routes: list[tuple[str, float, dict[int, int]]],
              candidates: range | list[int],
              renormalize: bool = False) -> dict[int, tuple[float, dict]]:
    """Weighted Reciprocal Rank Fusion over candidates (delegates to ``util.rrf_fuse``)."""
    return util.rrf_fuse(routes, candidates, k=_RRF_K, renormalize=renormalize)


def _frame_thumbnail(video_id: int, ts: float):
    """The cached JPEG for one sampled frame, repaired via ffmpeg if the cache
    file was deleted. Returns None when the video file itself is gone."""
    from PIL import Image

    from . import image_io, video as video_mod

    path = video_mod.ensure_frame_thumbnail(video_id, int(round(ts * 1000)))
    if path is None or not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            return image_io.oriented_rgb(img)
    except Exception:
        return None


def search_by_image(image, media: str | None = None, limit: int = 60,
                    rerank: bool = True,
                    library: CandidateScope | tuple | None = None,
                    moments_only: bool = False) -> dict:
    """Rank the library against an image the user supplies from outside it.

    This is the "screenshot → source" entry point (legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md
    階段 0): the user has a frame but not the file it came from. Unlike
    similar_from_video_frame it needs no video_id — not knowing which video it
    was is precisely the user's problem.

    Two passes, both over vectors that already exist:

    1. CLIP recall. Photos and sampled video frames live in the *same* CLIP
       space (same model key, both L2-normalized), so one query vector ranks
       both sides and raw cosine is directly comparable between them.
    2. DINO re-rank of the top candidates. A screenshot is usually a
       re-encoded, cropped, sometimes subtitled copy of its source; CLIP
       happily rates a *semantically* similar frame from another video just as
       highly, while DINO's self-supervised features separate near-duplicates
       much more sharply. Frames have no stored DINO vector, so their cached
       thumbnails are embedded on demand — bounded by the candidate count, no
       new index, no background job.

    The uploaded image is never written to disk; only its vectors are used.

    ``library``(可省略):圖庫目前條件篩出來的 CandidateScope,見
    composition.library_candidates。有給就只在裡面排 —— 在第一輪召回時就先篩,
    重排池是從候選裡取的,不是先取池再篩(那樣池子可能整個被篩空)。「可能相關」
    的(soft_*)排在其他候選之後,卡片標 low_confidence。

    ``moments_only``:只在時刻收藏的那幾幀裡找(照片不看)。
    """
    from . import video as video_mod, visual_model

    key = models.primary_model()
    warnings: list[str] = []
    try:
        qclip = np.asarray(models.embed_images(key, [image])[0], dtype=np.float32)
    except Exception:
        return {"total": 0, "items": [], "warnings": [],
                "message": tr("無法載入搜尋模型，請稍後再試或到設定頁檢查模型狀態。")}

    media_l = (media or "all").lower()
    if media_l not in ("all", "photo", "video"):
        media_l = "all"
    include_images = media_l in ("all", "photo") and not moments_only
    include_videos = media_l in ("all", "video") and video_mod.is_enabled()

    # ---- pass 1: CLIP recall over both sides of the same space ----
    # candidates[i] = ("image", image_id, clip_cosine) | ("frame", (vid, ts), clip_cosine)
    candidates: list[tuple[str, object, float]] = []
    if include_images:
        ids, matrix = embedding_matrix(key)
        if matrix.shape[0] and matrix.shape[1] == qclip.shape[0]:
            sims = matrix @ qclip
            candidates.extend(("image", int(ids[i]), float(sims[i]))
                              for i in range(len(ids)))
    if include_videos:
        vids, ts_arr, vmatrix = video_frame_matrix(key)
        if vmatrix.shape[0] and vmatrix.shape[1] == qclip.shape[0]:
            vsims = vmatrix @ qclip
            rows = (np.flatnonzero(_moment_frame_mask(vids, ts_arr)) if moments_only
                    else range(len(vids)))
            candidates.extend(("frame", (int(vids[i]), float(ts_arr[i])), float(vsims[i]))
                              for i in rows)
    soft_images: set[int] | frozenset[int] = frozenset()
    soft_videos: set[int] | frozenset[int] = frozenset()
    if library is not None:
        library = CandidateScope(*library)
        soft_images, soft_videos = library.soft_images, library.soft_videos
        lib_images = library.images | soft_images
        lib_videos = library.videos | soft_videos
        candidates = [c for c in candidates
                      if (c[1] in lib_images if c[0] == "image" else c[1][0] in lib_videos)]
        if not candidates:
            return {"total": 0, "items": [], "warnings": [],
                    "message": tr("目前的圖庫條件篩不出任何照片或影片。")}

    if not candidates:
        return {"total": 0, "items": [], "warnings": [],
                "message": (tr("圖庫還沒有可搜尋的照片向量。") if media_l == "photo" else
                            tr("還沒有任何影片建立取樣幀索引。") if media_l == "video" else
                            tr("圖庫還沒有可搜尋的照片或影片取樣幀。"))}

    # 「可能相關」的不能把明顯對上的擠出重排池:先放明顯對上的。
    candidates.sort(key=lambda c: (
        (c[1] in soft_images) if c[0] == "image" else (c[1][0] in soft_videos), -c[2]))
    pool_size = min(max(limit, BY_IMAGE_RERANK_MIN), BY_IMAGE_RERANK_MAX, len(candidates))
    pool = candidates[:pool_size]

    clip_ranks = {i: rank for rank, i in enumerate(
        sorted(range(len(pool)), key=lambda i: -pool[i][2]), start=1)}
    routes: list[tuple[str, float, dict[int, int]]] = [
        ("clip", BY_IMAGE_CLIP_WEIGHT, clip_ranks)]

    # ---- pass 2: DINO re-rank of the candidate pool ----
    dino_cosines: dict[int, float] = {}
    dino_key = visual_model.active_key() if rerank else None
    if dino_key:
        try:
            qdino = np.asarray(visual_model.embed_images([image])[0], dtype=np.float32)
        except Exception:
            qdino = None
            warnings.append(tr("DINOv2 視覺模型載入失敗，這次只用 CLIP 排序。"))
        if qdino is not None:
            image_positions = {c[1]: i for i, c in enumerate(pool) if c[0] == "image"}
            if image_positions:
                rows = db.query(
                    f"SELECT image_id, vector FROM embeddings WHERE model=? AND image_id IN "
                    f"({','.join('?' * len(image_positions))})",
                    (dino_key, *image_positions.keys()))
                for row in rows:
                    vec = util.from_f32_blob(row["vector"])
                    if vec.shape[0] == qdino.shape[0]:
                        dino_cosines[image_positions[row["image_id"]]] = float(vec @ qdino)
            frame_pool = [(i, c[1]) for i, c in enumerate(pool) if c[0] == "frame"]
            if frame_pool:
                thumbs, positions = [], []
                for i, (vid, frame_ts) in frame_pool:
                    thumb = _frame_thumbnail(vid, frame_ts)
                    if thumb is not None:
                        thumbs.append(thumb)
                        positions.append(i)
                if thumbs:
                    try:
                        frame_cosines = {}
                        for start in range(0, len(thumbs), BY_IMAGE_FRAME_BATCH):
                            vecs = visual_model.embed_images(
                                thumbs[start:start + BY_IMAGE_FRAME_BATCH], key=dino_key)
                            for i, vec in zip(positions[start:start + BY_IMAGE_FRAME_BATCH], vecs):
                                frame_cosines[i] = float(np.asarray(vec, dtype=np.float32) @ qdino)
                        dino_cosines.update(frame_cosines)
                    except Exception:
                        warnings.append(tr("影片幀的視覺重排失敗，這次只用 CLIP 排序。"))
                    finally:
                        for thumb in thumbs:
                            thumb.close()
            if dino_cosines:
                order = sorted(dino_cosines, key=lambda i: -dino_cosines[i])
                routes.append(("dino", BY_IMAGE_DINO_WEIGHT,
                               {cand: rank for rank, cand in enumerate(order, start=1)}))
            missing = len(pool) - len(dino_cosines)
            if missing and len(routes) > 1:
                warnings.append(
                    tr("{n} 個候選沒有視覺向量（未建索引或缺少幀縮圖），"
                       "它們只用 CLIP 排序。", n=missing))

    fused = _rrf_fuse(routes, range(len(pool)), renormalize=True)

    def is_soft(i: int) -> bool:
        kind, ref, _ = pool[i]
        return ref in soft_images if kind == "image" else ref[0] in soft_videos

    ranked = sorted(fused, key=lambda i: (is_soft(i), -fused[i][0]))

    # ---- video frames of the same video collapse into segments ----
    frame_hits: dict[int, dict] = {}
    frame_positions = [i for i in ranked if pool[i][0] == "frame"]
    if frame_positions:
        vcfg = video_mod.config()
        hit_vids = np.array([pool[i][1][0] for i in frame_positions], dtype=np.int64)
        hit_ts = np.array([pool[i][1][1] for i in frame_positions], dtype=np.float64)
        hit_scores = np.array([fused[i][0] for i in frame_positions], dtype=np.float64)
        frame_hits = _merge_hits(hit_vids, hit_ts, hit_scores,
                                 gap=float(vcfg["merge_gap_sec"]),
                                 top_k=len(frame_positions), min_score=0.0,
                                 sharpness=video_frame_sharpness(),
                                 moments=_moment_times(),
                                 vectors=_frame_vectors(hit_vids, hit_ts),
                                 dedup_cosine=float(vcfg["hit_dedup_cosine"]))

    image_ids = [pool[i][1] for i in ranked if pool[i][0] == "image"]
    image_meta = util.hydrate_image_meta(image_ids, where="") if image_ids else {}
    video_ids = list(frame_hits)
    video_meta = util.hydrate_video_meta(video_ids, where="") if video_ids else {}

    items: list[dict] = []
    seen_videos: set[int] = set()
    for i in ranked:
        kind, ref, clip_cos = pool[i]
        score, detail = fused[i]
        explain = {"space": "by_image", "model": key,
                   "clip_cosine": round(clip_cos, 4), **detail,
                   "low_confidence": is_soft(i)}
        if i in dino_cosines:
            explain["dino_cosine"] = round(dino_cosines[i], 4)
            explain["visual_model"] = dino_key
        if kind == "image":
            m = image_meta.get(ref)
            if m is None:
                continue
            items.append(util.image_card(m, score=round(score, 4), explain=explain))
            continue
        video_id = ref[0]
        if video_id in seen_videos:        # one card per video, best segment first
            continue
        hit = frame_hits.get(video_id)
        m = video_meta.get(video_id)
        if hit is None or m is None:
            continue
        seen_videos.add(video_id)
        items.append(util.video_card(
            m, rep_ts=hit["segments"][0]["rep_ts"], segments=hit["segments"],
            score=round(score, 4), explain={**explain, "frame_ts": ref[1]}))
    items = items[:limit]

    return {
        "total": len(items), "items": items, "warnings": warnings,
        "source": {"kind": "upload", "model": key,
                   "visual_model": dino_key if dino_cosines else None,
                   "candidates": len(pool), "reranked": bool(dino_cosines)},
    }


# live 找相似時 DINO 還沒在記憶體裡:最近的抽樣幀離這麼近才拿來代替這一幀。
LIVE_DINO_NEAREST_SEC = 1.0


def _live_frame_dino_vector(video_id: int, ts: float, image, dino_key: str
                            ) -> tuple[np.ndarray | None, str | None]:
    """DINO query vector for a frame extracted on demand, plus a note when it is
    not exactly that frame's.

    Model already in memory → embed the exact frame (~20 ms GPU, 0.1–0.4 s CPU).
    Not in memory → do **not** make this click wait for a cold load (seconds on
    a slow disk, hundreds of MB on a low-RAM machine): ask the residency thread
    to load it in the background so the next click is exact, and use the
    nearest sampled frame's stored DINO vector if it is close enough, else
    nothing (CLIP only). See legacy/docs/PLAN-FRAME-SIMILAR-DINO.md §4 A.
    """
    from . import model_residency, visual_model
    if visual_model.is_loaded(dino_key):
        try:
            return np.asarray(visual_model.embed_images([image], key=dino_key)[0],
                              dtype=np.float32), None
        except Exception:
            return None, tr("DINO 視覺模型暫時無法使用；本次找相似只使用 CLIP。")
    model_residency.request_warm("dino")
    row = db.query(
        """SELECT vector, ts FROM video_frames
           WHERE video_id=? AND model=? ORDER BY ABS(ts-?) LIMIT 1""",
        (video_id, dino_key, ts))
    if row and abs(float(row[0]["ts"]) - ts) <= LIVE_DINO_NEAREST_SEC:
        return (util.from_f32_blob(row[0]["vector"]),
                tr("DINO 視覺模型載入中；這次的視覺比對先用最近的抽樣幀"
                   "({ts} 秒處)。", ts=f"{float(row[0]['ts']):.1f}"))
    return None, tr("DINO 視覺模型載入中；這次找相似只使用 CLIP，"
                    "稍後再按一次就會加上視覺比對。")


def similar_from_video_frame(video_id: int, ts: float,
                             model: str | None = None, media: str | None = None,
                             limit: int = 60, live: bool = False,
                             moments_only: bool = False) -> dict:
    """Rank photos and videos against a video frame.

    The default keeps the cheap indexed-frame behavior. ``live`` is an
    explicit opt-in for the viewer: extract the requested playback frame and
    embed it on demand in the current primary model. There is deliberately no
    background worker or new model; ``models.embed_images`` already lazy-loads
    and LRU-manages the configured model.

    Ranking is the same CLIP/DINO weighted RRF as photo similarity
    (SIMILAR_CLIP_WEIGHT / SIMILAR_DINO_WEIGHT), done separately on the photo
    side and the frame side and put back on the percentile scale. The frame's
    DINO vector is the second row of the same sampled moment in video_frames;
    without one (DINO off, not backfilled yet) this is plain CLIP, with a note.

    ``moments_only``:只在時刻收藏的那幾幀裡找(照片不看)。
    """
    from . import video as video_mod, visual_model

    key = model or models.primary_model()
    dino_key = visual_model.active_key()
    warnings: list[str] = []
    dvec = None
    source_ts = float(ts)
    if not math.isfinite(source_ts) or source_ts < 0:
        return {"total": 0, "items": [], "message": tr("影片時間位置無效。")}

    if live:
        video_rows = db.query(
            "SELECT path, duration FROM videos WHERE id=? AND missing=0", (video_id,))
        if not video_rows:
            return {"total": 0, "items": [], "message": tr("找不到這支影片。")}
        duration = video_rows[0]["duration"]
        if duration is not None:
            source_ts = min(source_ts, max(0.0, float(duration)))
        try:
            image = video_mod.extract_frame_at(
                video_rows[0]["path"], source_ts,
                int(video_mod.config()["frame_max_side"]))
            qvec = models.embed_images(key, [image])[0]
        except Exception:
            # Do not leak a local path or model-loader traceback through the API.
            return {"total": 0, "items": [],
                    "message": tr("目前畫面無法擷取或尚未完成模型載入。")}
        frame_ts = source_ts
        if dino_key:
            dvec, note = _live_frame_dino_vector(video_id, source_ts, image, dino_key)
            if note:
                warnings.append(note)
    else:
        frame = db.query(
            """SELECT vector, ts FROM video_frames
               WHERE video_id=? AND model=? ORDER BY ABS(ts-?) LIMIT 1""",
            (video_id, key, source_ts))
        if not frame:
            return {"total": 0, "items": [],
                    "message": tr("此影片在 {model} 模型下沒有可搜尋的取樣幀。",
                                  model=key)}
        qvec = util.from_f32_blob(frame[0]["vector"])
        frame_ts = frame[0]["ts"]
        if dino_key:
            dvec = _frame_overall_vector(video_id, frame_ts, dino_key)
            if dvec is None:
                warnings.append(tr("這一幀還沒有 {key} 視覺向量；本次找相似只使用 CLIP。",
                                   key=dino_key))

    media_l = (media or "all").lower()
    if media_l not in ("all", "photo", "video"):
        media_l = "all"
    include_images = media_l in ("all", "photo") and not moments_only
    include_videos = media_l in ("all", "video") and video_mod.is_enabled()

    ids, matrix = embedding_matrix(key)
    image_scores = None
    photo_info: dict = {"fusion": "clip_only", "dino_coverage": None}
    entries: list[tuple[str, int, float]] = []
    if include_images and matrix.shape[0] > 0:
        dino_sims = dino_found = None
        if dvec is not None:
            dino_sims, dino_found = _dino_sims(ids, dino_key, dvec, scope="image")
        image_scores, photo_info = _fuse_clip_dino(matrix @ qvec, dino_sims, dino_found)
        coverage = photo_info["dino_coverage"]
        if coverage is not None and coverage < 0.999:
            warnings.append(
                tr("{key} 視覺向量仍在補建；目前覆蓋 {coverage}，"
                   "融合已自動降低 DINO 權重。",
                   key=dino_key, coverage=f"{coverage:.0%}"))
        entries.extend(("image", image_id, float(image_scores[i]))
                       for i, image_id in enumerate(ids))

    video_items: dict[int, dict] = {}
    frame_info: dict = {"fusion": "clip_only", "dino_coverage": None}
    if include_videos:
        frame_scores, frame_info = _similar_frame_scores(key, qvec, dino_key, dvec)
        note = _frame_dino_warning(frame_info, dino_key) if dvec is not None else None
        if note:
            warnings.append(note)
        video_entries, video_items = _video_results(
            key, None, qvec, [], [], [], DEFAULT_THRESHOLD,
            None, None, "explore", None, similar_frame_scores=frame_scores,
            moments_only=moments_only)
        entries.extend(
            ("video", candidate_id, float(score))
            for candidate_id, _is_hard, score in video_entries
            if candidate_id != video_id)

    entries.sort(key=lambda entry: -entry[2])
    total = len(entries)
    page = entries[:limit]
    page_image_ids = [entity_id for kind, entity_id, _ in page if kind == "image"]
    meta = util.hydrate_image_meta(page_image_ids, where="") if page_image_ids else {}

    image_index = {image_id: i for i, image_id in enumerate(ids)}
    items = []
    for kind, entity_id, rank_score in page:
        if kind == "video":
            item = video_items.get(entity_id)
            if item is not None:
                item["score"] = round(rank_score, 4)
                item["explain"] = {
                    "frame_similarity": round(rank_score, 4),
                    "space": "video_frame", "model": key,
                    "fusion": frame_info["fusion"],
                    "video_id": video_id, "frame_ts": frame_ts,
                    "live": bool(live),
                }
                items.append(item)
            continue
        m = meta.get(entity_id)
        i = image_index.get(entity_id)
        if m is None or i is None or image_scores is None:
            continue
        score = round(float(image_scores[i]), 4)
        items.append(util.image_card(
            m, score=score,
            explain={"frame_similarity": score, "space": "video_frame", "model": key,
                     "fusion": photo_info["fusion"],
                     "video_id": video_id, "frame_ts": frame_ts,
                     "live": bool(live)}))

    result = {"total": total, "items": items, "warnings": warnings,
              "source": {"video_id": video_id, "ts": frame_ts, "model": key,
                         "visual_model": dino_key if dvec is not None else None,
                         "live": bool(live)}}
    if not items:
        result["message"] = (
            tr("圖庫還沒有可搜尋的照片向量。") if media_l == "photo" else
            tr("沒有其他已建立取樣幀索引的影片。") if media_l == "video" else
            tr("圖庫還沒有可搜尋的照片或影片取樣幀。"))
    return result


def duplicate_groups(model_key: str | None = None, phash_max_distance: int = 8,
                     embed_cos_threshold: float = 0.985) -> list[list[int]]:
    rows = [dict(r) for r in db.query(
        "SELECT id, content_hash, phash, width, height, size FROM images WHERE missing=0")]
    ids, matrix = embedding_matrix(model_key)
    groups = hashing.find_duplicate_groups(
        rows, phash_max_distance=phash_max_distance,
        embed_ids=ids, embed_matrix=matrix, embed_cos_threshold=embed_cos_threshold)
    # 每組把「該保留的」排到第 0 位:先挑像素多的(解析度高、細節多),再挑
    # 檔案大的(同解析度時壓縮少、通常比較清晰),最後用 id 讓完全一樣的副本
    # 順序仍然穩定。前端的「保留」預設和相簿頁的預覽縮圖都靠這個約定取 g[0]。
    meta = {r["id"]: r for r in rows}
    def _keep_first(img_id: int):
        m = meta.get(img_id) or {}
        return (-((m.get("width") or 0) * (m.get("height") or 0)),
                -(m.get("size") or 0),
                img_id)
    return [sorted(g, key=_keep_first) for g in groups]


# ---------- neighborhood persistence (trails, judgements, steps) ----------

def neighborhood_trails(limit: int = 20) -> dict:
    """Recent exploration trails, newest first, each with its steps in order."""
    limit = max(1, min(int(limit), 200))
    recent = db.query(
        "SELECT trail_id, MAX(id) last_id, MAX(created_at) last_at, COUNT(*) steps "
        "FROM neighborhood_steps GROUP BY trail_id ORDER BY last_id DESC LIMIT ?",
        (limit,))
    if not recent:
        return {"items": []}
    ids = [r["trail_id"] for r in recent]
    rows = util.query_in_chunks(
        "SELECT * FROM neighborhood_steps WHERE trail_id IN ({holes}) ORDER BY trail_id, step_index",
        ids)
    steps: dict[str, list] = {}
    for row in rows:
        if row["from_video_id"] is not None:
            from_center = {"type": "video", "video_id": row["from_video_id"],
                           "ts": row["from_ts"]}
        else:
            from_center = {"type": "image", "id": row["from_image_id"]}
        to = {"type": row["to_kind"], "id": row["to_id"]}
        if row["to_ts"] is not None:
            to["ts"] = row["to_ts"]
        steps.setdefault(row["trail_id"], []).append({
            "step": row["step_index"],
            "from": row["from_image_id"],
            "from_center": from_center,
            "to": to,
            "weights": json.loads(row["weights"] or "{}"),
            "modes": json.loads(row["modes"] or "{}"),
            "rank": row["rank"], "created_at": row["created_at"],
        })
    return {"items": [{"trail_id": r["trail_id"], "steps": steps.get(r["trail_id"], []),
                       "length": r["steps"], "last_at": r["last_at"]}
                      for r in recent]}


def record_judgement(image_id: int, results: list[dict],
                     weights: dict[str, float] | None = None) -> dict:
    """Persist relevance verdicts for one neighborhood query."""
    if not db.query("SELECT id FROM images WHERE id=?", (image_id,)):
        raise LookupError(tr("找不到這張圖片"))
    weights_json = json.dumps(weights or {}, ensure_ascii=False)
    saved = cleared = 0
    for result in results:
        rtype = result["type"]
        rid = result["id"]
        verdict = result["verdict"]
        rank = result.get("rank")
        if rtype not in ("image", "video"):
            raise ValueError(tr("result type 必須是 image 或 video"))
        if verdict == 0:
            db.execute(
                "DELETE FROM neighborhood_judgements "
                "WHERE query_image_id=? AND result_kind=? AND result_id=?",
                (image_id, rtype, rid))
            cleared += 1
            continue
        if verdict not in (1, -1):
            raise ValueError(tr("verdict 必須是 1、-1 或 0"))
        db.execute(
            """INSERT OR REPLACE INTO neighborhood_judgements
               (query_image_id, result_kind, result_id, verdict, weights, rank, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (image_id, rtype, rid, verdict, weights_json, rank, db.now()))
        saved += 1
    total = db.query(
        "SELECT COUNT(*) c FROM neighborhood_judgements WHERE query_image_id=?",
        (image_id,))[0]["c"]
    return {"ok": True, "saved": saved, "cleared": cleared, "total_for_query": total}


def neighborhood_judgements(image_id: int) -> dict:
    rows = db.query(
        "SELECT result_kind, result_id, verdict, rank, created_at "
        "FROM neighborhood_judgements WHERE query_image_id=? ORDER BY id",
        (image_id,))
    return {"query_image_id": image_id,
            "items": [{"type": r["result_kind"], "id": r["result_id"],
                       "verdict": r["verdict"], "rank": r["rank"],
                       "created_at": r["created_at"]} for r in rows]}


def record_step(trail_id: str | None, to_type: str, to_id: int,
                to_ts: float | None = None, weights: dict | None = None,
                modes: dict | None = None, rank: int | None = None, *,
                from_image_id: int | None = None, from_video_id: int | None = None,
                from_ts: float | None = None) -> dict:
    """Record one exploration step in ``neighborhood_steps``."""
    import uuid
    from . import media_views

    if from_image_id is not None:
        if not (0 < from_image_id <= media_views.MAX_SQLITE_INT
                and db.query("SELECT id FROM images WHERE id=?", (from_image_id,))):
            raise LookupError(tr("找不到這張圖片"))
    if from_video_id is not None:
        if not (0 < from_video_id <= media_views.MAX_SQLITE_INT
                and db.query("SELECT id FROM videos WHERE id=?", (from_video_id,))):
            raise LookupError(tr("找不到這支影片"))
        if from_ts is None or not (math.isfinite(from_ts) and from_ts >= 0):
            raise ValueError(tr("ts 必須是不小於 0 的秒數"))
        from_ts = float(from_ts)

    if to_type not in ("image", "video", "frame"):
        raise ValueError(tr("to_type 必須是 image、video 或 frame"))
    if not 0 < to_id <= media_views.MAX_SQLITE_INT:
        raise ValueError(tr("to_id 不是有效的 id"))
    if to_ts is not None and not (math.isfinite(to_ts) and to_ts >= 0):
        raise ValueError(tr("to_ts 必須是不小於 0 的秒數"))
    if to_type == "frame" and to_ts is None:
        raise ValueError(tr("frame 要帶 to_ts:幀的身分是影片加上那一秒"))
    if to_type == "image":
        to_ts = None
    clean_trail = (trail_id or "").strip() or uuid.uuid4().hex
    if len(clean_trail) > 64:
        raise ValueError(tr("trail_id 太長"))
    with db.transaction():
        step_index = db.query(
            "SELECT COUNT(*) c FROM neighborhood_steps WHERE trail_id=?",
            (clean_trail,))[0]["c"]
        db.execute(
            """INSERT INTO neighborhood_steps
               (trail_id, step_index, from_image_id, from_video_id, from_ts,
                to_kind, to_id, to_ts, weights, modes, rank, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (clean_trail, step_index, from_image_id, from_video_id, from_ts,
             to_type, to_id, to_ts,
             json.dumps(weights or {}, ensure_ascii=False),
             json.dumps(modes or {}, ensure_ascii=False),
             rank, db.now()))
    return {"ok": True, "trail_id": clean_trail, "step_index": step_index}
