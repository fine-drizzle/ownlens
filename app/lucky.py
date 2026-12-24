"""好手氣:抽一頁混合推薦。

推薦來源刻意不只一種。使用者的興趣在資料裡分散成四種可選訊號——相簿成員、
正向標記(含幀標記)、評分、觀看紀錄——把它們的 CLIP 向量做加權分群,
得到數個「興趣叢集」,合起來就是興趣輪廓。

相簿和標籤也可能只用於歸檔,由 taste_sources 的明確選擇決定是否採用。
前三種都要使用者動手;觀看紀錄(app/media_views.py)不必動手,
量大而雜,是唯一能間接看出偏好的訊號,所以它的權重不是固定值,而是隨
「開過幾次、停了多久」在 VIEW_MIN_WEIGHT 與 VIEW_MAX_WEIGHT 之間滑動。

一頁由三個桶子組成:

  core    貼近某個叢集的高分區,是「你大概會喜歡」
  expand  同一個叢集的名次邊緣帶,相關但不重複,用來把輪廓往外推
  random  全庫均勻抽,與輪廓無關,保留意外性

用名次帶(百分位)而不是絕對餘弦門檻,是因為門檻值會隨模型與圖庫大小飄移;
名次帶在任何規模下都能取到「像」與「有點像」兩個層次。

此模組只讀資料,不寫任何表:好手氣是即時抽樣,不是需要訓練的推薦模型
(相簿推薦才是,見 collection_recommender.py)。
"""
from __future__ import annotations

import threading

import numpy as np

from . import db, media_views, models, search, taste_sources, util, video_bookmarks
from .i18n import current_lang, tr

# 訊號權重。被選為喜好來源的相簿權重最高;觀看只是「點開過」,
# 可能只是滑過去,權重最低。
SOURCE_WEIGHTS = {
    "collection": 1.0,
    "moment": 1.0,     # 時刻收藏:動手留下的那一刻,和放進相簿同級,而且帶著精確的代表時間
    "label": 0.85,
    "rating": 0.8,
}
SUPER_RATING_WEIGHT = 1.0        # rating=2(super)拉回與相簿同級
RECENT_VIEW_LIMIT = 200          # 只看最近開過的這幾個媒體

# 觀看是唯一不用動手的訊號,單筆很弱,但「反覆開」和「停很久」是使用者沒
# 說出口的偏好,所以權重不是固定值,而是隨投入程度在這兩端之間滑動:
# 看一眼只比隨機好一點,反覆看又看得久則接近評分的份量——但永遠不超過
# 使用者親手整理進相簿的東西。
VIEW_MIN_WEIGHT = 0.3
VIEW_MAX_WEIGHT = 0.75
VIEW_FULL_OPENS = 3              # 開到這麼多次就算「反覆看」,再多不加分
VIEW_FULL_DWELL_S = 20.0         # 累計停留到這麼久就算「看進去了」
REPEAT_VIEW_OPENS = 3            # 摘要改口稱「反覆看過」的門檻
MAX_PROFILE_ITEMS = 600          # 分群輸入上限,超過取權重最高的
MAX_CLUSTERS = 6
MIN_PROFILE_ITEMS = 3            # 低於此視為冷啟動,整頁隨機
DEFAULT_LIMIT = 24
MAX_LIMIT = 60
CORE_SHARE = 0.5
EXPAND_SHARE = 0.3               # 其餘給 random
CORE_POOL_MIN = 8                # 每叢集候選池下限,避免小圖庫抽不到東西
CORE_POOL_RATIO = 0.03           # 名次前 3% 視為核心
EXPAND_POOL_RATIO = 0.20         # 3%~20% 視為輪廓邊緣
NEAR_DUP_COS = 0.95              # 同一頁裡不放幾乎一樣的兩張
MAX_PER_CLUSTER_SHARE = 0.6      # 單一叢集最多佔核心桶的比例

_profile_lock = threading.Lock()
_profile_cache: dict[tuple, dict] = {}
_PROFILE_CACHE_MAX = 4


def _unit(vector: np.ndarray) -> np.ndarray:
    return util.l2_normalize(np.asarray(vector, dtype=np.float32).reshape(-1))


def _video_slices(vids: np.ndarray) -> dict[int, tuple[int, int]]:
    """video_frame_matrix 依 (video_id, ts) 排序,所以每支影片是一段連續列。"""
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
    """取一支影片裡最接近 ts 的取樣幀列號;沒給 ts 就用中間那幀。"""
    span = slices.get(int(video_id))
    if span is None:
        return None
    start, stop = span
    if ts is None:
        return start + (stop - start) // 2
    return start + int(np.argmin(np.abs(ts_all[start:stop] - float(ts))))


def _view_weight(entry: dict) -> float:
    """把一筆觀看聚合換成權重:開得越多次、停得越久,越接近上限。

    次數與時間各佔一半——只看次數會高估「連點好幾次又馬上關掉」,只看時間
    會漏掉「一再回頭看同一張」。兩者都各自封頂,免得一支被放著沒關的長片
    把整個興趣輪廓吃掉。
    """
    opens = min(1.0, int(entry.get("opens") or 1) / VIEW_FULL_OPENS)
    dwell = min(1.0, (int(entry.get("dwell_ms") or 0) / 1000.0) / VIEW_FULL_DWELL_S)
    engagement = 0.5 * opens + 0.5 * dwell
    return VIEW_MIN_WEIGHT + (VIEW_MAX_WEIGHT - VIEW_MIN_WEIGHT) * engagement


def _collect_signals(selection: dict | None = None) -> tuple[list[dict], list[dict]]:
    """四種訊號合成一份 (媒體, 權重, 來源標籤) 清單,同一筆取最高權重。

    另外回傳觀看聚合本身:最近開過的東西即使沒擠進訊號上限,也不該再被推
    薦一次,排除清單需要完整的那份。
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

    # 觀看:圖片與影片同一條路,影片還帶著停留最久的那個播放位置當代表幀。
    views = media_views.recent_engagement(RECENT_VIEW_LIMIT)
    for rank, entry in enumerate(views):
        if not selection["views_enabled"]:
            continue
        # 越舊的觀看越不代表現在的興趣,線性衰減到四成。
        decay = 1.0 - 0.6 * (rank / (len(views) - 1)) if len(views) > 1 else 1.0
        put(entry["media"], entry["media_id"], _view_weight(entry) * decay, "view",
            ts=entry.get("rep_ts"),
            repeat=int(entry.get("opens") or 1) >= REPEAT_VIEW_OPENS)

    ordered = sorted([*signals.values(), *moment_signals], key=lambda s: (-s["weight"], s["media"], s["id"]))
    return ordered[:MAX_PROFILE_ITEMS], views


def _describe(signal: dict) -> tuple[str, str]:
    """(輪廓摘要用的完整名稱, 卡片理由用的短名稱)。

    卡片空間很窄,理由必須短;輪廓摘要那一列則要說清楚訊號是哪來的。
    """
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
        # 反覆開同一個東西,和只是點開看過一次,是兩種不同強度的興趣,
        # 摘要上要讓使用者看得出輪廓是被哪一種行為撐起來的。
        return tr("你反覆看過的內容"), tr("你反覆看的")
    return tr("你最近看過的內容"), tr("你最近看的")


def _signal_vectors(signals: list[dict], model_key: str):
    """把訊號換成向量。取不到向量(尚未索引)的直接略過。"""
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
    """加權球面 k-means。回傳 (單位化質心矩陣, 每群的說明)。"""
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
        # 群名取群內權重最高的來源標籤:那筆最能代表這個興趣面向。
        best = int(members[int(np.argmax(member_weights))])
        centroids.append(centroid)
        meta.append({"label": descriptors[best][0], "short": descriptors[best][1],
                     "size": int(len(members)), "weight": float(member_weights.sum())})
    # 同一個相簿/標籤常會分出好幾群(同一主題的不同風格)。名字一樣的群在
    # 「興趣輪廓」上會看起來像壞掉,補上面向編號才看得出是不同面向。編號只
    # 加在摘要用的 label:卡片上的理由要短,多一截編號只會被截斷。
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
    """已知內容不再推薦,與是否採用它們建立喜好無關。

    觀看清單完整帶進來,不只取有進輪廓的那些:好手氣是「給你還沒看過的」,
    剛點開過的東西即使太弱、排不進訊號上限,也不該馬上再出現一次。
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
    """組出興趣輪廓。訊號沒變就直接命中快取,不重算分群。

    簽名含 ``search.cache_generation()``:質心是用當下的 embedding 矩陣算出來
    的,重新索引或清除 embeddings 之後那份質心就過期了,而訊號本身(相簿成員、
    標記、評分、觀看)可能一個字都沒變——只看訊號的話會拿到過期的輪廓。

    連按「再抽一次」之間沒有任何新動作時會命中;但中途點開了什麼就會落空,
    因為那確實多了一筆觀看訊號、輪廓也真的變了,重算才是對的。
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
        # 逐筆汰換最舊的(dict 保有插入順序),不整包清空:同時開著幾個分頁時,
        # 整包清空會讓其他分頁的輪廓一起陪葬,下一次請求全部要重算。
        while len(_profile_cache) >= _PROFILE_CACHE_MAX:
            _profile_cache.pop(next(iter(_profile_cache)))
        _profile_cache[signature] = profile
    return profile


def invalidate_profile_cache() -> None:
    with _profile_lock:
        _profile_cache.clear()


def _candidate_scores(centroids: np.ndarray, model_key: str, media: str):
    """對每個叢集算出每個候選媒體的分數。

    回傳 (keys, rep_ts, vectors, scores)。影片以「對該叢集最像的一幀」代表,
    跟相簿推薦的作法一致——一支長影片不會因為幀多就佔便宜。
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
            frame_scores = frame_matrix @ centroids.T                  # (幀數, 叢集數)
            best = np.full((len(unique), centroids.shape[0]), -np.inf)
            np.maximum.at(best, inverse, frame_scores)
            # 每支影片、每個叢集的代表幀:分數等於該組最大值的那一列。
            rows, cols = np.nonzero(frame_scores >= best[inverse] - 1e-9)
            best_row = np.zeros_like(best, dtype=np.int64)
            best_row[inverse[rows], cols] = rows
            # 一支影片在頁面上只有一張縮圖,用它最強的那個叢集當代表幀。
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
    """冷啟動用的候選集:沒有質心,分數全部為零。

    圖片與影片幀理論上同一個向量空間(同一個 model_key),但資料真的不一致時
    (半途換過模型、寫壞的向量)兩塊的維度會對不起來。``_candidate_scores`` 有
    擋這件事,這裡也要擋——不然冷啟動會直接在 vstack 炸掉整頁,而冷啟動正是
    新使用者第一次打開好手氣看到的畫面。取先出現的那塊的維度為準。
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
    """依權重配額,用最大餘數法;名額夠時保證每群至少一個。"""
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
    """同 ``_allocate``,但單一叢集不得超過 ``cap``,被截掉的名額還給還有空間的。

    直接 ``min(cap, ...)`` 會讓多出來的名額掉出核心桶、漏進隨機桶,輪廓越集中
    漏得越多——但上限的用意是把核心桶「分散到不同叢集」,不是把核心桶變小。
    所以這裡改成反覆重分配:截掉的份額按權重再發給未達上限的叢集,直到沒得發
    或全部滿額(total 超過 cap*叢集數 時才會真的發不完)。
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
    """負責「不重複、不太像」的挑選:同一頁不放近乎相同的兩張。"""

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
            self.rejected.add(index)   # 記下來,免得後面又抽到同一張再算一次
            return False
        self.taken.add(index)
        self.chosen.append(vector)
        return True

    def take_relaxed(self, index: int) -> bool:
        """補位用:圖庫很小或內容高度相似時,寧可放近似的也不要交出半頁。"""
        if index in self.taken:
            return False
        self.taken.add(index)
        self.chosen.append(self.vectors[index])
        return True


def _sample_pool(rng, picker: _Picker, pool: np.ndarray, wanted: int,
                 favor_top: bool) -> list[int]:
    """在候選池裡抽樣。核心桶偏好名次前段,拓展桶則接近均勻。"""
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
    """抽一頁好手氣。同樣的 seed + 同樣的資料會抽到同一頁。"""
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
        # 冷啟動:還沒有足夠訊號,整頁隨機,但仍然是一頁能用的推薦。
        keys, rep_ts, vectors, scores = _random_only_candidates(model_key, media)
    else:
        keys, rep_ts, vectors, scores = _candidate_scores(profile["centroids"], model_key, media)

    available = np.array([index for index, key in enumerate(keys) if key not in blocked],
                         dtype=np.int64)
    if len(available) == 0:
        return {"seed": used_seed, "items": [], "mix": {"core": 0, "expand": 0, "random": 0},
                "profile": _profile_payload(profile), "media": media}

    picker = _Picker(vectors)
    chosen: list[tuple[int, str, str]] = []      # (候選列號, 桶子, 理由)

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

    # 剩下的名額全給隨機桶——輪廓不足時它自然會補滿整頁。
    remaining = limit - len(chosen)
    if remaining > 0:
        for index in _sample_pool(rng, picker, rng.permutation(available),
                                  remaining, favor_top=False):
            chosen.append((index, "random", tr("隨機探索")))

    # 小圖庫或內容高度相似時,去重會把頁面卡在半滿。與其少給,不如放寬去重補滿。
    if len(chosen) < limit:
        for index in rng.permutation(available):
            if len(chosen) >= limit:
                break
            if picker.take_relaxed(int(index)):
                chosen.append((int(index), "random", tr("隨機探索")))

    rng.shuffle(chosen)                 # 三個桶子在頁面上交錯,不要分區塊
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
    """把選中的列號換成前端要的媒體資料列。"""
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
