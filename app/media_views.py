"""觀看事件:使用者點開了哪些媒體、看了多久。

「點開來看」是最誠實也最便宜的興趣訊號——使用者不必按任何按鈕,行為本身
就說明了什麼東西留得住他。相簿/標記/評分都要動手,量少;觀看紀錄量大,
但單筆很弱(滑過去也算開過),所以這裡只負責忠實記錄,強弱交給讀取端
(app/lucky.py 的興趣輪廓)去權衡。

每次開啟寫一列,不做 UPSERT 合併:同一張圖被開過五次和被開過一次,是完全
不同的訊號,合併掉就再也分不出來。

刻意不與 ``feedback_events`` 共用:那張表只認 image_id、只記一個時間點,
既放不下影片,也留不住停留時間。這裡改記 (media, media_id) 一對,影片和
圖片走同一條路。
"""
from __future__ import annotations

from . import db, i18n, util

MEDIA_KINDS = ("image", "video")
RECENT_LIMIT = 200          # 聚合時最多回溯這幾個不同的媒體
# 找「最近開過哪些媒體」時,沿 created_at 索引由新到舊掃這麼多列(每個媒體
# 分到的列數)。這是這張表唯一與總列數無關的入口:媒體庫用久了,media_views
# 會累積到數十萬、上百萬列,而好手氣每抽一頁都會呼叫 recent_engagement()。
RECENT_SCAN_PER_MEDIA = 40
# SQLite 的 INTEGER 是 64 位元有號數;超過就在綁參數時丟 OverflowError,而不是
# 好好地變成一個「查不到」的 id。先在這裡擋下來,呼叫端才能一律當成無效請求。
MAX_SQLITE_INT = 2 ** 63 - 1
MAX_DWELL_MS = 24 * 60 * 60 * 1000     # 一次開啟停留超過一天,只可能是壞資料
MAX_SOURCE_LEN = 64                    # 來源是固定幾個短字串,不留無上限的空間


def record(media: str, media_id: int, ts: float | None = None,
           dwell_ms: int | None = None, source: str | None = None) -> None:
    """記下一次開啟。媒體不存在、已遺失或參數超出範圍都當成無效請求。"""
    if media not in MEDIA_KINDS:
        raise ValueError(f"unknown media kind {media}")
    media_id = int(media_id)
    if not 0 < media_id <= MAX_SQLITE_INT:
        raise ValueError(f"{media} {media_id} not found")
    table = "images" if media == "image" else "videos"
    exists = db.query(f"SELECT 1 FROM {table} WHERE id=? AND missing=0", (media_id,))
    if not exists:
        raise ValueError(f"{media} {media_id} not found")

    # max() 先擋下負數與 NaN(NaN 的比較全為 False,會留下 0.0),min() 再擋上界。
    ts = None if ts is None else min(float(MAX_SQLITE_INT), max(0.0, float(ts)))
    dwell_ms = None if dwell_ms is None else min(MAX_DWELL_MS, max(0, int(dwell_ms)))
    source = str(source)[:MAX_SOURCE_LEN] if source else None

    now = db.now()
    # 兩筆寫入描述的是同一件事,分開送會讓首頁的「最近瀏覽」與好手氣的訊號
    # 在中途失敗時各說各話;全庫的多表寫入都走這個交易,這裡沒有例外的理由。
    with db.transaction():
        db.execute(
            "INSERT INTO media_views(media, media_id, ts, dwell_ms, source, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (media, media_id, ts, dwell_ms, source, now))
        if media == "image":
            # 首頁的「最近瀏覽」那一排仍讀這個欄位,保持它是最新的。
            db.execute("UPDATE images SET last_viewed_at=? WHERE id=?", (now, media_id))


def _recent_keys(limit: int) -> list[dict]:
    """最近開過的媒體(新到舊),只回 media / media_id / last_at。

    先用 ``ORDER BY created_at DESC LIMIT`` 沿 idx_media_views_created 由新到舊
    掃固定一段,再在那一段裡分組。成本因此固定,與整張表多大無關——這正是這裡
    不直接對整表 GROUP BY 的原因。

    代價是:若使用者反覆開的就是那幾個媒體,掃描窗內的相異媒體可能少於 limit。
    這對「最近開過什麼」而言反而是誠實的答案,而且窗口有 limit 的 40 倍寬。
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
    """這些媒體裡還沒遺失的那些。media_id 跨兩張表,所以分開問。"""
    alive: set[tuple[str, int]] = set()
    for kind, ids in by_kind.items():
        table = "images" if kind == "image" else "videos"
        holes = ",".join("?" * len(ids))
        for row in db.query(
                f"SELECT id FROM {table} WHERE missing=0 AND id IN ({holes})", tuple(ids)):
            alive.add((kind, int(row["id"])))
    return alive


def recent_engagement(limit: int = RECENT_LIMIT) -> list[dict]:
    """最近開過的媒體,新到舊,每個媒體聚合成一列。

    回傳欄位:media / media_id / opens(開過幾次)/ dwell_ms(累計停留)/
    rep_ts(影片代表位置)/ last_at。

    ``rep_ts`` 取「停留最久的那一次」的播放位置,而不是最後一次:使用者在
    某一段停最久,那一段才代表他在看什麼;最後一次可能只是關掉前隨手拖動。

    先選出「是哪些媒體」(``_recent_keys``,成本固定),再只對那幾個媒體做完整
    的次數/停留聚合——這一步走 idx_media_views_media,是幾百次索引查找,而不是
    整表掃描。次數與停留仍然涵蓋全部歷史,沒有被掃描窗切掉。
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
        # 代表位置一次撈完再挑,不對每個媒體各發一次相關子查詢。由小到大排,
        # 最後寫進去的就是停留最久(同長度取最新)的那一次。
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
    """image_id -> 過門檻的人數,只列有人的。"""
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
    """這支影片裡離 near_ts 最近、有人的抽樣幀:(ts, 人數)。沒有就 None。"""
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
    """探索頁地圖的起點:最近看過、而且有人物的那張。

    回 {center, source, persons, viewed_at?, message?}。
    source: ``viewed`` / ``added`` / ``None``。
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
