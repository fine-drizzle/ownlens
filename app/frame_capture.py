"""任意幀當參考:把使用者停下來的那一瞬間當場分析,只當這一次的參考用。

組合搜尋只讀既有索引(composition.py 開頭那段),而影片的抽樣間隔在長片可以到
數十秒一幀 —— 「對齊最近的抽樣幀」會把使用者放到幾十秒外的另一個畫面,和
`search._frame_exists` 拒絕吸附是同一個理由。所以這裡反過來:使用者指定的那一秒
沒有抽樣幀,就當場補一張,走的是和抽樣器**同一組**函式(CLIP 向量列、姿態、
`regions.index_video_frame_axes` 的場景/穿著程度/衣著與整體軸的 DINO 列、人臉),
所以它當查詢時和抽樣器產生的幀無從分辨。

但它**只當參考**(使用者 2026-09-28:只有當下使用,之後不要被搜尋到):寫進
`reference_frames`,所有候選矩陣都用 `db.not_reference_frame` 把它排除。槽不再用它時
前端呼叫 release();沒被釋放的(關掉分頁、清掉瀏覽器資料)放滿 STALE_DAYS 天由
sweep() 收掉 —— 草稿還指著它的話,那一槽會顯示「參考已失效」要求重選。

使用者 2026-09-28 選的是「當場分析」而不是「對齊最近的抽樣幀」。

兩個前提:
  * 影片要先建完索引(videos.indexed_at 有值)。抽樣器續跑是看 MAX(ts) 的,
    在還沒跑完的影片後段插一張幀會讓續跑跳過中間那一大段。
  * 取得這支影片的寫入 lease;背景工作正在寫它時等一下,等太久就回 video_busy,
    不在 HTTP 請求裡無限期卡住。

時刻收藏(app/moment_sync.py)也走這裡,但 reference=False:那一幀是**要**被搜到的
(使用者 2026-10-05),記在 `moment_frames`。收藏移走或刪掉時 demote() 把它降回參考幀,
而不是直接刪 —— 槽裡可能正放著它(「以這一刻找相似」就是從收藏那一列放進去的)。

NudeNet 不在這裡跑:新幀留在 pending,下次 NudeNet 索引會接上。影片的裸露三態是
「整支最露的那一幀」,在那之前這一幀不影響判定。
"""
import json
import math

import numpy as np

from . import db, models
from .i18n import tr

# 和既有抽樣幀相差不到這麼多就直接用那一幀 —— 大約兩三個畫格,肉眼分不出來,
# 沒有理由為它多跑一輪所有模型。
SNAP_SEC = 0.1
LEASE_TIMEOUT_SEC = 20.0
STALE_DAYS = 7


class FrameCaptureError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _nearest(video_id: int, ts: float, model: str, *, exact: bool = False) -> float | None:
    rows = db.query(
        "SELECT ts FROM video_frames WHERE video_id=? AND model=? "
        "ORDER BY ABS(ts-?) LIMIT 1", (video_id, model, ts))
    if rows and (float(rows[0]["ts"]) == ts if exact else abs(float(rows[0]["ts"]) - ts) <= SNAP_SEC):
        return float(rows[0]["ts"])
    return None


def _frame_axes() -> tuple[str, ...]:
    """抽樣器會算的那幾根軸,加上使用者已經切到 SAM2 版的軸的輪廓版 ——
    查詢讀的是哪一版,這一幀就要有哪一版。"""
    from . import regions
    axes = list(regions.VIDEO_FRAME_AXES)
    for axis, sam2 in ((regions.AXIS_SCENE, regions.AXIS_SCENE_SAM2),
                       (regions.AXIS_CLOTHING, regions.AXIS_CLOTHING_SAM2),
                       (regions.AXIS_EXPOSURE, regions.AXIS_EXPOSURE_SAM2)):
        if regions.selected_recipe(axis) == regions.RECIPE_SAM2:
            axes.append(sam2)
    return tuple(axes)


def is_reference(video_id: int, ts: float) -> bool:
    return bool(db.query("SELECT 1 FROM reference_frames WHERE video_id=? AND ts=?",
                         (int(video_id), float(ts))))


def _promote(video_id: int, ts: float) -> None:
    """參考幀轉正成時刻收藏的幀:之後搜得到,槽放掉它時 release() 也不會再刪。"""
    with db.transaction():
        db.execute("DELETE FROM reference_frames WHERE video_id=? AND ts=?", (video_id, ts))
        db.execute("INSERT OR IGNORE INTO moment_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video_id, ts, db.now()))
    _invalidate()


def _snapped(video_id: int, near: float, reference: bool) -> dict:
    if not reference and is_reference(video_id, near):
        _promote(video_id, near)
    return {"ts": near, "created": False, "reference": is_reference(video_id, near),
            "errors": []}


def capture(video_id: int, ts: float, *, reference: bool = True, exact: bool = False) -> dict:
    """確保 (video_id, ts) 有一張可以當參考的幀。回傳 {ts, created, reference, errors}:
    ts 是實際的幀時間(毫秒精度,或吸附到的既有幀),created 表示這次是否新建,
    reference 表示它是只當參考用的幀(用完要 release),不是抽樣器的幀。

    reference=False 是時刻收藏用的:新建的幀記進 moment_frames、可被搜尋;吸附到的
    既有參考幀順便轉正。"""
    from . import video as video_mod
    video_id = int(video_id)
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        raise FrameCaptureError("reference_invalid", tr("影片時間位置無效。"))
    if not math.isfinite(ts) or ts < 0:
        raise FrameCaptureError("reference_invalid", tr("影片時間位置無效。"))
    if not video_mod.is_enabled():
        raise FrameCaptureError("video_disabled", tr("影片索引未啟用。"))
    rows = db.query("SELECT path, duration, indexed_at FROM videos WHERE id=? AND missing=0",
                    (video_id,))
    if not rows:
        raise FrameCaptureError("reference_missing", tr("找不到這支影片。"))
    video = rows[0]
    if not video["indexed_at"]:
        raise FrameCaptureError("video_unindexed",
                                tr("這支影片還沒建完索引;完成之後才能用任意一幀當參考。"))
    if video["duration"]:
        # 最後一個畫格在 duration 之前一點點;剛好停在片尾時往回退一格的量。
        ts = min(ts, max(0.0, float(video["duration"]) - 0.05))
    ts = round(ts, 3)
    sweep()
    primary = models.primary_model()
    near = _nearest(video_id, ts, primary, exact=exact)
    if near is not None:
        return _snapped(video_id, near, reference)

    from .infrastructure.resources import artifact_leases
    from .infrastructure.resources.artifact_leases import ArtifactLeaseTimeout
    try:
        lease = artifact_leases.manager.acquire_video_write(video_id,
                                                            timeout=LEASE_TIMEOUT_SEC)
    except ArtifactLeaseTimeout:
        raise FrameCaptureError("video_busy", tr("這支影片正在背景處理中,稍後再試一次。"))
    with lease:
        # 等 lease 的時候,另一個請求可能已經補好同一幀,或影片被重新索引。
        near = _nearest(video_id, ts, primary, exact=exact)
        if near is not None:
            return _snapped(video_id, near, reference)
        return _index_one(video_id, ts, video["path"], primary, reference=reference)


def _index_one(video_id: int, ts: float, path: str, primary: str, *,
               reference: bool = True) -> dict:
    from . import face, pose, regions, search, video as video_mod, visual_model
    cfg = video_mod.config()
    try:
        img = video_mod.extract_frame_at(path, ts, int(cfg["frame_max_side"]))
        vec = models.embed_images(primary, [img])[0].astype(np.float32)
    except Exception:
        # 不把本機路徑或模型載入的 traceback 丟到畫面上。
        raise FrameCaptureError("frame_unreadable", tr("這一幀無法擷取,或模型還沒載入完成。"))
    errors: list[str] = []
    thumb = img.copy()
    side = int(cfg["thumb_max_side"])
    thumb.thumbnail((side, side))
    db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    thumb.save(db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg", "JPEG", quality=85)
    # 標記先寫、向量後寫:中間任何時刻重建的候選矩陣都已經看得到「這是參考幀」。
    with db.transaction():
        db.execute(f"INSERT OR REPLACE INTO {'reference_frames' if reference else 'moment_frames'}"
                   "(video_id, ts, created_at) VALUES (?,?,?)", (video_id, ts, db.now()))
        db.execute(
            "INSERT OR REPLACE INTO video_frames(video_id, ts, model, vector, thumb, sharpness) "
            "VALUES (?,?,?,?,1,?)",
            (video_id, ts, primary, vec.tobytes(), video_mod.frame_sharpness(img)))
    # 順序和抽樣器一樣:姿態先,場景要遮人、衣著與穿著程度要有實例。
    try:
        pose.index_video_frame(video_id, ts, img)
    except Exception as exc:
        errors.append(tr("姿態:{err}", err=exc))
    try:
        regions.index_video_frame_axes(video_id, ts, img, visual_model.active_key(),
                                       axes=_frame_axes())
    except Exception as exc:
        errors.append(tr("場景/衣著:{err}", err=exc))
    if face.is_enabled():
        try:
            # 人臉的補跑讀的是縮圖(face.run_index_job),這裡照做,兩條路才對得上。
            found = face.detect_and_embed(thumb)
            with db.transaction():
                db.execute("DELETE FROM video_faces WHERE video_id=? AND ts=?", (video_id, ts))
                db.executemany(
                    "INSERT INTO video_faces (video_id, ts, face_idx, bbox, landmarks, "
                    "embedding, det_score) VALUES (?,?,?,?,?,?,?)",
                    [(video_id, ts, idx, json.dumps(item["bbox"]), json.dumps(item["landmarks"]),
                      np.asarray(item["embedding"], dtype=np.float32).tobytes(),
                      item["det_score"]) for idx, item in enumerate(found)])
                db.execute("INSERT OR REPLACE INTO video_face_scans(video_id, ts, scanned_at) "
                           "VALUES (?,?,?)", (video_id, ts, db.now()))
        except Exception as exc:
            errors.append(tr("人臉:{err}", err=exc))
        face.invalidate_similarity_cache()
    search.invalidate_video_cache()
    pose.invalidate_cache()
    return {"ts": ts, "created": True, "reference": reference, "errors": errors}


def _forget(video_id: int, ts: float) -> None:
    """一張參考幀和它衍生的每一列。呼叫端持有這支影片的寫入 lease。"""
    from . import nudenet_index, regions
    with db.transaction():
        # 人物層向量掛在 video_pose_instances.id 上、不會 cascade,要先忘掉。
        regions.forget_video_frame_instances(video_id, ts)
        db.execute("DELETE FROM nudenet_persons WHERE scope=? AND media_id=? AND ts=?",
                   (nudenet_index.SCOPE_FRAME, video_id, ts))
        db.execute("DELETE FROM nudenet_scenes WHERE scope=? AND media_id=? AND ts=?",
                   (nudenet_index.SCENE_FRAME, video_id, ts))
        for table in ("video_pose_instances", "video_pose_scans", "video_frame_regions",
                      "video_axis_scans", "video_faces", "video_face_scans",
                      "video_frames", "reference_frames", "moment_frames"):
            db.execute(f"DELETE FROM {table} WHERE video_id=? AND ts=?", (video_id, ts))
    try:
        (db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg").unlink(missing_ok=True)
    except OSError:
        pass


def _invalidate() -> None:
    from . import face, pose, search
    search.invalidate_video_cache()
    pose.invalidate_cache()
    face.invalidate_similarity_cache()


def release(video_id: int, ts: float) -> bool:
    """槽不再用這張參考幀了:刪掉它。不是參考幀(抽樣器的幀)就什麼都不做 ——
    前端不必知道兩者的差別,放心呼叫。回傳是否真的刪了。影片正在被背景工作寫時
    不等,留給 sweep()。"""
    from .infrastructure.resources import artifact_leases
    from .infrastructure.resources.artifact_leases import ArtifactLeaseTimeout
    video_id, ts = int(video_id), float(ts)
    if not is_reference(video_id, ts):
        return False
    try:
        lease = artifact_leases.manager.acquire_video_write(video_id, timeout=2.0)
    except ArtifactLeaseTimeout:
        return False
    with lease:
        if not is_reference(video_id, ts):
            return False
        _forget(video_id, ts)
    _invalidate()
    return True


def demote(video_id: int, ts: float) -> bool:
    """時刻收藏補的幀不再對應任何收藏:降回參考幀。搜尋立刻看不到它;槽若還放著它照樣能用,
    沒人用就由 release()/sweep() 收掉。拿不到 lease 回 False,留給下一輪。"""
    from .infrastructure.resources import artifact_leases
    from .infrastructure.resources.artifact_leases import ArtifactLeaseTimeout
    video_id, ts = int(video_id), float(ts)
    try:
        lease = artifact_leases.manager.acquire_video_write(video_id, timeout=2.0)
    except ArtifactLeaseTimeout:
        return False
    with lease:
        with db.transaction():
            if not db.query("SELECT 1 FROM moment_frames WHERE video_id=? AND ts=?", (video_id, ts)):
                return False
            db.execute("DELETE FROM moment_frames WHERE video_id=? AND ts=?", (video_id, ts))
            if db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=?", (video_id, ts)):
                db.execute("INSERT OR REPLACE INTO reference_frames(video_id, ts, created_at) "
                           "VALUES (?,?,?)", (video_id, ts, db.now()))
    _invalidate()
    return True


def sweep(days: float = STALE_DAYS) -> int:
    """收掉放了超過 `days` 天、沒被釋放的參考幀。在每次 capture 時順手跑(便宜:
    只查一張小表)。拿不到 lease 的那幾張下次再收。"""
    from datetime import datetime, timedelta, timezone
    # 和 db.now() 同一種格式(UTC ISO),字串比較才等於時間比較。
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    rows = db.query("SELECT video_id, ts, created_at FROM reference_frames")
    removed = 0
    for r in rows:
        if str(r["created_at"]) < cutoff and release(r["video_id"], r["ts"]):
            removed += 1
    return removed
