"""時刻收藏的背景整理:原尺寸副本 + 可被搜尋的幀。

使用者 2026-10-05 決定:
  * 收藏的那一刻要搜得到 —— 等於在使用者挑的地方多抽一幀。走 frame_capture 那組
    和抽樣器相同的函式(reference=False),所以它和抽樣幀無從分辨;離既有幀不到
    SNAP_SEC 就沿用那一幀,不重複補。搜尋本來就是一支影片一張卡(search._merge_hits),
    多幾幀只會讓那支影片的片段更準,不會多佔結果。
  * 收藏時不下載,在 app 的資料夾(db.MOMENT_DIR)存一份原尺寸副本;原影片改掉或刪掉,
    那一刻還在,要匯出時從這裡拿。

這裡是一個**對帳**:不記「上次做到哪」,每次都從資料庫現況算出該補什麼、該收什麼。
所以收藏的增刪改、影片重新索引(幀被清掉)、程式中途被關掉,都只要再跑一次就對齊。

觸發:收藏存/移/刪之後(video_bookmarks._changed)、影片索引完成之後、啟動時有事要做。
排在「影片」那條工作線:和影片索引互不搶 lease,暫停影片工作時它也跟著停。
"""
from __future__ import annotations

import logging

from . import db, jobs, video_bookmarks

KIND = "moment_sync"
_log = logging.getLogger(__name__)


def plan() -> dict:
    """What is out of line right now. Cheap: one stat per bookmarked video, a few small queries."""
    from . import frame_capture, models
    live = video_bookmarks.live_moments()
    keeps = [m for m in live
             if not video_bookmarks.keep_path(m["video_id"], m["ts_ms"], m["source_signature"]).is_file()]

    indexed = {r["id"] for r in db.query("SELECT id FROM videos WHERE indexed_at IS NOT NULL AND missing=0")}
    primary = models.primary_model()
    by_video: dict[int, list[float]] = {}
    for m in live:
        by_video.setdefault(m["video_id"], []).append(m["ts"])
    frames_needed: list[tuple[int, float]] = []
    for vid, times in by_video.items():
        if vid not in indexed:
            continue        # 還沒建完索引:抽樣器續跑看的是 MAX(ts),不能先插幀
        rows = db.query(f"SELECT f.ts, {db.not_reference_frame('f')} AS searchable FROM video_frames f "
                        "WHERE f.video_id=? AND f.model=?", (vid, primary))
        searchable = [float(r["ts"]) for r in rows if r["searchable"]]
        for ts in sorted(set(times)):
            if not any(abs(f - ts) <= frame_capture.SNAP_SEC for f in searchable):
                frames_needed.append((vid, ts))

    demote: list[tuple[int, float]] = []
    gone: list[tuple[int, float]] = []
    for r in db.query("SELECT m.video_id, m.ts, EXISTS(SELECT 1 FROM video_frames f WHERE "
                      "f.video_id=m.video_id AND f.ts=m.ts) AS present FROM moment_frames m"):
        vid, ts = int(r["video_id"]), float(r["ts"])
        if not r["present"]:
            gone.append((vid, ts))      # 影片重新索引或原檔換了,幀已經被清掉
        elif not any(abs(t - ts) <= frame_capture.SNAP_SEC for t in by_video.get(vid, ())):
            demote.append((vid, ts))
    return {"keeps": keeps, "frames": frames_needed, "demote": demote, "gone": gone}


def _pending(p: dict) -> bool:
    return any(p[k] for k in ("keeps", "frames", "demote", "gone"))


def schedule() -> int | None:
    """Queue one pass unless one is already waiting (a running pass may have read the
    state before this change, so only a *queued* one makes another unnecessary)."""
    if db.query("SELECT 1 FROM jobs WHERE kind=? AND state='queued' LIMIT 1", (KIND,)):
        return None
    return jobs.enqueue(KIND, {})


def schedule_if_needed() -> int | None:
    try:
        if not _pending(plan()):
            return None
    except Exception:       # 啟動時的順手檢查,任何意外都不該擋住啟動
        _log.exception("moment sync check failed")
        return None
    return schedule()


def run_job(context: jobs.JobContext) -> None:
    from . import frame_capture, video as video_mod
    progress = context.report_progress
    context.checkpoint()
    p = plan()
    state = {"phase": "keeps", "done": 0, "total": len(p["keeps"]) + len(p["frames"]) + len(p["demote"]),
             "keeps": 0, "frames": 0, "demoted": 0, "errors": []}
    progress(dict(state))

    def note(err: str) -> None:
        state["errors"] = (state["errors"] + [err])[-10:]

    # 1. 原尺寸副本先做:便宜(一次 ffmpeg),而且原檔隨時可能被改掉。
    for m in p["keeps"]:
        context.checkpoint()
        try:
            if video_bookmarks.ensure_keep(m["video_id"], m["ts_ms"], m["source_signature"]):
                state["keeps"] += 1
        except Exception as exc:
            note(f"keep {m['video_id']}@{m['ts_ms']}: {exc}")
        state["done"] += 1
        progress(dict(state))

    # 2. 可被搜尋的幀(要跑模型)。影片索引關掉時整段跳過,打開之後下一輪會補。
    state["phase"] = "frames"
    if p["frames"] and video_mod.is_enabled():
        for vid, ts in p["frames"]:
            context.checkpoint()
            try:
                result = frame_capture.capture(vid, ts, reference=False)
                state["frames"] += int(bool(result.get("created")))
                for err in result.get("errors") or []:
                    note(f"frame {vid}@{ts}: {err}")
            except frame_capture.FrameCaptureError as exc:
                note(f"frame {vid}@{ts}: {exc.code}")
            state["done"] += 1
            progress(dict(state))
    else:
        state["done"] += len(p["frames"])

    # 3. 不再對應任何收藏的補幀:降回參考幀(不直接刪,槽裡可能正放著它)。
    state["phase"] = "cleanup"
    for vid, ts in p["demote"]:
        context.checkpoint()
        if frame_capture.demote(vid, ts):
            state["demoted"] += 1
        state["done"] += 1
    if p["gone"]:
        with db.transaction():
            db.executemany("DELETE FROM moment_frames WHERE video_id=? AND ts=?", p["gone"])
    video_bookmarks.prune_orphan_keeps()
    state["phase"] = "done"
    progress(dict(state))
