"""補跑:把場景與穿著程度補到既有的抽樣幀上(`backfill_video_axes`)。

新抽樣的影片在抽樣當下就算完了(見 `test_video_frame_axes.py`);這個 job 是給
在那之前就已經抽好樣的影片的。它與抽樣那條路呼叫的是**同一個函式**,因為兩段
各自寫「這一幀的場景」遲早會寫出兩種答案。

守的是 D-6 的三件事:

1. **重新解碼,不讀快取縮圖。** 縮圖是 384px 的二次 JPEG,抽樣那條路拿到的是
   `frame_max_side`(512)。兩批向量要放進同一個空間互相比較,同一個瞬間不該
   因為「是哪條路先跑到它」而落在不同的位置。
2. **解碼失敗不蓋掃描記號**,「算不出向量」才蓋 —— 後者是最終答案,前者不是
   (檔案可能在外接硬碟上、或正被別的程式寫)。
3. **ETA 用量的,不是估的**,而且它排在 video lane:抽樣與補跑不會同時對同一個
   `(video_id, ts)` 寫入。
"""
import json

import numpy as np
import pytest

from app import db as db_mod
from app import regions, video, visual_model
from tests.conftest import unit_vec
from tests.test_clothing_axis import _kp
from tests.test_exposure_axis import FIGURE, _figure_image
from tests.test_video_frame_axes import (BBOX, VKEY, _dino, _insert_instance,
                                         _make_video)


class _IndexerContext:
    def __init__(self, payload, report_progress):
        self.payload = payload
        self._report_progress = report_progress

    def report_progress(self, progress):
        self._report_progress(progress)

    def checkpoint(self):
        return None


# ---------- frames sampled before any of this existed ----------
#
# D-6:補跑**重新解碼**到 frame_max_side,不讀 data/thumbs/video 的快取縮圖。
# 縮圖是比較小的二次 JPEG,而這兩批向量要放進同一個空間互相比較 —— 同一個瞬間
# 不該因為「是哪條路先跑到它」而落在空間裡不同的位置。代價是每幀一次 ffmpeg
# seek,那就是這個 job 的全部成本,所以它自己一條 lane、可取消、ETA 要用量的。

def _sampled_frame(app_db, video_id, ts, *, thumb=True, poses=True):
    """A frame as the sampler leaves it: a row in the search model's space, a
    thumbnail on disk, and (usually) its people already detected."""
    db_mod.execute(
        "INSERT INTO video_frames(video_id, ts, model, vector, thumb, sharpness) "
        "VALUES (?,?,?,?,?,?)",
        (video_id, ts, "SigLIP2-B16", unit_vec(4, 0).tobytes(), int(thumb), 42.0))
    if thumb:
        db_mod.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
        _figure_image().save(
            db_mod.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg", "JPEG")
    if poses:
        _insert_instance(video_id, ts, _kp(**FIGURE), BBOX)


def _decoder(monkeypatch, image=None):
    """The ffmpeg seek this job is made of, recorded rather than run."""
    calls = []

    def extract_frame_at(path, ts, max_side):
        calls.append((path, ts, max_side))
        return image if image is not None else _figure_image()
    monkeypatch.setattr(video, "extract_frame_at", extract_frame_at)
    return calls


def _backfill(key=VKEY):
    from app import indexer
    progress = []
    indexer.run_video_axes_backfill_job(
        _IndexerContext({"model": key}, lambda p: progress.append(dict(p))))
    return progress[-1] if progress else {}


def test_the_backfill_fills_in_frames_sampled_before_the_axes_existed(
        app_db, tmp_path, monkeypatch):
    _dino(monkeypatch)
    _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)
    _sampled_frame(app_db, video_id, 5.0)

    last = _backfill()

    assert last["total"] == 2 and last["done"] == 2
    for ts in (1.0, 5.0):
        assert regions.get_frame_vector(video_id, ts, regions.SCENE_SPACE,
                                        VKEY) is not None
        assert app_db.query(
            "SELECT COUNT(*) c FROM video_frames WHERE video_id=? AND ts=? AND model=?",
            (video_id, ts, VKEY))[0]["c"] == 1
    # 穿著程度:一幀一人一條。(同一個 scope 下還有衣著的六條/人,那是階段 B
    # 的事,不是這個斷言在講的東西 —— 所以這裡指名 space。)
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=? AND space=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, regions.COVER_SPACE))[0]["c"] == 2


def test_the_backfill_decodes_the_frame_instead_of_reading_its_thumbnail(
        app_db, tmp_path, monkeypatch):
    """縮圖就在那裡,而且讀它比較快 —— 但那是 384px 的二次 JPEG,抽樣那條路拿
    到的是 frame_max_side。差別會系統性地留在向量裡,而它們要互相比較。"""
    _dino(monkeypatch)
    calls = _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0, thumb=True)

    _backfill()

    assert len(calls) == 1
    assert calls[0][1] == 1.0
    assert calls[0][2] == int(video.config()["frame_max_side"])


def test_a_frame_is_visited_once_however_many_axes_want_it(app_db, tmp_path,
                                                           monkeypatch):
    """兩個軸都還沒看過同一幀 —— 但解碼只該發生一次,那是這個 job 的全部成本。"""
    _dino(monkeypatch)
    calls = _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)

    assert _backfill()["total"] == 1
    assert len(calls) == 1


def test_a_frame_already_looked_at_is_left_alone(app_db, tmp_path, monkeypatch):
    """進度是掃描記號而不是「有沒有向量」:沒有場景的幀不能每次都重算一遍。"""
    _dino(monkeypatch)
    _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)
    _backfill()

    assert _backfill()["total"] == 0
    from app import indexer
    assert indexer.start_video_axes_backfill() is None


def test_a_frame_that_will_not_decode_is_not_marked_as_looked_at(app_db, tmp_path,
                                                                 monkeypatch):
    """解碼失敗和「這一幀沒有場景」是兩件事:前者下次要再遇到它(檔案可能在
    外接硬碟上),後者是最終答案。"""
    _dino(monkeypatch)
    monkeypatch.setattr(video, "extract_frame_at", lambda *a: 1 / 0)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)

    last = _backfill()

    assert last["done"] == 1 and last["errors"]
    assert app_db.query("SELECT COUNT(*) c FROM video_axis_scans")[0]["c"] == 0


def test_the_eta_is_measured_on_this_machine_not_guessed(app_db, tmp_path,
                                                         monkeypatch):
    """5b 的規矩:先量再對 UI 承諾。前幾幀之前不報 ETA。"""
    from app import indexer
    _dino(monkeypatch)
    _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    for i in range(indexer.ETA_SAMPLE_FRAMES + 2):
        _sampled_frame(app_db, video_id, float(i), poses=False)
    seen = []
    monkeypatch.setattr(indexer.jobs, "is_cancelled", lambda job_id: False)
    indexer.run_video_axes_backfill_job(
        _IndexerContext({"model": VKEY}, lambda p: seen.append(dict(p))))

    early = [p for p in seen if p["done"] < indexer.ETA_SAMPLE_FRAMES]
    assert all(p["eta_sec"] is None and p["per_frame_ms"] is None for p in early)
    assert seen[-1]["eta_sec"] == 0 and seen[-1]["per_frame_ms"] is not None
    # 解出來的幀數要和走訪過的幀數分開報:兩者的差就是解碼失敗的數量。
    assert seen[-1]["decoded"] == seen[-1]["done"]


def test_with_dinov2_off_the_backfill_still_measures_exposure(app_db, tmp_path,
                                                              monkeypatch):
    """穿著程度不需要權重,所以「DINO 關著」不能讓整個影片幀的補跑停擺 ——
    而場景要留在待辦裡,等模型回來。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)

    _backfill(key=None)

    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 1
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=?", (video_id,))}
    assert scanned == {regions.AXIS_EXPOSURE}


def test_the_backfill_is_opt_in_and_single_flight(app_db, tmp_path, monkeypatch):
    """和照片那一半同樣的規矩,只是排在 video lane —— 抽樣與補跑不會同時寫
    同一個 (video_id, ts)。"""
    from app import indexer, jobs
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    assert indexer.start_video_axes_backfill() is None      # 沒有待補的幀

    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)
    job_id = indexer.start_video_axes_backfill()

    assert job_id is not None
    assert indexer.start_video_axes_backfill() is None      # 已經排著了
    row = app_db.query("SELECT kind FROM jobs WHERE id=?", (job_id,))[0]
    assert row["kind"] == "backfill_video_axes"
    assert jobs.lane_for("backfill_video_axes") == "video"
