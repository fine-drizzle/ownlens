"""補跑回報的 ETA 是**量到的**,而且失敗的 seek 也算時間。

`per_frame_ms` 的分母是走訪過的幀數,所以分子必須也把每一幀都算進去 —— 包含解碼
失敗的那些。少算的話,一整批解不開的幀(影片在拔掉的外接硬碟上是最常見的一種)
會把每幀成本一路拉向 0,設定頁於是顯示「馬上就好」,而後面還排著幾千幀。那正是
這個量測存在的理由的反面(5b:先量再對 UI 承諾)。
"""
import pytest

from app import indexer, regions, video, visual_model
from tests.conftest import PRIMARY_MODEL, make_video, make_video_frame, unit_vec

TICK = 0.5      # 每次 monotonic() 前進這麼多秒 → 每幀剛好 0.5 秒


class _IndexerContext:
    def __init__(self, payload, report_progress):
        self.payload = payload
        self._report_progress = report_progress

    def report_progress(self, progress):
        self._report_progress(progress)

    def checkpoint(self):
        return None


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        self.now += TICK
        return self.now


@pytest.fixture
def videos_on(app_db):
    app_db.set_setting("videos_enabled", "1")
    return app_db


@pytest.fixture
def dino_off(monkeypatch):
    """只跑穿著程度:不吃權重檔,所以這一題不必假裝載入一個模型。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: None)


def _run(monkeypatch, n_frames, fail_every_frame):
    clock = _Clock()
    monkeypatch.setattr(indexer, "time", clock)

    def extract(path, ts, max_side):
        if fail_every_frame:
            raise RuntimeError("外接硬碟不在了")
        return object()
    monkeypatch.setattr(video, "extract_frame_at", extract)
    monkeypatch.setattr(regions, "index_video_frame_axes",
                        lambda vid, ts, rgb, key: {regions.AXIS_EXPOSURE: 1})

    seen = []
    indexer.run_video_axes_backfill_job(
        _IndexerContext({"model": None, "axes": [regions.AXIS_EXPOSURE]},
                        lambda p: seen.append(dict(p))))
    return seen


def _frames(db, n):
    vid = make_video(db, "C:/v/a.mp4")
    for i in range(n):
        make_video_frame(db, vid, float(i), unit_vec(4, 0), model=PRIMARY_MODEL)
        db.execute(
            "INSERT INTO video_pose_instances"
            "(video_id, ts, person_idx, bbox, kp2d, desc2d, desc2d_mirror, conf2d, quality2d) "
            "VALUES (?,?,0,'[0,0,1,1]',?,?,?,?,1.0)",
            (vid, float(i), b"", b"", b"", b""),
        )
    return vid


def test_frames_that_fail_to_decode_still_count_toward_the_measured_cost(
        videos_on, dino_off, monkeypatch):
    n = indexer.ETA_SAMPLE_FRAMES + 2
    _frames(videos_on, n)

    seen = _run(monkeypatch, n, fail_every_frame=True)

    last = seen[-1]
    assert last["done"] == n and last["decoded"] == 0 and len(last["errors"]) == n
    # 每幀真的花了 0.5 秒,不是 0 秒。
    assert last["per_frame_ms"] == int(TICK * 1000)
    at_sample = [p for p in seen if p["done"] == indexer.ETA_SAMPLE_FRAMES][0]
    assert at_sample["eta_sec"] == int(TICK * (n - indexer.ETA_SAMPLE_FRAMES))


def test_a_clean_run_measures_the_same_way(videos_on, dino_off, monkeypatch):
    """成功與失敗走的是兩條 return 路徑,兩條都要記時間 —— 否則同一台機器上
    「全部成功」和「全部失敗」會報出差了一倍的每幀成本。"""
    n = indexer.ETA_SAMPLE_FRAMES + 2
    _frames(videos_on, n)

    seen = _run(monkeypatch, n, fail_every_frame=False)

    assert seen[-1]["decoded"] == n
    assert seen[-1]["per_frame_ms"] == int(TICK * 1000)
