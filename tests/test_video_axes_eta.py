"""Backfill ETA is measured rather than guessed, and failed seeks count toward elapsed time.

Because ``per_frame_ms`` divides by visited frames, the numerator must include
every frame -- including those that fail to decode. Omitting them causes a batch
of unreadable frames (e.g. an unplugged external drive) to drive per-frame cost
toward 0, making Settings report "almost done" while thousands of frames remain.
"""
import pytest

from app import indexer, regions, video, visual_model
from tests.conftest import PRIMARY_MODEL, make_video, make_video_frame, unit_vec

TICK = 0.5      # seconds advanced per monotonic() call -> exactly 0.5s per frame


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
    """Run exposure only: no model weights required, so no fake model load is needed."""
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
    # Each frame genuinely took 0.5s, not 0s.
    assert last["per_frame_ms"] == int(TICK * 1000)
    at_sample = [p for p in seen if p["done"] == indexer.ETA_SAMPLE_FRAMES][0]
    assert at_sample["eta_sec"] == int(TICK * (n - indexer.ETA_SAMPLE_FRAMES))


def test_a_clean_run_measures_the_same_way(videos_on, dino_off, monkeypatch):
    """Success and failure follow two return paths and both must record timing --
    otherwise all-success and all-failure runs report 2x different per-frame costs."""
    n = indexer.ETA_SAMPLE_FRAMES + 2
    _frames(videos_on, n)

    seen = _run(monkeypatch, n, fail_every_frame=False)

    assert seen[-1]["decoded"] == n
    assert seen[-1]["per_frame_ms"] == int(TICK * 1000)
