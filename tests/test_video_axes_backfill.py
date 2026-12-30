"""Backfill: compute scene and exposure axes on previously sampled frames (`backfill_video_axes`).

Newly sampled videos compute these during sampling (see `test_video_frame_axes.py`);
this job covers videos sampled earlier. It calls the exact same helper function
as the sampler so the two paths cannot diverge on what a frame's scene is.

Protects three design invariants:

1. **Re-decode instead of reading cached thumbnails.** Thumbnails are 384px
   re-encoded JPEGs, while the sampler receives `frame_max_side` (512). Both
   sets of vectors share the same comparison space, so the same instant must
   not land at different coordinates depending on which path ran first.
2. **Do not mark scan completion on decode failure**; only mark it when a frame
   genuinely yields no vector (the latter is final, the former may be transient,
   e.g. an unplugged drive or a file still being written).
3. **Measure ETA instead of guessing**, and run on the video lane so sampling
   and backfill never write to the same `(video_id, ts)` concurrently.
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
# D-6: backfill re-decodes to frame_max_side rather than reading cached
# thumbnails from data/thumbs/video. Thumbnails are smaller re-encoded JPEGs,
# and both vector batches share one comparison space -- the same instant must
# not land in different places depending on which path reached it first. That
# costs one ffmpeg seek per frame, so this job gets its own lane, supports
# cancellation, and reports a measured ETA.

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
    # Exposure: one vector per person per frame. (The same scope also stores six
    # clothing vectors per person, which is separate from this assertion -- so
    # filter explicitly by space.)
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=? AND space=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, regions.COVER_SPACE))[0]["c"] == 2


def test_the_backfill_decodes_the_frame_instead_of_reading_its_thumbnail(
        app_db, tmp_path, monkeypatch):
    """Thumbnails exist and are faster to read, but they are 384px re-encoded JPEGs
    whereas sampling receives frame_max_side. That difference systematically
    shifts vectors that must be compared in the same space."""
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
    """Two axes still need the same frame, but decoding should run only once since it is the whole job cost."""
    _dino(monkeypatch)
    calls = _decoder(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)

    assert _backfill()["total"] == 1
    assert len(calls) == 1


def test_a_frame_already_looked_at_is_left_alone(app_db, tmp_path, monkeypatch):
    """Progress tracks scan markers, not vector existence: frames without a scene must not be recomputed forever."""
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
    """A decode failure differs from "no scene in this frame": the former should be
    retried later (e.g. an external drive), while the latter is a final answer."""
    _dino(monkeypatch)
    monkeypatch.setattr(video, "extract_frame_at", lambda *a: 1 / 0)
    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)

    last = _backfill()

    assert last["done"] == 1 and last["errors"]
    assert app_db.query("SELECT COUNT(*) c FROM video_axis_scans")[0]["c"] == 0


def test_the_eta_is_measured_on_this_machine_not_guessed(app_db, tmp_path,
                                                         monkeypatch):
    """Measure before promising an ETA to the UI: omit ETA until enough frames are sampled."""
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
    # Report decoded frames separately from visited frames; the gap is the decode failure count.
    assert seen[-1]["decoded"] == seen[-1]["done"]


def test_with_dinov2_off_the_backfill_still_measures_exposure(app_db, tmp_path,
                                                              monkeypatch):
    """Exposure needs no model weights, so disabling DINO should not block the entire
    backfill -- scene stays pending until the model is enabled again."""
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
    """Same rule as photos, scheduled on the video lane so sampling and backfill
    never write to the same (video_id, ts) concurrently."""
    from app import indexer, jobs
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    assert indexer.start_video_axes_backfill() is None      # no pending frames

    video_id = _make_video(app_db, tmp_path)
    _sampled_frame(app_db, video_id, 1.0)
    job_id = indexer.start_video_axes_backfill()

    assert job_id is not None
    assert indexer.start_video_axes_backfill() is None      # already queued
    row = app_db.query("SELECT kind FROM jobs WHERE id=?", (job_id,))[0]
    assert row["kind"] == "backfill_video_axes"
    assert jobs.lane_for("backfill_video_axes") == "video"
