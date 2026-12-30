"""Motion blur on sampled frames: measurement, burst selection, dedup, and representative-frame choice.

No ffmpeg or model is loaded here. Protects three invariants that break silently:

1. Sharpness is only a tiebreak and never drops a frame -- Laplacian variance
   has no scale comparable across different videos.
2. Dedup direction: between two near-identical frames, keeping the first one
   lets a motion-blurred frame stand in for the whole shot.
3. When one ffmpeg process consumes multiple `-ss` seeks, dropping a single
   frame misaligns every subsequent timestamp -- fall back to one seek per
   process instead.
"""
import numpy as np
import pytest
from PIL import Image, ImageFilter

from app import search, video
from conftest import make_video, make_video_frame, unit_vec


def _noise_image(seed: int = 0, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))


def _blurred(img: Image.Image, radius: float = 4.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


# ---------- the measurement ----------

def test_blur_lowers_the_sharpness_number():
    sharp = _noise_image()
    assert video.frame_sharpness(sharp) > video.frame_sharpness(_blurred(sharp)) * 2


def test_a_flat_frame_is_not_an_error():
    """No edges at all is a legitimate frame (a fade, a white wall), not a
    failure — it just loses every tiebreak."""
    assert video.frame_sharpness(Image.new("RGB", (64, 64), "white")) == 0.0
    assert video.frame_sharpness(Image.new("RGB", (2, 2), "white")) == 0.0


# ---------- picking one frame out of a burst ----------

def test_the_burst_reports_the_time_the_chosen_frame_is_really_at():
    sharp = _noise_image()
    burst = [_blurred(sharp), _blurred(sharp, 2.0), sharp]
    ts, chosen = video._pick_sharpest(10.0, burst, step=1 / 30)

    assert chosen is sharp
    assert ts == pytest.approx(10.0 + 2 / 30)


def test_without_a_frame_rate_the_burst_keeps_the_seek_timestamp():
    """fps could not be parsed: the picked image is still the one embedded,
    thumbnailed and pose-detected, so every axis still describes one instant —
    only the label stays at the seek."""
    sharp = _noise_image()
    ts, chosen = video._pick_sharpest(10.0, [_blurred(sharp), sharp], step=0.0)

    assert chosen is sharp and ts == 10.0


def test_burst_of_one_costs_nothing(monkeypatch):
    called = []
    monkeypatch.setattr(video, "frame_sharpness",
                        lambda img: called.append(img) or 1.0)
    img = _noise_image()

    assert video._pick_sharpest(3.0, [img], step=1 / 30) == (3.0, img)
    assert called == []


# ---------- batching many seeks into one process ----------

def test_a_short_batch_is_refused_rather_than_misaligned(monkeypatch):
    """A seek past the end of the file yields no frame. Returning what came
    back would shift every later image onto the wrong timestamp; None sends the
    caller to the one-process-per-timestamp path instead."""
    monkeypatch.setattr(video, "_run_mjpeg",
                        lambda cmd, timeout, what: [_noise_image(), _noise_image()])

    assert video._seek_many("x.mp4", [1.0, 2.0, 3.0], 1, 512) is None


def test_a_failed_batch_is_refused_not_raised(monkeypatch):
    def boom(cmd, timeout, what):
        raise RuntimeError("no such option: -fps_mode")
    monkeypatch.setattr(video, "_run_mjpeg", boom)

    assert video._seek_many("x.mp4", [1.0, 2.0], 1, 512) is None


def test_a_full_batch_is_split_back_into_one_group_per_timestamp(monkeypatch):
    imgs = [_noise_image(i) for i in range(6)]
    monkeypatch.setattr(video, "_run_mjpeg", lambda cmd, timeout, what: imgs)

    groups = video._seek_many("x.mp4", [1.0, 2.0, 3.0], 2, 512)

    assert groups == [imgs[0:2], imgs[2:4], imgs[4:6]]


def test_the_batch_seeks_each_timestamp_separately(monkeypatch):
    """Batching is about process creation, not about decoding a range: every
    timestamp must still get its own input seek."""
    seen = {}

    def capture(cmd, timeout, what):
        seen["cmd"] = cmd
        return [_noise_image(i) for i in range(3)]
    monkeypatch.setattr(video, "_run_mjpeg", capture)
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "ffmpeg")

    video._seek_many("x.mp4", [1.0, 5.0, 9.0], 1, 512)

    cmd = seen["cmd"]
    assert [cmd[i + 1] for i, a in enumerate(cmd) if a == "-ss"] == \
        ["1.000", "5.000", "9.000"]
    assert cmd.count("-i") == 3
    # concat gives every trimmed input a PTS of 0; the default CFR output would
    # then drop all but the first as duplicates.
    assert "-fps_mode" in cmd and cmd[cmd.index("-fps_mode") + 1] == "passthrough"


# ---------- de-duplication ----------

def _index_job(app_db, tmp_path, monkeypatch, frames, duration=30.0):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, duration))
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: frames)
    # One vector for every frame: to de-duplication these are the same moment,
    # which is exactly the situation where sharpness decides.
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack(
        [unit_vec(4, 0) for _ in images]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})
    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))
    return video_id


def test_a_blurred_frame_does_not_get_to_stand_for_the_shot(app_db, tmp_path,
                                                            monkeypatch):
    sharp = _noise_image()
    video_id = _index_job(app_db, tmp_path, monkeypatch,
                          [(0.2, _blurred(sharp)), (2.2, sharp)])

    rows = app_db.query("SELECT ts, sharpness FROM video_frames WHERE video_id=?",
                        (video_id,))
    assert [r["ts"] for r in rows] == [2.2]
    assert rows[0]["sharpness"] > 0


def test_a_marginally_sharper_frame_does_not_move_the_hit(app_db, tmp_path,
                                                          monkeypatch):
    """Swapping costs the user a hit at a different point on the timeline, so
    it is only worth a clear win."""
    sharp = _noise_image()
    video_id = _index_job(app_db, tmp_path, monkeypatch,
                          [(0.2, sharp), (2.2, _noise_image(1))])

    rows = app_db.query("SELECT ts FROM video_frames WHERE video_id=?", (video_id,))
    assert [r["ts"] for r in rows] == [0.2]


def test_only_the_kept_frame_leaves_a_thumbnail(app_db, tmp_path, monkeypatch):
    """The swap happens before anything is written: a thumbnail already on disk
    would be the frame we decided against."""
    sharp = _noise_image()
    video_id = _index_job(app_db, tmp_path, monkeypatch,
                          [(0.2, _blurred(sharp)), (2.2, sharp)])

    from app import db as db_mod
    names = sorted(p.name for p in db_mod.VIDEO_THUMB_DIR.glob(f"{video_id}_*.jpg"))
    assert names == [f"{video_id}_2200.jpg"]


# ---------- which frame represents a hit ----------

def test_the_sharpest_of_the_equally_good_frames_represents_the_segment():
    vids = np.array([1, 1, 1], dtype=np.int64)
    ts = np.array([1.0, 2.0, 3.0])
    scores = np.array([0.900, 0.895, 0.890])
    sharp = {(1, 1.0): 10.0, (1, 2.0): 900.0, (1, 3.0): 20.0}

    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              sharpness=sharp)
    segment = hits[1]["segments"][0]

    assert segment["rep_ts"] == 2.0
    # the segment still scores what its best frame scores
    assert segment["score"] == pytest.approx(0.900)


def test_a_clearly_better_frame_is_not_traded_away_for_focus():
    vids = np.array([1, 1], dtype=np.int64)
    ts = np.array([1.0, 2.0])
    scores = np.array([0.90, 0.50])
    sharp = {(1, 1.0): 10.0, (1, 2.0): 900.0}

    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.1,
                              sharpness=sharp)

    assert hits[1]["segments"][0]["rep_ts"] == 1.0


def test_frames_indexed_before_the_column_existed_keep_the_old_behaviour(app_db):
    """`sharpness` is NULL for every frame of an older library; that must read
    as "no opinion", not as zero."""
    video_id = make_video(app_db, "old.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    make_video_frame(app_db, video_id, 2.0, unit_vec(4, 1))
    search.invalidate_video_cache()

    assert search.video_frame_sharpness() == {}

    hits = search._merge_hits(
        np.array([video_id, video_id], dtype=np.int64), np.array([1.0, 2.0]),
        np.array([0.90, 0.899]), gap=10, top_k=10, min_score=0.5,
        sharpness=search.video_frame_sharpness())
    assert hits[video_id]["segments"][0]["rep_ts"] == 1.0


def _video_context(job_id, payload, progress_cb):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, payload=payload,
                           report_progress=progress_cb, checkpoint=lambda: None)
