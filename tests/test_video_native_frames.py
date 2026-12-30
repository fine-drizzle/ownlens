"""Decoding sampled frames at native resolution, and its only real cost: memory.

Previously, every sampled frame was scaled down by ffmpeg to `frame_max_side`
(512) before any consumer saw it. That constant was originally chosen for CLIP
when CLIP was the sole consumer, and quietly became everyone's resolution: pose
detection wanted 1024 and exposure wanted 640, so video keypoints were
systematically coarser than photos and exposure carried a direct bias against
the 640px photo path (its distance is an absolute difference). Photos never had
this issue because originals are kept and each axis resizes for itself.

`-vf scale` runs *after* decoding, so removing it keeps decode cost unchanged.
The real extra cost is memory (~25 MB per 4K RGB frame, ~100 MB at 8K), so two
invariants are pinned here:

1. Native mode never passes a scale filter to ffmpeg.
2. Concurrent frames in flight are capped by a pixel budget rather than a fixed
   `seek_batch`. Frames in a segment are streamed and landed rather than
   collected into a single list.
"""
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app import video
from conftest import unit_vec


def _fake_ffmpeg(monkeypatch):
    """Record command lines without executing them; the flags are what is under test."""
    seen = []
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(video.subprocess, "run", lambda cmd, **k: (
        seen.append(cmd),
        SimpleNamespace(returncode=0, stdout=b"", stderr=b""))[1])
    return seen


# ---------- 1. Native means no scaling ----------

def test_native_decoding_never_asks_ffmpeg_to_scale(monkeypatch):
    seen = _fake_ffmpeg(monkeypatch)

    video._seek_one("a.mp4", 1.0, 1, 0)
    video._seek_many("a.mp4", [1.0, 2.0], 1, 0)

    assert "-vf" not in seen[0]
    assert "scale=" not in " ".join(seen[1])


def test_a_max_side_still_scales_when_someone_asks_for_it(monkeypatch):
    """0 is the default, not the only option: users can still downscale on constrained machines."""
    seen = _fake_ffmpeg(monkeypatch)

    video._seek_one("a.mp4", 1.0, 1, 512)
    video._seek_many("a.mp4", [1.0, 2.0], 1, 512)

    assert seen[0][seen[0].index("-vf") + 1] == "scale='min(512,iw)':-2"
    assert "scale='min(512,iw)':-2" in " ".join(seen[1])


def test_the_shipped_default_is_native():
    """Guard against reverting the default to 512, under which the two tests above would still pass."""
    assert int(video.DEFAULT_CONFIG["frame_max_side"]) == 0


# ---------- 2. Memory is capped based on frame size ----------

def test_bigger_frames_mean_fewer_of_them_alive_at_once(monkeypatch):
    monkeypatch.setattr(video, "config", lambda: dict(video.DEFAULT_CONFIG))
    ceiling = video._clamped_int("seek_batch", 12, 1, 32)

    assert video._frames_in_flight(640 * 360) == ceiling      # small frames: configured cap applies
    assert video._frames_in_flight(None) == ceiling           # unknown size: fall back to configured cap
    assert 1 <= video._frames_in_flight(7680 * 4320) < video._frames_in_flight(3840 * 2160)


# ---------- 3. Segment frames are streamed instead of collected into a list ----------

def _img(seed: int, size: int = 32) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def test_frames_land_while_the_segment_is_still_being_decoded(app_db, tmp_path,
                                                              monkeypatch):
    """At 8K only one frame is held at a time, so earlier frames are already stored when frame i is pulled.

    This enforces the memory guard for removing scaling: if extract_segment were
    ever collected into a list again, the database would stay empty until the end.
    """
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))
    rows_seen = []

    def source(*a, **k):
        for i in range(6):
            rows_seen.append(app_db.query(
                "SELECT COUNT(*) c FROM video_frames WHERE video_id=?",
                (video_id,))[0]["c"])
            yield (float(i), _img(i))

    batch_sizes = []
    monkeypatch.setattr(video, "probe", lambda p: {"width": 7680, "height": 4320,
                                                   "fps": 30.0})
    monkeypatch.setattr(video, "extract_segment", source)
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: (
        batch_sizes.append(len(images)),
        np.vstack([unit_vec(8, i) for i in range(len(images))]))[1])
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    # Measures the sampling pipeline, not pose detection -- running ONNX only slows the test down.
    from app import pose
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: 0)
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})

    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))

    # Frames in flight follow the pixel budget rather than seek_batch (12) -- far smaller at 8K.
    budget = video._frames_in_flight(7680 * 4320)
    assert max(batch_sizes) == budget < video._clamped_int("seek_batch", 12, 1, 32)
    # Earlier frames are persisted while iterating, but not all of them (one stays pending).
    # Check both bounds: 0 means collected into a list; 6 means pending was not held back.
    assert 0 < rows_seen[-1] < 6
    assert app_db.query("SELECT COUNT(*) c FROM video_frames WHERE video_id=?",
                        (video_id,))[0]["c"] == 6


def _video_context(job_id, payload, progress_cb):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, payload=payload,
                           report_progress=progress_cb, checkpoint=lambda: None)
