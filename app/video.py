"""Video indexing and playback.

Pipeline: scan and register videos -> probe (codec/duration) -> low-resolution
adaptive probe for viewpoint/background changes -> native-resolution frame
extraction at representative moments + embedding deduplication -> pose /
multi-axis indexing -> persist to ``video_frames``.
Falls back per video to fixed-interval sparse seeking if adaptive probing fails.
Search merges hit frames into segments and plays from the segment start.
(pyscenedetect was removed because full-video decoding was a major bottleneck;
uniform sampling plus deduplication is sufficient for search.)

Format compatibility (the main pitfall for smooth browser playback): probed
codec/container determines ``play_status`` — direct play for H.264/VP9/AV1 in
browser-friendly containers, automatic remux for H.264 in MKV/AVI, manual
transcode for HEVC/etc., and explicit ``unsupported`` when unparseable.

Note: imageio-ffmpeg ships ``ffmpeg`` without ``ffprobe``, so probing parses
``ffmpeg -i`` stderr. All ffmpeg calls pass argument lists (safe for Unicode
and spaces), hide the console window on Windows, and support cancellation.

Tunable parameters live in ``config/video_config.yaml`` (reloaded on mtime).
"""
import io
import re
import subprocess
import threading
from queue import Empty, Queue
from pathlib import Path

import numpy as np
from PIL import Image

from . import artifacts, db, jobs, minor_guard, models, util, visual_model
from .i18n import N_, tr

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "video_config.yaml"

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wmv", ".ts", ".flv"}

# Containers/codecs a browser plays directly (no remux/transcode needed).
DIRECT_CONTAINERS = {".mp4", ".m4v", ".mov", ".webm"}
DIRECT_VCODECS = {"h264", "vp9", "av1"}
BROWSER_AUDIO_CODECS = {None, "aac", "mp3", "opus", "vorbis"}

# Windows: don't flash a console window for each ffmpeg child.
_NO_WINDOW = 0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0

# Preset names are config keys, API values, and DB values, so they stay fixed;
# listed here with N_() for i18n_sync and translated via tr() in the UI.
PRESET_LABELS = (N_("低"), N_("中"), N_("高"))

DEFAULT_CONFIG = {
    "presets": {
        "低": {"cap_at_1h_sec": 90.0, "short_interval_sec": 4.0,
              "dedup_cosine": 0.96},
        "中": {"cap_at_1h_sec": 60.0, "short_interval_sec": 4.0,
              "dedup_cosine": 0.97},
        "高": {"cap_at_1h_sec": 30.0, "short_interval_sec": 2.0,
              "dedup_cosine": 0.98},
    },
    "short_anchor_sec": 12.0,
    "short_min_frames": 3,
    "default_preset": "中",
    "frame_max_side": 0,        # 0 = native resolution; each consumer downscales as needed (see _scale_args)
    "thumb_max_side": 384,
    "segment_chunk_sec": 120.0,
    "sampling_strategy": "adaptive_probe",
    # adaptive_probe first inspects tiny grayscale frames, then sends only the
    # selected timestamps through the native-resolution/model pipeline below.
    # The probe grid is deliberately denser than the expensive-frame grid: it
    # is a safety net for A -> C -> A changes, not a set of searchable frames.
    "adaptive_probe_interval_sec": 15.0,
    "adaptive_stable_multiplier": 2.0,
    "adaptive_min_interval_sec": 2.0,
    "adaptive_probe_max_side": 96,
    "adaptive_global_mad": 0.20,
    "adaptive_border_mad": 0.16,
    "adaptive_hist_distance": 0.12,
    "adaptive_max_selected_per_hour": 240,
    "sharpness_burst": 1,
    "seek_batch": 12,
    "merge_gap_sec": 10.0,
    "hit_dedup_cosine": 0.95,
    "hit_top_k": 300,
    "hit_min_score": 0.5,
}


# ---------- Config file (auto-reloaded by mtime) ----------

_cfg_lock = threading.Lock()
_cfg_state: dict = {"mtime": None, "cfg": None}


def config() -> dict:
    return util.load_yaml_config(
        CONFIG_PATH,
        DEFAULT_CONFIG,
        nested_keys=("presets",),
        state=_cfg_state,
        lock=_cfg_lock,
    )


def default_preset() -> str:
    p = str(db.get_setting("video_default_preset") or config().get("default_preset") or "中")
    return p if p in config()["presets"] else "中"


def auto_index_enabled() -> bool:
    return is_enabled() and db.get_setting("video_auto_index", "0") == "1"


def set_auto_index_enabled(enabled: bool) -> None:
    db.set_setting("video_auto_index", "1" if enabled else "0")


def preset_params(name: str | None) -> dict:
    presets = config()["presets"]
    return presets.get(name) or presets.get(default_preset()) or next(iter(presets.values()))


def effective_cap_sec(duration: float | None, pp: dict) -> float:
    """Adaptive average sampling interval: sparser for long videos, denser for short ones.

    Anchors: at least 3 frames for a 12s clip; ~60s per frame for a 1h video on
    medium density. Between anchors the interval follows a power curve (linear
    on a log-log plot). Videos over 1h stay at the minimum density; videos under
    12s still sample at least 3 timestamps.

    Legacy configs (``frame_cap_sec`` without ``cap_at_1h_sec``) keep the fixed interval."""
    import math
    cap1h = pp.get("cap_at_1h_sec")
    if not cap1h:
        return float(pp.get("frame_cap_sec", 5.0))
    cfg = config()
    anchor = max(1.0, float(cfg.get("short_anchor_sec", 12.0)))
    min_frames = max(1, int(cfg.get("short_min_frames", 3)))
    short_cap = min(float(pp.get("short_interval_sec", anchor / min_frames)),
                    anchor / min_frames)
    d = float(duration) if duration and duration > 0 else 60.0
    if d <= anchor:
        return max(0.05, min(short_cap, d / min_frames))
    capped_d = min(d, 3600.0)
    exponent = math.log(float(cap1h) / short_cap) / math.log(3600.0 / anchor)
    return float(short_cap * ((capped_d / anchor) ** exponent))


def estimated_frame_count(duration: float | None, pp: dict) -> int:
    if not duration or duration <= 0:
        return 0
    import math
    cap = effective_cap_sec(duration, pp)
    floor = int(config().get("short_min_frames", 3)) \
        if duration <= float(config().get("short_anchor_sec", 12.0)) else 1
    return max(floor, int(math.ceil(duration / max(cap, 0.05))))


def sampling_profiles() -> dict[str, list[dict]]:
    """Curve points consumed by the UI; backend is the single source of
    truth so the graph can never drift from actual indexing behavior."""
    points = [(6, tr("6秒")), (12, tr("12秒")), (30, tr("30秒")), (60, tr("1分")),
              (300, tr("5分")), (600, tr("10分")), (1800, tr("30分")),
              (3600, tr("1小時")), (7200, tr("2小時"))]
    return {
        name: [{"duration": d, "label": label,
                "interval": round(effective_cap_sec(d, pp), 2),
                "frames": estimated_frame_count(d, pp)}
               for d, label in points]
        for name, pp in config()["presets"].items()
    }


def is_enabled() -> bool:
    return db.get_setting("videos_enabled", "0") == "1"


# ---------- ffmpeg ----------

_FFMPEG: str | None = None
_NVENC_AVAILABLE: bool | None = None


def ffmpeg_exe() -> str:
    global _FFMPEG
    if _FFMPEG is None:
        import imageio_ffmpeg
        _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    return _FFMPEG


def _has_nvenc() -> bool:
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is None:
        try:
            proc = subprocess.run(
                [ffmpeg_exe(), "-hide_banner", "-encoders"], capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=15,
                creationflags=_NO_WINDOW)
            _NVENC_AVAILABLE = proc.returncode == 0 and "h264_nvenc" in (proc.stdout or "")
        except Exception:
            _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)")
_VID_RE = re.compile(r"Stream #\d+:\d+.*?:\s*Video:\s*(\w+).*?(\d{2,5})x(\d{2,5})", re.S)
_VID_CODEC_RE = re.compile(r"Stream #\d+:\d+.*?:\s*Video:\s*(\w+)")
_AUD_RE = re.compile(r"Stream #\d+:\d+.*?:\s*Audio:\s*(\w+)")
_FPS_RE = re.compile(r",\s*(\d+(?:\.\d+)?)\s*fps\b")
_ROT_MATRIX_RE = re.compile(r"displaymatrix:\s*rotation of\s*([+-]?\d+(?:\.\d+)?)\s*degrees", re.I)
_ROT_TAG_RE = re.compile(r"^\s*rotate\s*:\s*([+-]?\d+(?:\.\d+)?)\b", re.I | re.M)


def probe(path: str) -> dict | None:
    """Parse `ffmpeg -i` stderr (imageio-ffmpeg ships no ffprobe). ffmpeg exits
    non-zero when given no output file — that's expected, we only read stderr.
    Returns {duration, vcodec, acodec, width, height, container} or None."""
    try:
        proc = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30, creationflags=_NO_WINDOW)
    except Exception:
        return None
    err = proc.stderr or ""
    dm = _DUR_RE.search(err)
    duration = None
    if dm:
        h, m, s = int(dm.group(1)), int(dm.group(2)), float(dm.group(3))
        duration = h * 3600 + m * 60 + s
    vcodec = width = height = None
    vm = _VID_RE.search(err)
    if vm:
        vcodec, width, height = vm.group(1).lower(), int(vm.group(2)), int(vm.group(3))
        rm = _ROT_MATRIX_RE.search(err) or _ROT_TAG_RE.search(err)
        if rm and width and height:
            try:
                if round(abs(float(rm.group(1)))) % 180 == 90:
                    width, height = height, width
            except ValueError:
                pass
    else:
        vc = _VID_CODEC_RE.search(err)
        vcodec = vc.group(1).lower() if vc else None
    am = _AUD_RE.search(err)
    acodec = am.group(1).lower() if am else None
    fm = _FPS_RE.search(err)
    fps = float(fm.group(1)) if fm else None
    if vcodec is None and duration is None:
        return None  # not a parseable video
    return {"duration": duration, "vcodec": vcodec, "acodec": acodec,
            "width": width, "height": height, "fps": fps,
            "container": Path(path).suffix.lower()}


def decide_play_status(container: str | None, vcodec: str | None,
                       acodec: str | None = None) -> str:
    if (vcodec in DIRECT_VCODECS and container in DIRECT_CONTAINERS
            and acodec in BROWSER_AUDIO_CODECS):
        return "direct"
    if vcodec == "h264":
        return "remux"          # e.g. MKV/AVI holding H.264 → cheap container swap
    if vcodec:
        return "transcode"      # HEVC / mpeg4 / vc1 ... → needs re-encode
    return "unsupported"


# ---------- Scan registration (called by indexer) ----------

def sync_scanned(found: dict, progress: dict, progress_cb, *, context=None) -> None:
    from .infrastructure.resources import artifact_leases
    checkpoint = context.checkpoint if context is not None else None
    with artifact_leases.write(checkpoint=checkpoint):
        _sync_scanned(found, progress, progress_cb, checkpoint=checkpoint)


def _sync_scanned(found: dict, progress: dict, progress_cb, *, checkpoint=None) -> None:
    """found: ``{path_str: (dir_id, Path)}`` — all video paths found during scan.

    Maintains the ``videos`` table: probes and registers new files, marks
    vanished files ``missing``, and clears frames + re-probes changed files.
    Only registers and probes; content indexing is triggered explicitly."""
    known = {r["path"]: r for r in db.query("SELECT * FROM videos")}
    # Videos blocked by minor guard (app/minor_guard.py) stay hidden via missing=1 even on disk.
    blocked = {r["video_id"] for r in db.query(
        "SELECT video_id FROM minor_video_blocks WHERE allowed=0")}
    for path, row in known.items():
        if checkpoint is not None:
            checkpoint()
        if row["id"] in blocked:
            continue
        exists = path in found
        if exists and row["missing"]:
            db.execute("UPDATE videos SET missing=0 WHERE id=?", (row["id"],))
        elif not exists and not row["missing"]:
            db.execute("UPDATE videos SET missing=1 WHERE id=?", (row["id"],))

    todo = []   # (video_id, path, is_new)
    for path, (dir_id, p) in found.items():
        if checkpoint is not None:
            checkpoint()
        try:
            st = p.stat()
        except OSError:
            continue
        row = known.get(path)
        if row is not None and row["id"] in blocked:
            if minor_guard.release_video_if_changed(row["id"], st.st_size, st.st_mtime):
                continue
            db.execute("UPDATE videos SET missing=0 WHERE id=?", (row["id"],))
        if row is None:
            vid = db.execute(
                "INSERT INTO videos(path, directory_id, size, mtime) VALUES (?,?,?,?)",
                (path, dir_id, st.st_size, st.st_mtime))
            todo.append((vid, p, True))
        elif row["size"] != st.st_size or row["mtime"] != st.st_mtime:
            # content changed → drop indexed frames and re-probe
            with db.transaction():
                _clear_video_derived_rows(row["id"])
                db.execute("UPDATE videos SET size=?, mtime=?, directory_id=?, indexed_at=NULL, "
                           "play_status=NULL, play_path=NULL WHERE id=?",
                           (st.st_size, st.st_mtime, dir_id, row["id"]))
            for f in db.VIDEO_THUMB_DIR.glob(f"{row['id']}_*.jpg"):
                f.unlink(missing_ok=True)
            (db.TRANSCODE_DIR / f"{row['id']}.mp4").unlink(missing_ok=True)
            from . import face
            face.repair_people()
            todo.append((row["id"], p, False))
        elif row["play_status"] is None:
            todo.append((row["id"], p, False))     # never probed successfully

    if not todo:
        return
    progress["phase"] = "probing_videos"
    progress["videos_total"] = len(todo)
    progress["videos_done"] = 0
    progress_cb(progress)
    for vid, p, _is_new in todo:
        if checkpoint is not None:
            checkpoint()
        info = probe(str(p))
        if info is None:
            db.execute("UPDATE videos SET play_status='unsupported' WHERE id=?", (vid,))
            progress.setdefault("errors", []).append(f"probe failed: {p.name}")
        else:
            status = decide_play_status(info["container"], info["vcodec"], info["acodec"])
            db.execute(
                "UPDATE videos SET duration=?, vcodec=?, acodec=?, width=?, height=?, "
                "play_status=? WHERE id=?",
                (info["duration"], info["vcodec"], info["acodec"],
                 info["width"], info["height"], status, vid))
        progress["videos_done"] += 1
        if progress["videos_done"] % 5 == 0:
            progress_cb(progress)
    progress_cb(progress)


# ---------- Frame extraction ----------

def split_mjpeg(data: bytes) -> list[Image.Image]:
    """Split a concatenated MJPEG byte stream (from ffmpeg image2pipe) into
    PIL images by scanning for JPEG SOI markers; PIL reads exactly one image
    from each start offset, so we don't need to find the EOI ourselves."""
    imgs = []
    idx = 0
    marker = b"\xff\xd8\xff"
    while True:
        start = data.find(marker, idx)
        if start < 0:
            break
        nxt = data.find(marker, start + 3)
        chunk = data[start:] if nxt < 0 else data[start:nxt]
        try:
            im = Image.open(io.BytesIO(chunk))
            im.load()
            imgs.append(im.convert("RGB"))
        except Exception:
            pass
        if nxt < 0:
            break
        idx = nxt
    return imgs


# ---------- Whether to downscale during decode ----------
#
# Do not downscale (``max_side`` = 0 or None). ffmpeg always decodes at native
# resolution and ``-vf scale`` runs *after* decode, so removing it keeps decode
# cost identical while paying only for larger MJPEG encode/pipe/PIL decode.
#
# In return, every sampled frame behaves like a photo: each consumer scales to
# its own target size — pose 1024 (``pose.DETECT_MAX_SIDE``), exposure 640
# (``COVER_WORK_SIDE``), sharpness 256, and CLIP/DINO via their own processors.
#
# Memory cost (4K RGB is ~25 MB/frame) is bounded by ``_frames_in_flight`` and
# streaming in ``extract_segment``.


def _scale_args(max_side: int | None) -> list[str]:
    return ["-vf", f"scale='min({max_side},iw)':-2"] if max_side else []


def _scale_step(max_side: int | None) -> str:
    """Same scale filter fragment for appending after an existing filter."""
    return f",scale='min({max_side},iw)':-2" if max_side else ""


def extract_frame_at(path: str, ts: float, max_side: int | None) -> Image.Image:
    """Extract one frame for thumbnail repair without rebuilding the index."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           "-ss", f"{max(0.0, ts):.3f}", "-i", str(path), "-frames:v", "1", "-an",
           *_scale_args(max_side),
           "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, timeout=30, creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        reason = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(reason[-600:] or f"ffmpeg exited with code {proc.returncode}")
    imgs = split_mjpeg(proc.stdout or b"")
    if not imgs:
        raise RuntimeError(f"ffmpeg seek {ts:.3f}s returned no frame")
    return imgs[0]


def ensure_frame_thumbnail(video_id: int, requested_ts_ms: int, *, lease_owner=None) -> Path | None:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(video_id, owner=lease_owner):
        return _ensure_frame_thumbnail(video_id, requested_ts_ms)


def cached_frame_thumbnail(video_id: int, requested_ts_ms: int) -> Path | None:
    """The nearest indexed frame's JPEG if it is already on disk, else None.

    Never writes, so the caller only needs a *read* lease. That matters for
    the player: ``/api/video-file`` holds a read lease for as long as the
    video streams, and a write lease here would make every timeline preview
    wait for playback to stop. A miss falls back to ``ensure_frame_thumbnail``.
    """
    row = _nearest_thumb_frame(video_id, requested_ts_ms)
    if row is None:
        return None
    target = _frame_thumb_path(video_id, float(row["ts"]))
    return target if target.is_file() else None


def _nearest_thumb_frame(video_id: int, requested_ts_ms: int):
    primary = models.primary_model()
    rows = db.query(
        """SELECT v.path, vf.ts
             FROM videos v
             JOIN video_frames vf ON vf.video_id=v.id
            WHERE v.id=?
            ORDER BY ABS(vf.ts - ?), CASE WHEN vf.model=? THEN 0 ELSE 1 END
            LIMIT 1""",
        (video_id, requested_ts_ms / 1000.0, primary))
    return rows[0] if rows else None


def _frame_thumb_path(video_id: int, ts: float) -> Path:
    return db.VIDEO_THUMB_DIR / f"{video_id}_{round(ts * 1000)}.jpg"


def _ensure_frame_thumbnail(video_id: int, requested_ts_ms: int) -> Path | None:
    """Resolve to a real indexed frame and repair its cached JPEG if needed.

    Older search results rounded representative timestamps to centiseconds,
    while thumbnail filenames use milliseconds.  Resolving the nearest stored
    timestamp avoids false 404s and lets old databases recover deleted cache
    files without rebuilding all video embeddings.
    """
    # Deliberately not filtered on ``v.missing=0``: a video in the app's own
    # trash still needs a cover in the trash grid, exactly as a trashed photo
    # keeps serving its cached thumbnail. Missing only decides whether we may
    # *rebuild* — the ``source.is_file()`` check below refuses that on its own,
    # because the original is sitting in data/trash/ under a different name.
    row = _nearest_thumb_frame(video_id, requested_ts_ms)
    if row is None:
        return None

    actual_ts = float(row["ts"])
    target = _frame_thumb_path(video_id, actual_ts)
    if target.is_file():
        return target

    source = Path(row["path"])
    if not source.is_file():
        return None

    db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
    try:
        image = extract_frame_at(str(source), actual_ts, int(config()["frame_max_side"]))
        thumb_side = int(config()["thumb_max_side"])
        image.thumbnail((thumb_side, thumb_side))
        image.save(temp, "JPEG", quality=85)
        temp.replace(target)
        db.execute(
            "UPDATE video_frames SET thumb=1 WHERE video_id=? AND ts=?",
            (video_id, actual_ts))
        return target
    except Exception:
        return None
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


# ---------- Sharpness (motion blur on sampled frames) ----------

SHARPNESS_WORK_SIDE = 256
# Only switch to another timestamp on a clear sharpness win; timeline position matters.
SHARPNESS_PREFER_RATIO = 1.25


def frame_sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian — the cheap standard "is this frame in focus".

    Only ever meaningful **between frames of the same shot**. The number rises
    with resolution, sensor noise, and how much high-frequency texture the
    scene happens to contain, so no absolute threshold means "blurry" across a
    library: one that is sensible on a 4K action clip would throw away an
    entire soft-focus interview, and "blurred" is not the same as "wrong"
    (shallow depth of field is a choice). Nothing here discards a frame; the
    number is a tiebreak.

    Measured on a 256px grayscale copy — a sharp frame keeps its edges through
    the shrink, and the shrink is what makes this free (<1ms) beside a seek.
    """
    gray = img.convert("L")
    gray.thumbnail((SHARPNESS_WORK_SIDE, SHARPNESS_WORK_SIDE))
    a = np.asarray(gray, dtype=np.float32)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
           - 4.0 * a[1:-1, 1:-1])
    return float(lap.var())


def _clamped_int(key: str, default: int, low: int, high: int) -> int:
    try:
        n = int(config().get(key, default) or default)
    except (TypeError, ValueError):
        n = default
    return max(low, min(high, n))


def sharpness_burst() -> int:
    """Number of consecutive frames from which to keep the sharpest. 1 = off (default)."""
    return _clamped_int("sharpness_burst", 1, 1, 9)


# Memory budget for simultaneously decoded frames. At native resolution one
# 1080p frame is ~6 MB, 4K ~25 MB, 8K ~100 MB, so a fixed batch of 12 would
# use 1.2 GB on 8K. Bound concurrency by pixels instead of guessing a count.
FRAMES_IN_FLIGHT_BYTES = 192 * 1024 * 1024


def _frames_in_flight(frame_pixels: int | None) -> int:
    """Max frames held in memory at once (0/None = unknown size, use config default)."""
    ceiling = _clamped_int("seek_batch", 12, 1, 32)
    if not frame_pixels or frame_pixels <= 0:
        return ceiling
    return max(1, min(ceiling, FRAMES_IN_FLIGHT_BYTES // (frame_pixels * 3)))


def _pick_sharpest(ts: float, imgs: list[Image.Image],
                   step: float) -> tuple[float, Image.Image]:
    """Of one seek's burst, the sharpest frame and the time it really is at.

    ``step`` is 1/fps. When the frame rate could not be parsed it is 0 and the
    whole burst is labelled with the seek's own timestamp: the picked image is
    still the one that gets embedded, thumbnailed and pose-detected, so every
    axis keeps describing the same instant — only the timeline label can be off
    by under (burst-1)/fps of a second.
    """
    if len(imgs) <= 1:
        return ts, imgs[0]
    scores = [frame_sharpness(im) for im in imgs]
    k = max(range(len(imgs)), key=scores.__getitem__)
    return ts + k * step, imgs[k]


def _extract_segment_decode(path: str, start: float, end: float, cap: float,
                            max_side: int | None) -> list[tuple[float, Image.Image]]:
    """Sequential decode fallback for files where sparse seeking is unreliable."""
    dur = max(0.4, end - start)
    seek = start + 0.3
    if end - start < 0.6:                 # tiny segment: just one frame
        seek, dur, fps = start + 0.1, 0.4, 1.0
    else:
        fps = 1.0 / cap
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           "-ss", f"{seek:.3f}", "-i", str(path), "-t", f"{dur:.3f}",
           "-an", "-vf", f"fps={fps:.6f}{_scale_step(max_side)}",
           "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, timeout=120, creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        reason = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(reason[-800:] or f"ffmpeg exited with code {proc.returncode}")
    imgs = split_mjpeg(proc.stdout or b"")
    step = cap if fps < 1.0 or end - start >= 0.6 else 0.0
    return [(seek + k * step, img) for k, img in enumerate(imgs)]


def _sample_times(start: float, end: float, cap: float) -> list[float]:
    """Return the exact timestamps used by sparse extraction.

    Kept as a pure helper so the short-video minimum and the estimate shown in
    the UI can be regression-tested without invoking ffmpeg.
    """
    first = start + min(0.3, max(0.05, (end - start) / 4))
    sample_times = []
    t = first
    while t < end:
        sample_times.append(t)
        t += max(0.2, cap)
    if not sample_times:
        sample_times = [max(start, min(end, first))]
    return sample_times


ADAPTIVE_SAMPLER_VERSION = 1


def _probe_gray(img: Image.Image, max_side: int = 96) -> np.ndarray:
    """A tiny normalized luminance image used only by the cheap sampler."""
    width = max(16, int(max_side))
    height = max(9, round(width * 9 / 16))
    return np.asarray(img.convert("L").resize((width, height)), dtype=np.float32) / 255.0


def _probe_change(a: Image.Image, b: Image.Image, max_side: int = 96) -> dict[str, float]:
    """Codec-independent global, background-border and histogram changes."""
    x, y = _probe_gray(a, max_side), _probe_gray(b, max_side)
    delta = np.abs(x - y)
    h, w = delta.shape
    border_y = max(1, h // 4)
    border_x = max(1, w // 4)
    mask = np.ones((h, w), dtype=bool)
    mask[border_y:h - border_y, border_x:w - border_x] = False
    hist_x, _ = np.histogram(x, bins=32, range=(0.0, 1.0), density=False)
    hist_y, _ = np.histogram(y, bins=32, range=(0.0, 1.0), density=False)
    hist_x = hist_x.astype(np.float64) / max(1, x.size)
    hist_y = hist_y.astype(np.float64) / max(1, y.size)
    return {
        "global_mad": float(delta.mean()),
        "border_mad": float(delta[mask].mean()),
        "hist_distance": float(np.abs(hist_x - hist_y).sum() * 0.5),
    }


def _probe_changed(metrics: dict[str, float], cfg: dict) -> bool:
    """Use independent, inspectable gates rather than an opaque weighted sum."""
    return (
        metrics["global_mad"] >= float(cfg.get("adaptive_global_mad", 0.20))
        or metrics["border_mad"] >= float(cfg.get("adaptive_border_mad", 0.16))
        or metrics["hist_distance"] >= float(cfg.get("adaptive_hist_distance", 0.12))
    )


def _adaptive_selected_times(probes: list[tuple[float, Image.Image]], duration: float,
                             cap: float, cfg: dict) -> tuple[list[float], list[dict]]:
    """Choose expensive-frame timestamps from an already decoded probe grid."""
    if not probes:
        return [], []
    probes = sorted(probes, key=lambda item: item[0])
    selected: set[float] = {float(probes[0][0]), float(probes[-1][0])}
    changes: list[dict] = []
    for (ta, a), (tb, b) in zip(probes, probes[1:]):
        metrics = _probe_change(a, b, int(cfg.get("adaptive_probe_max_side", 96)))
        changed = _probe_changed(metrics, cfg)
        changes.append({"start": float(ta), "end": float(tb),
                        "changed": changed, **metrics})
        if changed:
            selected.update((float(ta), float(tb)))

    stable_gap = max(float(cap), float(cap) *
                     float(cfg.get("adaptive_stable_multiplier", 2.0)))
    last = min(selected)
    for ts, _ in probes[1:-1]:
        ts = float(ts)
        if ts in selected:
            last = ts
        elif ts - last >= stable_gap:
            selected.add(ts)
            last = ts

    anchor = float(cfg.get("short_anchor_sec", 12.0))
    floor = max(1, int(cfg.get("short_min_frames", 3)))
    if duration <= anchor and len(selected) < floor:
        for ts, _ in probes:
            selected.add(float(ts))
            if len(selected) >= floor:
                break

    max_per_hour = max(1, int(cfg.get("adaptive_max_selected_per_hour", 240)))
    limit = max(floor if duration <= anchor else 8,
                int(np.ceil(max(duration, 1.0) / 3600.0 * max_per_hour)))
    ordered = sorted(selected)
    if len(ordered) > limit:
        # Keep the strongest detected transitions first; only the remaining
        # budget is spread over stable anchors. A plain uniform truncation can
        # discard the exact moments the adaptive pass was introduced to find.
        priority: set[float] = {ordered[0], ordered[-1]}
        gates = {
            "global_mad": max(1e-6, float(cfg.get("adaptive_global_mad", 0.20))),
            "border_mad": max(1e-6, float(cfg.get("adaptive_border_mad", 0.16))),
            "hist_distance": max(1e-6, float(cfg.get("adaptive_hist_distance", 0.12))),
        }
        ranked = sorted(
            (row for row in changes if row["changed"]),
            key=lambda row: max(row[key] / gates[key] for key in gates),
            reverse=True)
        for row in ranked:
            for ts in (row["start"], row["end"]):
                if len(priority) < limit:
                    priority.add(float(ts))
            if len(priority) >= limit:
                break
        remaining = [ts for ts in ordered if ts not in priority]
        budget = limit - len(priority)
        if budget > 0 and remaining:
            idx = np.linspace(0, len(remaining) - 1,
                              num=min(budget, len(remaining)), dtype=int)
            priority.update(remaining[int(i)] for i in idx)
        ordered = sorted(priority)
    return ordered, changes


def _run_mjpeg(cmd: list[str], timeout: float, what: str) -> list[Image.Image]:
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout,
                          creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        reason = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"{what} failed: {reason[-600:] or f'exit code {proc.returncode}'}")
    return split_mjpeg(proc.stdout or b"")


def _seek_one(path: str, ts: float, burst: int, max_side: int) -> list[Image.Image]:
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           "-ss", f"{ts:.3f}", "-i", str(path), "-frames:v", str(burst), "-an",
           *_scale_args(max_side),
           "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"]
    return _run_mjpeg(cmd, 30, f"ffmpeg seek {ts:.2f}s")


def _seek_many(path: str, times: list[float], burst: int,
               max_side: int) -> list[list[Image.Image]] | None:
    """One ffmpeg process, one fast input seek per timestamp.

    Process creation, not decoding, is what sparse sampling actually costs: a
    100-frame video used to mean 100 spawns, and on Windows that alone is
    seconds. Each timestamp becomes its own ``-ss`` input, ``trim`` keeps that
    input's first ``burst`` frames, and ``concat`` glues them into a single
    MJPEG stream in input order. Seeking is still per input, so this changes
    the bookkeeping, not the decode work.

    Returns None — meaning "fall back to one process per timestamp" — whenever
    the stream does not carry exactly the expected frame count. A seek past the
    end of the file yields nothing, which would silently shift every later
    image onto the wrong timestamp; paying for the fallback is cheap next to an
    index full of frames labelled with times they are not at.
    """
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error"]
    for ts in times:
        cmd += ["-ss", f"{ts:.3f}", "-i", str(path)]
    chain = [f"[{k}:v]trim=end_frame={burst},setpts=PTS-STARTPTS[v{k}]"
             for k in range(len(times))]
    chain.append("".join(f"[v{k}]" for k in range(len(times)))
                 + f"concat=n={len(times)}:v=1:a=0"
                 + f"{_scale_step(max_side)}[out]")
    # -fps_mode passthrough is not optional: concat gives each trimmed input a
    # PTS of 0, and the default (CFR) then throws all but the first away as
    # duplicate timestamps. An ffmpeg too old to know the option fails the whole
    # command, which is simply the fallback below at the cost of one spawn.
    cmd += ["-filter_complex", ";".join(chain), "-map", "[out]", "-an",
            "-fps_mode", "passthrough", "-frames:v", str(len(times) * burst),
            "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "pipe:1"]
    try:
        imgs = _run_mjpeg(cmd, 30 + 5 * len(times),
                          f"ffmpeg batch seek {times[0]:.2f}-{times[-1]:.2f}s")
    except Exception:
        return None
    if len(imgs) != len(times) * burst:
        return None
    return [imgs[k * burst:(k + 1) * burst] for k in range(len(times))]


def _extract_times_sparse(path: str, times: list[float], max_side: int | None,
                          fps: float | None = None, in_flight: int | None = None,
                          *, burst: int | None = None):
    """Extract an explicit, ordered timestamp plan with the existing seek path."""
    actual_burst = sharpness_burst() if burst is None else max(1, int(burst))
    step = 1.0 / fps if (fps and fps > 0) else 0.0
    batch = in_flight or _clamped_int("seek_batch", 12, 1, 32)
    for chunk in util.in_batches(times, batch):
        groups = (_seek_many(path, chunk, actual_burst, max_side)
                  if len(chunk) > 1 else None)
        if groups is None:
            groups = []
            for ts in chunk:
                imgs = _seek_one(path, ts, actual_burst, max_side)
                if not imgs:
                    raise RuntimeError(f"ffmpeg seek {ts:.2f}s returned no frame")
                groups.append(imgs)
        for ts, imgs in zip(chunk, groups):
            yield _pick_sharpest(ts, imgs, step)


def _extract_segment_sparse(path: str, start: float, end: float, cap: float,
                            max_side: int | None, fps: float | None = None,
                            in_flight: int | None = None):
    """Fast keyframe seeks at the desired timestamps; avoids full-video decode.

    Generator rather than a list: at native resolution one segment can hold
    hundreds of MB, and callers process frames one by one. Batching still groups
    seeks per ffmpeg spawn (process startup dominates sparse-seek cost), with
    batch size bounded by the pixel budget.
    """
    sample_times = _sample_times(start, end, cap)
    yield from _extract_times_sparse(path, sample_times, max_side, fps, in_flight)


def adaptive_sampling_plan(path: str, duration: float, cap: float,
                           cfg: dict, *, in_flight: int | None = None,
                           checkpoint=None) -> tuple[list[float], dict]:
    """Decode tiny safety probes and return native-resolution timestamps.

    Changed intervals are bisected down to ``adaptive_min_interval_sec``.  The
    decoder works one breadth-first level at a time so all midpoints at that
    level share the existing batched-seek machinery instead of spawning one
    process per branch.
    """
    probe_gap = max(1.0, float(cfg.get("adaptive_probe_interval_sec", 15.0)))
    probe_side = max(32, int(cfg.get("adaptive_probe_max_side", 96)))
    probe_times = _sample_times(0.0, max(duration, 0.1), probe_gap)
    end_ts = max(0.05, duration - min(0.3, max(0.05, duration / 4)))
    if all(abs(t - end_ts) > 0.05 for t in probe_times):
        probe_times.append(end_ts)
    probe_times = sorted(set(round(max(0.0, min(duration, t)), 3)
                             for t in probe_times))
    probes = list(_extract_times_sparse(
        path, probe_times, probe_side, in_flight=in_flight, burst=1))
    probe_map = {round(float(ts), 3): img for ts, img in probes}
    min_gap = max(0.5, float(cfg.get("adaptive_min_interval_sec", 2.0)))
    max_per_hour = max(1, int(cfg.get("adaptive_max_selected_per_hour", 240)))
    max_probes = max(len(probe_map), int(np.ceil(
        max(duration, 1.0) / 3600.0 * max_per_hour * 4)))
    intervals = list(zip(sorted(probe_map), sorted(probe_map)[1:]))
    while intervals and len(probe_map) < max_probes:
        if checkpoint is not None:
            checkpoint()
        refine = []
        for left, right in intervals:
            metrics = _probe_change(probe_map[left], probe_map[right], probe_side)
            if right - left > min_gap and _probe_changed(metrics, cfg):
                refine.append((left, right))
        if not refine:
            break
        mids = sorted(set(round((left + right) / 2.0, 3)
                          for left, right in refine) - set(probe_map))
        mids = mids[:max(0, max_probes - len(probe_map))]
        if not mids:
            break
        decoded = list(_extract_times_sparse(
            path, mids, probe_side, in_flight=in_flight, burst=1))
        for ts, img in decoded:
            probe_map[round(float(ts), 3)] = img
        intervals = []
        for left, right in refine:
            mid = round((left + right) / 2.0, 3)
            if mid in probe_map:
                intervals.extend(((left, mid), (mid, right)))

    probes = sorted(probe_map.items())
    selected, changes = _adaptive_selected_times(probes, duration, cap, cfg)
    detail = {
        "sampler": "adaptive_probe",
        "sampler_version": ADAPTIVE_SAMPLER_VERSION,
        "probe_count": len(probes),
        "selected_count": len(selected),
        "probe_interval_sec": probe_gap,
        "min_interval_sec": min_gap,
        "stable_interval_sec": max(cap, cap * float(
            cfg.get("adaptive_stable_multiplier", 2.0))),
        "changed_intervals": sum(1 for row in changes if row["changed"]),
    }
    return selected, detail


def extract_segment(path: str, start: float, end: float, cap: float,
                    max_side: int | None, fps: float | None = None,
                    in_flight: int | None = None):
    """Yield sampled frames from one segment one at a time.

    Returns a generator, so ffmpeg errors surface when iterating. Callers
    stream frames to disk as they arrive, avoiding O(segment) memory at native
    resolution.
    """
    strategy = str(config().get("sampling_strategy", "sparse_seek"))
    if strategy == "sequential_decode":
        yield from _extract_segment_decode(path, start, end, cap, max_side)
        return
    # adaptive_probe normally supplies an explicit plan to the job.  Treat it
    # as sparse_seek here so a failed/empty planning pass has a universal
    # fallback instead of making the whole video unindexable.
    if strategy == "adaptive_probe":
        strategy = "sparse_seek"
    if strategy != "sparse_seek":
        raise ValueError(f"unknown sampling_strategy: {strategy}")
    yield from _extract_segment_sparse(path, start, end, cap, max_side, fps, in_flight)


def _in_batches(items, size: int):
    """Group yielded items into small batches for efficient embedding under a memory cap."""
    group = []
    for item in items:
        group.append(item)
        if len(group) >= size:
            yield group
            group = []
    if group:
        yield group


def _segments(path: str, duration: float) -> list[tuple[float, float]]:
    """Uniform sampling: one segment spanning the whole video, split by the caller
    into chunks of at most ``segment_chunk_sec``. (pyscenedetect was removed.)"""
    return [(0.0, duration if duration and duration > 0 else 1.0)]


# ---------- Indexing job ----------

class _VideoBlocked(Exception):
    """Minor guard triggered (app/minor_guard.py): block the entire video."""

    def __init__(self, ts: float, score: float):
        super().__init__(f"minor guard at {ts:.1f}s")
        self.ts, self.score = ts, score


def run_video_index_job(context: jobs.JobContext) -> None:
    from .infrastructure.resources import artifact_leases
    try:
        with artifact_leases.write(int(context.payload["video_id"]),
                                   checkpoint=context.checkpoint) as lease:
            _run_video_index_job(context, lease_owner=lease.owner)
    finally:
        minor_guard.release()


def _run_video_index_job(context: jobs.JobContext, lease_owner=None) -> None:
    """Index one video: sample -> embed frames (primary) -> dedup -> save frames + thumbnails.

    Idempotent via unique (video_id, ts, model) + INSERT OR REPLACE; preset
    changes clear old frames first; resume skips already-covered segments;
    cancellation is checked between segments."""
    from .search import invalidate_video_cache

    context.checkpoint()
    payload = context.payload
    progress_cb = context.report_progress
    vid = int(payload["video_id"])
    rows = db.query("SELECT * FROM videos WHERE id=?", (vid,))
    if not rows:
        return
    video = rows[0]
    path = video["path"]
    primary = str(payload.get("model") or models.primary_model())
    fingerprint = artifacts.source_fingerprint(video["size"], video["mtime"])
    artifacts.running("video", vid, "frames", model=primary,
                      fingerprint=fingerprint, progress=0.0)
    if not Path(path).is_file():
        artifacts.failed("video", vid, "frames", tr("影片檔不存在"), model=primary,
                         fingerprint=fingerprint)
        raise RuntimeError(tr("影片檔不存在:{path}", path=path))

    cfg = config()
    preset = str(payload.get("preset") or video["preset"] or default_preset())
    pp = preset_params(preset)
    dedup = float(pp["dedup_cosine"])
    max_side = int(cfg["frame_max_side"])
    thumb_side = int(cfg["thumb_max_side"])
    chunk_sec = float(cfg["segment_chunk_sec"])
    # Only needed to turn "the 3rd frame of the burst" into a real timestamp,
    # so the extra probe is paid for only when the burst is actually switched
    # on. `videos` has no fps column and this is the only thing that wants one.
    fps = None
    info = None
    if sharpness_burst() > 1 or not max_side:
        # Also probe at native resolution so the pixel-budget concurrency cap
        # knows frame dimensions (``videos`` has no fps column).
        info = probe(str(path))
        fps = (info or {}).get("fps")
    frame_pixels = ((info or {}).get("width") or 0) * ((info or {}).get("height") or 0)
    in_flight = _frames_in_flight(frame_pixels)
    duration = video["duration"]
    if not duration or duration <= 0:
        info = probe(path)
        duration = (info or {}).get("duration") or 0.0
    cap = effective_cap_sec(duration, pp)

    # Preset changed -> sampling grid differs; clear old frames first (else resume).
    if video["preset"] and video["preset"] != preset:
        with db.transaction():
            # Sampling grid changed completely; old frame axis vectors no longer align.
            _clear_video_derived_rows(vid)
        for f in db.VIDEO_THUMB_DIR.glob(f"{vid}_*.jpg"):
            f.unlink(missing_ok=True)
        from . import face
        face.repair_people()
    # ``_sample_times`` already creates three timestamps for a short video,
    # but the visual de-duplication below used to collapse a static clip back
    # down to one searchable frame.  The short-video promise is about the
    # *stored/searchable* frames, so preserve the first few samples before
    # applying de-duplication.
    short_frame_floor = (
        max(1, int(cfg.get("short_min_frames", 3)))
        if duration and duration <= float(cfg.get("short_anchor_sec", 12.0))
        else 0
    )
    # Reference-only frames (reference_frames) do not count toward sampling progress.
    existing_count = db.query(
        "SELECT COUNT(*) c FROM video_frames f WHERE video_id=? AND model=? "
        f"AND {db.not_reference_frame('f')}", (vid, primary))[0]["c"]
    max_ts_row = db.query(
        "SELECT MAX(ts) m FROM video_frames f WHERE video_id=? AND model=? "
        f"AND {db.not_reference_frame('f')}", (vid, primary))
    resume_ts = max_ts_row[0]["m"] if max_ts_row and max_ts_row[0]["m"] is not None else None

    segs = _segments(path, duration)
    # Split long segments into <= chunk_sec chunks for cancellation and progress updates.
    work: list[tuple[float, float]] = []
    for s, e in segs:
        if e - s <= chunk_sec:
            work.append((s, e))
        else:
            t = s
            while t < e:
                work.append((t, min(e, t + chunk_sec)))
                t += chunk_sec

    progress = {"phase": "loading_model", "step": 1, "steps_total": 3,
                "segments_total": len(work), "segments_done": 0,
                "frames_kept": 0, "model": primary,
                "sampling_strategy": cfg.get("sampling_strategy", "sparse_seek"),
                "name": Path(path).name, "errors": []}
    progress_cb(progress)
    sampling_plan: list[float] | None = None
    sampling_detail = {"sampler": cfg.get("sampling_strategy", "sparse_seek")}
    if cfg.get("sampling_strategy") == "adaptive_probe":
        progress["phase"] = "planning"
        progress_cb(progress)
        try:
            sampling_plan, sampling_detail = adaptive_sampling_plan(
                path, float(duration), cap, cfg, in_flight=in_flight,
                checkpoint=context.checkpoint)
            progress["probe_count"] = sampling_detail["probe_count"]
            progress["planned_frames"] = sampling_detail["selected_count"]
            if not sampling_plan:
                raise RuntimeError("adaptive probe produced an empty plan")
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            invalidate_video_cache()
            raise
        except Exception as exc:
            sampling_plan = None
            sampling_detail = {
                "sampler": "sparse_seek",
                "adaptive_fallback": str(exc),
            }
            progress["errors"].append(
                f"adaptive probe failed; using sparse seek: {exc}")
        progress["phase"] = "loading_model"
        progress_cb(progress)
    try:
        def model_progress(info: dict) -> None:
            progress["download"] = info
            progress_cb(progress)

        models.load_with_progress(primary, model_progress)
        # Minor-guard screening is mandatory: abort indexing if its models fail to load.
        minor_guard.prepare(model_progress)
    except Exception as exc:
        reason = tr("模型 {model} 載入失敗: {err}", model=primary, err=exc)
        progress["phase"] = "failed"
        progress["errors"].append(reason)
        progress["last_error"] = reason
        artifacts.failed("video", vid, "frames", reason, model=primary,
                         fingerprint=fingerprint)
        progress_cb(progress)
        raise RuntimeError(reason) from exc
    # Load DINOv2 up front for the same decoded frames. A DINOv2 failure must
    # not fail the whole video index; unscanned axes remain pending for backfill.
    dino_model = visual_model.active_key()
    if dino_model:
        try:
            visual_model.load_with_progress(
                lambda info: (progress.__setitem__("download", info),
                              progress_cb(progress)), key=dino_model)
        except Exception as exc:
            progress["errors"].append(tr("visual(DINOv2) 載入失敗,先跳過視覺軸: {err}", err=exc))
            dino_model = None
    from . import regions
    frame_axes = list(regions.VIDEO_FRAME_AXES)
    if not dino_model:
        frame_axes = [a for a in frame_axes if a in regions.MODEL_FREE_AXES]
    progress.pop("download", None)
    progress["phase"] = "sampling"
    progress["step"] = 2
    db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)   # survive thumb-dir cleanup
    progress_cb(progress)

    # Dedup reference = vector of the last kept frame (local temporal deduplication).
    last_kept: np.ndarray | None = None
    kept_count = int(existing_count)
    for (s, e) in work:
        try:
            context.checkpoint()
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            invalidate_video_cache()
            raise
        if resume_ts is not None and e <= resume_ts + 1e-6:
            progress["segments_done"] += 1
            continue
        try:
            # Stream frames instead of buffering a whole segment (at native 4K,
            # one frame is ~25 MB). Keep only a single ``pending`` entry because
            # sharpness replacement only ever swaps the previous kept frame,
            # reducing memory from O(segment) to O(1).
            floor_ok = kept_count >= short_frame_floor
            pending: tuple[float, Image.Image, np.ndarray, float] | None = None

            def _write(entry) -> None:
                """Persist one kept frame: thumbnail, vector row, pose, and visual axes."""
                nonlocal kept_count
                ts, img, v, sharp = entry
                thumb = img.copy()
                thumb.thumbnail((thumb_side, thumb_side))
                thumb.save(db.VIDEO_THUMB_DIR / f"{vid}_{round(ts * 1000)}.jpg",
                           "JPEG", quality=85)
                db.execute(
                    "INSERT OR REPLACE INTO video_frames"
                    "(video_id, ts, model, vector, thumb, sharpness) "
                    "VALUES (?,?,?,?,1,?)", (vid, ts, primary, v.tobytes(), sharp))
                progress["frames_kept"] += 1
                kept_count += 1
                from . import pose, regions
                try:
                    progress["poses_found"] = progress.get("poses_found", 0) \
                        + pose.index_video_frame(vid, ts, img)
                except Exception as pose_exc:
                    progress["errors"].append(f"{ts:.1f}s pose: {pose_exc}")
                try:
                    # Scene, exposure, and DINO overall vectors only need this
                    # decoded frame plus detected poses, so run after pose.
                    # Backfills re-decode at the same max_side rather than
                    # reading thumbnails so both paths share one vector space.
                    regions.index_video_frame_axes(
                        vid, ts, img, dino_model, axes=tuple(frame_axes))
                except Exception as axis_exc:
                    progress["errors"].append(f"{ts:.1f}s axes: {axis_exc}")

            if sampling_plan is None:
                extracted = extract_segment(path, s, e, cap, max_side, fps, in_flight)
            else:
                planned = [ts for ts in sampling_plan
                           if s <= ts < e
                           and (resume_ts is None or ts > resume_ts + 1e-6)]
                extracted = _extract_times_sparse(
                    path, planned, max_side, fps, in_flight)
            for group in _in_batches(extracted, in_flight):
                context.checkpoint()
                vecs = models.embed_images(primary, [img for _, img in group])
                hit = minor_guard.screen_video(primary, vid, path, [ts for ts, _ in group],
                                               vecs, frames=dict(group))
                if hit is not None:
                    raise _VideoBlocked(*hit)
                for (ts, img), v in zip(group, vecs):
                    v = v.astype(np.float32)
                    sharp = frame_sharpness(img)
                    if (floor_ok and last_kept is not None
                            and float(v @ last_kept) > dedup):
                        # Near-duplicate of the frame kept last. Dropping the
                        # newcomer is right *unless* the one we kept is the
                        # blurred one: motion blur is precisely what makes two
                        # frames of the same moment differ, so the rule used to
                        # let a smeared frame stand for a still shot. Swap only
                        # on a clear win — a marginal one is not worth moving
                        # the hit to a different point on the timeline. Only
                        # while it is still pending: once written it has a
                        # thumbnail, a pose and its axes on disk.
                        if (pending is not None
                                and sharp > pending[3] * SHARPNESS_PREFER_RATIO):
                            pending = (ts, img, v, sharp)
                            last_kept = v
                        continue
                    last_kept = v
                    if pending is not None:
                        _write(pending)
                    pending = (ts, img, v, sharp)
            if pending is not None:
                _write(pending)
        except _VideoBlocked as blocked:
            minor_guard.block_video(vid, blocked.ts, blocked.score, primary,
                                    lease_owner=lease_owner)
            invalidate_video_cache()
            progress["phase"] = "blocked"
            progress["step"] = 3
            progress_cb(progress)
            return
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            invalidate_video_cache()
            raise
        except Exception as exc:
            reason = f"{s:.0f}-{e:.0f}s: {exc}"
            progress["errors"].append(reason)
            progress["last_error"] = reason
        progress["segments_done"] += 1
        artifacts.running(
            "video", vid, "frames", model=primary, fingerprint=fingerprint,
            progress=progress["segments_done"] / max(1, progress["segments_total"]),
            detail={"frames_kept": progress["frames_kept"],
                    "errors": len(progress["errors"])})
        progress_cb(progress)

    current_count = db.query(
        "SELECT COUNT(*) c FROM video_frames WHERE video_id=? AND model=?",
        (vid, primary))[0]["c"]
    if current_count == 0:
        reason = progress.get("last_error") or tr("抽樣完成但沒有產生任何可搜尋影格")
        artifacts.failed("video", vid, "frames", reason, model=primary,
                         fingerprint=fingerprint,
                         detail={"errors": progress["errors"][-10:]})
        progress["phase"] = "failed"
        progress["step"] = 3
        progress_cb(progress)
        raise RuntimeError(reason)
    db.execute("UPDATE videos SET indexed_at=?, preset=? WHERE id=?", (db.now(), preset, vid))
    # All frames sampled in this run were screened; sweeps only check newer rows.
    minor_guard.mark_video_checked(vid, primary, db.query(
        "SELECT MAX(rowid) m FROM video_frames WHERE video_id=? AND model=?",
        (vid, primary))[0]["m"] or 0)
    artifacts.ready(
        "video", vid, "frames", model=primary, fingerprint=fingerprint,
        detail={"frame_count": current_count,
                "warnings": progress["errors"][-10:], "preset": preset,
                "sampling": sampling_detail})
    invalidate_video_cache()
    from . import chapters
    try:
        # Free layer: pure post-processing over the frames just stored, so it
        # rides along with the index instead of needing its own pass.
        progress["chapters"] = chapters.build(vid, primary, lease_owner=lease_owner)
    except Exception as exc:
        progress["errors"].append(f"chapters: {exc}")
    from . import face
    face.repair_people()
    progress["phase"] = "done"
    progress["step"] = 3
    progress["searchable_frames"] = current_count
    progress_cb(progress)
    from . import collection_recommender
    collection_recommender.reconcile_all(force=True)

    # H.264-in-wrong-container → remux is cheap & lossless, do it automatically.
    if video["play_status"] == "remux" and not jobs.has_active_for("video_remux", "video_id", vid):
        jobs.enqueue("video_remux", {"video_id": vid})
    from . import face
    if face.is_enabled() and not jobs.has_active("face_index"):
        jobs.enqueue("face_index")
    # Run OCR on newly sampled frames (matching indexer post-scan behavior).
    from . import ocr_index
    ocr_index.enqueue_if_auto()
    # Re-indexing clears moment-synced frames; restore them (no-op if none exist).
    from . import moment_sync
    moment_sync.schedule_if_needed()


def start_index(video_id: int, preset: str | None = None) -> int | None:
    if jobs.has_active_for("video_index", "video_id", video_id):
        return None
    return jobs.enqueue("video_index", {
        "video_id": video_id, "preset": preset, "model": models.primary_model()})


# ---------- Remux / transcoding ----------

def _atomic_ffmpeg(cmd_tail: list[str], out: Path, context: jobs.JobContext,
                   duration: float | None) -> bool:
    """Run ffmpeg writing to out.part and atomically rename it on success.

    stderr is drained by a separate thread so a process that is quiet (or
    produces a full pipe without a complete line) cannot prevent the worker
    from observing cancellation/shutdown.  The worker owns the lifecycle:
    interruption or callback failure kills the child, waits for it, closes
    stderr, joins the drainer, and only then removes the partial output.
    """
    # Check before creating a child so queued shutdown/cancel never starts an
    # ffmpeg process.  The polling loop repeats the check because ffmpeg may
    # be quiet for the entire duration of a long encode.
    context.checkpoint()
    out.parent.mkdir(parents=True, exist_ok=True)   # data/transcodes may not exist yet
    part = out.with_suffix(out.suffix + ".part")
    # -f mp4 is REQUIRED: ffmpeg can't infer the container from a ".mp4.part"
    # extension and aborts with "Unable to choose an output format" otherwise.
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-stats",
           "-y", *cmd_tail, "-movflags", "+faststart", "-f", "mp4", str(part)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace",
                            creationflags=_NO_WINDOW)
    time_re = re.compile(r"time=(\d+):(\d+):(\d+\.?\d*)")
    lines: Queue[str] = Queue()
    reader_done = threading.Event()
    reader_errors: list[BaseException] = []

    def drain_stderr() -> None:
        try:
            stream = proc.stderr
            if stream is not None:
                for line in stream:
                    lines.put(line)
        except BaseException as exc:
            # The process/pipe can be closed by the owner during cleanup.  A
            # reader error must not hide the handler exception that triggered
            # that cleanup, but it is still surfaced for a normal run.
            reader_errors.append(exc)
        finally:
            reader_done.set()

    reader = threading.Thread(target=drain_stderr, name="ffmpeg-stderr",
                               daemon=True)
    reader_started = False
    interrupted: BaseException | None = None
    handler_error: BaseException | None = None
    try:
        reader.start()
        reader_started = True
        while True:
            try:
                context.checkpoint()
            except BaseException as exc:
                interrupted = exc
                break
            try:
                # Polling the queue keeps stop/cancel responsive even while
                # ffmpeg is running silently and its pipe has no complete
                # line yet.
                line = lines.get(timeout=0.05)
            except Empty:
                # A closed stderr stream does not prove that ffmpeg exited.
                # Keep polling a live child so shutdown/cancel can still kill
                # it; only leave the loop once both sides have finished.
                if reader_done.is_set():
                    # A failed drainer can leave a live child blocked on a
                    # full stderr pipe. Surface that failure now so cleanup
                    # kills/waits for the child instead of waiting forever.
                    if reader_errors:
                        handler_error = reader_errors[0]
                        break
                    if proc.poll() is not None:
                        break
                continue
            tm = time_re.search(line)
            if tm and duration:
                done = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + float(tm.group(3))
                context.report_progress({"seconds_done": round(done, 1),
                                          "seconds_total": round(duration, 1),
                                          "pct": min(99, int(done / duration * 100))})
    except BaseException as exc:
        handler_error = exc

    cleanup_error: BaseException | None = None
    try:
        # On Windows the child may still hold the .part file until wait() and
        # stderr close complete.  Kill first for all interrupted/error paths;
        # a normal exit simply makes wait() an inexpensive confirmation.
        if (interrupted is not None or handler_error is not None) and proc.poll() is None:
            proc.kill()
        proc.wait()
    except BaseException as exc:
        cleanup_error = exc
    finally:
        stream = proc.stderr
        if stream is not None:
            try:
                stream.close()
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        # Closing the pipe after wait lets a blocked reader observe EOF.  The
        # join is intentional: no orphaned stderr thread may outlive the job.
        # A custom/thread-start seam can raise after creating the OS thread;
        # inspect ident as well so that partial starts still get joined. An
        # unstarted Thread has ident=None and must not be joined.
        if reader_started or reader.ident is not None:
            reader.join()

    if handler_error is not None:
        part.unlink(missing_ok=True)
        raise handler_error
    if interrupted is not None:
        part.unlink(missing_ok=True)
        raise interrupted
    if cleanup_error is not None:
        part.unlink(missing_ok=True)
        raise cleanup_error
    if reader_errors:
        part.unlink(missing_ok=True)
        raise reader_errors[0]
    if proc.returncode == 0 and part.is_file() and part.stat().st_size > 0:
        part.replace(out)
        return True
    part.unlink(missing_ok=True)
    return False


def run_remux_job(context: jobs.JobContext) -> None:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(int(context.payload["video_id"]),
                               checkpoint=context.checkpoint) as lease:
        _run_remux_job(context)


def _run_remux_job(context: jobs.JobContext) -> None:
    from .search import invalidate_video_cache
    context.checkpoint()
    vid = int(context.payload["video_id"])
    rows = db.query("SELECT * FROM videos WHERE id=?", (vid,))
    if not rows:
        return
    video = rows[0]
    out = db.TRANSCODE_DIR / f"{vid}.mp4"
    audio_args = (["-c:a", "copy"] if video["acodec"] in BROWSER_AUDIO_CODECS
                  else ["-c:a", "aac", "-b:a", "128k"])
    ok = _atomic_ffmpeg(
        ["-i", video["path"], "-c:v", "copy", *audio_args], out, context,
        video["duration"])
    if ok:
        db.execute("UPDATE videos SET play_status='ready', play_path=? WHERE id=?",
                   (str(out), vid))
    else:
        # A false result is a genuine ffmpeg failure.  A cancellation or
        # shutdown racing with that result must retain its typed lifecycle
        # outcome before we mutate the source status.
        context.checkpoint()
        # remux (container swap) didn't work → only a full re-encode can help.
        db.execute("UPDATE videos SET play_status='transcode' WHERE id=?", (vid,))
        raise RuntimeError(tr("remux 失敗(換殼不成),此檔需重新編碼才能播放"))
    invalidate_video_cache()


def run_transcode_job(context: jobs.JobContext) -> None:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(int(context.payload["video_id"]),
                               checkpoint=context.checkpoint) as lease:
        _run_transcode_job(context)


def _run_transcode_job(context: jobs.JobContext) -> None:
    from .search import invalidate_video_cache
    context.checkpoint()
    vid = int(context.payload["video_id"])
    rows = db.query("SELECT * FROM videos WHERE id=?", (vid,))
    if not rows:
        return
    video = rows[0]
    out = db.TRANSCODE_DIR / f"{vid}.mp4"
    encoder = "h264_nvenc" if _has_nvenc() else "libx264"
    context.report_progress({"phase": "transcoding", "encoder": encoder, "pct": 0,
                             "seconds_done": 0, "seconds_total": video["duration"]})
    if encoder == "h264_nvenc":
        video_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"]
    else:
        video_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    common = ["-i", video["path"], *video_args, "-c:a", "aac", "-b:a", "128k",
              "-vf", "scale='min(1920,iw)':-2"]
    ok = _atomic_ffmpeg(common, out, context, video["duration"])
    # Some drivers advertise NVENC but reject the first real encode. Retry on
    # CPU so a capability probe never turns into a dead end for the user.
    if not ok and encoder == "h264_nvenc":
        # Check immediately before the retry. A shutdown/cancel during the
        # failed NVENC attempt must not launch a second ffmpeg child.
        context.checkpoint()
        context.report_progress({"phase": "nvenc_failed_cpu_fallback", "encoder": "libx264",
                                 "pct": 0, "seconds_done": 0,
                                 "seconds_total": video["duration"]})
        context.checkpoint()
        ok = _atomic_ffmpeg(
            ["-i", video["path"], "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "23", "-c:a", "aac", "-b:a", "128k",
             "-vf", "scale='min(1920,iw)':-2"],
            out, context, video["duration"])
    if ok:
        db.execute("UPDATE videos SET play_status='ready', play_path=? WHERE id=?",
                   (str(out), vid))
        invalidate_video_cache()
    else:
        context.checkpoint()
        raise RuntimeError(tr("轉檔失敗"))


# ---------- Derived data cleanup ----------

def purge_video_derived(video_id: int | None = None, *, lease_owner=None) -> None:
    from . import pose
    from .infrastructure.resources import artifact_leases
    from .search import invalidate_video_cache
    with artifact_leases.write(video_id, owner=lease_owner):
        try:
            _purge_video_derived(video_id)
        finally:
            # DB deletion can succeed before a file unlink fails.  Cached pose
            # and region matrices must not outlive either partial or full purge.
            invalidate_video_cache()
            pose.invalidate_cache()


def _clear_video_derived_rows(video_id: int | None) -> None:
    """Clear all DB rows derived from video sampling/indexing inside an open transaction."""
    from . import nudenet_index, regions

    # Must run BEFORE deleting video_pose_instances: person-scoped axis
    # vectors are looked up by instance ID, so deleting instances first
    # would orphan them forever.
    regions.forget_video(video_id)
    if video_id is None:
        db.execute(
            "DELETE FROM nudenet_persons WHERE scope=?",
            (nudenet_index.SCOPE_FRAME,),
        )
        db.execute(
            "DELETE FROM nudenet_scenes WHERE scope=?",
            (nudenet_index.SCENE_FRAME,),
        )
        db.execute("DELETE FROM ocr_frame_texts")
        db.execute("DELETE FROM video_shots")
        db.execute("DELETE FROM reference_frames")
        db.execute("DELETE FROM video_faces")
        db.execute("DELETE FROM video_face_scans")
        db.execute("DELETE FROM video_pose_instances")
        db.execute("DELETE FROM video_pose_scans")
        db.execute("DELETE FROM video_frames")
        db.execute("DELETE FROM artifact_status WHERE entity_type='video'")
    else:
        vid = int(video_id)
        db.execute(
            "DELETE FROM nudenet_persons WHERE scope=? AND media_id=?",
            (nudenet_index.SCOPE_FRAME, vid),
        )
        db.execute(
            "DELETE FROM nudenet_scenes WHERE scope=? AND media_id=?",
            (nudenet_index.SCENE_FRAME, vid),
        )
        db.execute("DELETE FROM ocr_frame_texts WHERE video_id=?", (vid,))
        db.execute("DELETE FROM video_shots WHERE video_id=?", (vid,))
        db.execute("DELETE FROM reference_frames WHERE video_id=?", (vid,))
        db.execute("DELETE FROM video_faces WHERE video_id=?", (vid,))
        db.execute("DELETE FROM video_face_scans WHERE video_id=?", (vid,))
        db.execute("DELETE FROM video_pose_instances WHERE video_id=?", (vid,))
        db.execute("DELETE FROM video_pose_scans WHERE video_id=?", (vid,))
        db.execute("DELETE FROM video_frames WHERE video_id=?", (vid,))
        db.execute(
            "DELETE FROM artifact_status WHERE entity_type='video' AND entity_id=?",
            (vid,),
        )


def _purge_video_derived(video_id: int | None = None) -> None:
    """Delete video frames, frame thumbnails, and transcodes (never touch originals). ``video_id=None`` clears all."""
    if video_id is None:
        with db.transaction():
            _clear_video_derived_rows(None)
            db.execute("UPDATE videos SET indexed_at=NULL, preset=NULL, "
                       "play_path=NULL, play_status=CASE WHEN play_status='ready' "
                       "THEN NULL ELSE play_status END")
        for f in db.VIDEO_THUMB_DIR.glob("*.jpg"):
            f.unlink(missing_ok=True)
        for f in db.TRANSCODE_DIR.glob("*.mp4"):
            f.unlink(missing_ok=True)
    else:
        with db.transaction():
            _clear_video_derived_rows(video_id)
            db.execute("UPDATE videos SET indexed_at=NULL, preset=NULL, play_path=NULL, "
                       "play_status=CASE WHEN play_status='ready' THEN NULL ELSE play_status END "
                       "WHERE id=?", (video_id,))
        for f in db.VIDEO_THUMB_DIR.glob(f"{video_id}_*.jpg"):
            f.unlink(missing_ok=True)
        (db.TRANSCODE_DIR / f"{video_id}.mp4").unlink(missing_ok=True)
    from . import face
    face.repair_people()


# ---------- Video listing (API) ----------

def _duration_estimate(duration: float | None) -> dict:
    """Pre-index frame count estimate from the same ``effective_cap_sec`` curve
    used during sampling (upper bound before deduplication)."""
    if not duration or duration <= 0:
        return {}
    return {name: estimated_frame_count(duration, pp)
            for name, pp in config()["presets"].items()}


def _latest_jobs_by_video() -> dict[int, dict]:
    """Latest video_index/remux/transcode job per video_id (any state), so the
    UI can show live progress for indexing AND for building a playable version."""
    import json as _json
    latest: dict[int, dict] = {}
    for r in db.query(
            "SELECT * FROM jobs WHERE kind IN "
            "('video_index','video_remux','video_transcode') ORDER BY id DESC"):
        vid = _json.loads(r["payload"] or "{}").get("video_id")
        if vid is not None and vid not in latest:
            latest[vid] = jobs.runner()._serialize(r)
    return latest


def list_videos() -> list[dict]:
    out = []
    jobs_by_video = _latest_jobs_by_video()
    primary = models.primary_model()
    for v in db.query("SELECT * FROM videos WHERE missing=0 ORDER BY path"):
        frame_rows = db.query(
            "SELECT model, COUNT(*) n FROM video_frames WHERE video_id=? GROUP BY model",
            (v["id"],))
        frames_by_model = {r["model"]: r["n"] for r in frame_rows}
        n_frames = int(frames_by_model.get(primary, 0))
        # Each instant also has a derived DINOv2 row for the overall visual
        # space; exclude it so videos do not falsely report "N frames belonging
        # to another search model".
        n_frames_all = int(sum(
            n for key, n in frames_by_model.items()
            if not key.startswith("dinov2-")))
        n_labeled = db.query(
            "SELECT COUNT(DISTINCT ts) n FROM frame_labels WHERE video_id=?", (v["id"],))[0]["n"]
        n_pose_frames = db.query(
            "SELECT COUNT(*) n FROM video_pose_scans WHERE video_id=?", (v["id"],))[0]["n"]
        active_job = jobs_by_video.get(v["id"])
        artifact_rows = db.query(
            """SELECT state, error, detail, updated_at FROM artifact_status
               WHERE entity_type='video' AND entity_id=? AND artifact='frames' AND model=?""",
            (v["id"], primary))
        artifact = dict(artifact_rows[0]) if artifact_rows else None
        search_issue = None
        if n_frames == 0 and n_frames_all > 0:
            search_issue = tr(
                "已有 {n} 個取樣幀，但屬於其他模型；目前搜尋模型是 {model}，請重新索引。",
                n=n_frames_all, model=primary)
        elif v["indexed_at"] and n_frames == 0:
            search_issue = tr("顯示曾索引完成，但目前模型沒有可搜尋影格；請重新索引。")
        elif artifact and artifact["state"] == "failed":
            search_issue = artifact["error"] or tr("影片索引失敗")
        out.append({
            "id": v["id"], "path": v["path"],
            "name": util.basename(v["path"]),
            "duration": v["duration"], "vcodec": v["vcodec"], "acodec": v["acodec"],
            "width": v["width"], "height": v["height"],
            "preset": v["preset"], "indexed_at": v["indexed_at"],
            "play_status": v["play_status"], "frame_count": n_frames,
            "all_frame_count": n_frames_all,
            "frame_models": frames_by_model,
            "search_model": primary,
            "searchable": n_frames > 0,
            "search_issue": search_issue,
            "artifact": artifact,
            "labeled_frames": n_labeled,
            "pose_frames": n_pose_frames,
            "est_frames": _duration_estimate(v["duration"]),
            "job": active_job,
        })
    return out


def list_frames_summary(video_id: int, around: float | None = None,
                        start: float | None = None, end: float | None = None,
                        limit: int = 20) -> list[dict] | None:
    if not db.query("SELECT 1 FROM videos WHERE id=?", (video_id,)):
        return None
    primary = models.primary_model()
    where = ["video_id=?", "model=?", db.not_reference_frame("f")]
    params: list = [video_id, primary]
    if start is not None:
        where.append("ts>=?")
        params.append(float(start))
    if end is not None:
        where.append("ts<=?")
        params.append(float(end))
    ts_list = [r["ts"] for r in db.query(
        "SELECT ts FROM video_frames f WHERE " + " AND ".join(where) + " ORDER BY ts",
        tuple(params))]
    limit = max(1, min(limit, 1000))
    if around is not None:
        ts_list.sort(key=lambda t: abs(t - around))
        ts_list = ts_list[:limit]
        ts_list.sort()
    elif len(ts_list) > limit and limit > 1:
        indices = [round(i * (len(ts_list) - 1) / (limit - 1))
                   for i in range(limit)]
        ts_list = [ts_list[i] for i in indices]
    else:
        ts_list = ts_list[:limit]
    pose_counts = {r["ts"]: r["n"] for r in db.query(
        "SELECT ts, COUNT(*) n FROM video_pose_instances WHERE video_id=? GROUP BY ts",
        (video_id,))}
    scanned_pose_ts = {r["ts"] for r in db.query(
        "SELECT ts FROM video_pose_scans WHERE video_id=?", (video_id,))}
    labels_by_ts: dict[float, dict[int, int]] = {}
    for r in db.query("SELECT ts, tag_id, value FROM frame_labels WHERE video_id=?", (video_id,)):
        labels_by_ts.setdefault(r["ts"], {})[r["tag_id"]] = r["value"]
    return [{
        "ts": ts,
        "thumb_url": f"/api/video-thumb/{video_id}/{round(ts * 1000)}",
        "labels": labels_by_ts.get(ts, {}),
        "pose_count": int(pose_counts.get(ts, 0)),
        "pose_scanned": ts in scanned_pose_ts,
    } for ts in ts_list]
