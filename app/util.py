"""Shared backend utilities: numeric/vector math, ONNX/HF helpers, DB batching,
media card hydration, and resumable job skeletons."""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_log = logging.getLogger(__name__)
_UNSET = object()

_CFG_LOCK = threading.Lock()
_CFG_CACHE: dict[tuple[str, int], tuple[float | None, dict]] = {}


def prepare_ort_gpu() -> None:
    """Make onnxruntime-gpu find CUDA/cuDNN DLLs bundled with PyTorch."""
    try:
        import torch  # noqa: F401
    except Exception:
        pass


def percentile_rank(x: np.ndarray) -> np.ndarray:
    """Map raw scores to their rank / (n-1) in [0,1]. Needed because raw
    CLIP cosine similarities live in a narrow, prompt-dependent band
    (~0.15-0.35) and must never be combined directly with a sigmoid
    probability in [0,1] without first being put on a comparable scale."""
    if len(x) == 0:
        return x.astype(np.float64)
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x))
    return ranks / max(len(x) - 1, 1)


def in_batches(ids: Iterable[Any], batch_size: int = 500) -> Iterator[list[Any]]:
    """Yield ``ids`` in lists of at most ``batch_size`` elements."""
    items = list(ids)
    size = max(1, int(batch_size))
    for start in range(0, len(items), size):
        yield items[start:start + size]


def query_in_chunks(
    sql_template: str,
    ids: Iterable[Any],
    prefix_args: tuple = (),
    suffix_args: tuple = (),
    batch_size: int = 500,
) -> list:
    """Run a ``SELECT ... IN ({holes})`` query in SQLite-safe chunks."""
    from . import db

    rows: list = []
    for chunk in in_batches(ids, batch_size):
        holes = ",".join("?" * len(chunk))
        rows.extend(
            db.query(
                sql_template.format(holes=holes),
                (*prefix_args, *chunk, *suffix_args),
            )
        )
    return rows


def basename(path: str | Path | None) -> str:
    """Return the filename portion of a POSIX or Windows path."""
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1]


def file_source_signature(path: str | Path) -> str:
    """Fingerprint a file by size and nanosecond mtime."""
    stat = Path(path).stat()
    return hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()


def hydrate_image_meta(
    image_ids: Iterable[int],
    columns: str = "id, path, width, height, taken_at, indexed_at, rating, size, mtime",
    *,
    where: str = "missing=0",
) -> dict[int, Any]:
    """Fetch ``images`` metadata rows keyed by ``id`` in SQLite-safe chunks."""
    clause = f"{where} AND id IN ({{holes}})" if where else "id IN ({holes})"
    rows = query_in_chunks(f"SELECT {columns} FROM images WHERE {clause}", image_ids)
    return {int(row["id"]): row for row in rows}


def hydrate_video_meta(
    video_ids: Iterable[int],
    columns: str = "id, path, duration, play_status, vcodec, acodec, width, height",
    *,
    where: str = "missing=0",
) -> dict[int, Any]:
    """Fetch ``videos`` metadata rows keyed by ``id`` in SQLite-safe chunks."""
    clause = f"{where} AND id IN ({{holes}})" if where else "id IN ({holes})"
    rows = query_in_chunks(f"SELECT {columns} FROM videos WHERE {clause}", video_ids)
    return {int(row["id"]): row for row in rows}


_IMAGE_CARD_OPTIONAL_FIELDS = ("width", "height", "taken_at", "indexed_at", "rating", "size", "mtime")


def image_card(row: Any, **extra: Any) -> dict:
    """Build a standard image result card from a ``sqlite3.Row`` or mapping."""
    keys = set(row.keys()) if hasattr(row, "keys") else set(row)
    card: dict[str, Any] = {
        "type": "image",
        "id": int(row["id"]),
        "path": row["path"],
        "name": basename(row["path"]),
    }
    for field in _IMAGE_CARD_OPTIONAL_FIELDS:
        if field in keys:
            card[field] = row[field]
    card.update(extra)
    return card


def video_card(
    row: Any,
    rep_ts: float | None | object = _UNSET,
    segments: list | None | object = _UNSET,
    *,
    card_type: str = "video",
    include_id: bool = False,
    include_path: bool = False,
    **extra: Any,
) -> dict:
    """Build a standard video or frame result card from a ``sqlite3.Row`` or mapping."""
    video_id = int(row["id"])
    card: dict[str, Any] = {
        "type": card_type,
        "video_id": video_id,
        "name": basename(row["path"]),
        "duration": row["duration"],
        "play_status": row["play_status"],
        "vcodec": row["vcodec"],
        "acodec": row["acodec"],
        "width": row["width"],
        "height": row["height"],
    }
    if include_id:
        card["id"] = video_id
    if include_path:
        card["path"] = row["path"]
    if rep_ts is not _UNSET:
        card["rep_ts"] = rep_ts
    if segments is not _UNSET:
        card["segments"] = segments
    card.update(extra)
    return card


def from_f32_blob(
    blob: bytes | memoryview,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Decode a float32 SQLite BLOB without copying."""
    arr = np.frombuffer(blob, dtype=np.float32)
    return arr.reshape(shape) if shape is not None else arr


def l2_normalize(vec: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Return L2-normalized float32 array; zero/near-zero vectors are left as-is."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > eps else arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > eps, arr / np.maximum(norms, eps), arr)


def rrf_fuse(
    routes: Sequence[tuple[str, float, dict[Any, int]]],
    candidates: Iterable[Any],
    k: float = 60.0,
    renormalize: bool = False,
) -> dict[Any, tuple[float, dict]]:
    """Weighted Reciprocal Rank Fusion over ``candidates``.

    ``routes`` = ``[(name, weight, {candidate: 1_based_rank})]``.
    Scores are scaled so rank 1 in every active route equals ``1.0``.
    """
    best = 1.0 / (k + 1.0)
    total_weight = sum(weight for _, weight, _ in routes) or 1.0
    out: dict[Any, tuple[float, dict]] = {}
    for cand in candidates:
        raw = 0.0
        covered = 0.0
        detail: dict[str, Any] = {}
        for name, weight, ranked in routes:
            rank = ranked.get(cand)
            if rank is None:
                continue
            raw += weight / (k + rank)
            covered += weight
            detail[f"{name}_rank"] = rank
        if covered <= 0:
            continue
        denominator = covered if renormalize else total_weight
        detail["fusion"] = "weighted_rrf" if len(detail) > 1 else "single_route"
        out[cand] = ((raw / denominator) / best, detail)
    return out


def box_iou(
    box: np.ndarray,
    boxes: np.ndarray,
    *,
    offset: float = 0.0,
    eps: float = 1e-9,
) -> np.ndarray:
    """Compute IoU between one ``[x0, y0, x1, y1]`` box and an array of boxes."""
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x1 - x0 + offset) * np.maximum(0.0, y1 - y0 + offset)
    area = max(0.0, float(box[2] - box[0] + offset)) * max(0.0, float(box[3] - box[1] + offset))
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0] + offset) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1] + offset
    )
    return inter / np.maximum(area + areas - inter, eps)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    score_threshold: float | None = 0.0,
    *,
    offset: float = 0.0,
    inclusive_threshold: bool = False,
    eps: float = 1e-9,
) -> list[int]:
    """Greedy class-agnostic NMS over xyxy boxes; returns kept indices."""
    order_arr = np.argsort(-scores)
    if score_threshold is not None:
        order = [int(i) for i in order_arr if scores[i] >= score_threshold]
    else:
        order = [int(i) for i in order_arr]
    kept: list[int] = []
    while order:
        current = order.pop(0)
        kept.append(current)
        if not order:
            break
        rest = np.asarray(order)
        overlap = box_iou(boxes[current], boxes[rest], offset=offset, eps=eps)
        if inclusive_threshold:
            order = [int(i) for i, ov in zip(rest, overlap) if ov <= iou_threshold]
        else:
            order = [int(i) for i, ov in zip(rest, overlap) if ov < iou_threshold]
    return kept


def onnx_session(
    path: Path,
    *,
    cudnn_heuristic: bool = False,
    use_session_options: bool = True,
) -> tuple[Any, str]:
    """Build an ``onnxruntime.InferenceSession`` preferring CUDA when available."""
    prepare_ort_gpu()
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers: list[Any] = []
    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        if provider not in available:
            continue
        if provider == "CUDAExecutionProvider" and cudnn_heuristic:
            providers.append((provider, {"cudnn_conv_algo_search": "HEURISTIC"}))
        else:
            providers.append(provider)
    if use_session_options:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(str(path), options, providers=providers)
    else:
        session = ort.InferenceSession(str(path), providers=providers)
    return session, session.get_providers()[0]


def _dir_bytes(dir_path: Path) -> int:
    if not dir_path.exists():
        return 0
    total = 0
    for path in dir_path.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            pass
    return total


@contextmanager
def watch_dir_bytes(
    dir_path: Path,
    approx_mb: float,
    model_key: str,
    progress_cb: Callable[[dict], None] | None,
    *,
    close_db_thread: bool = False,
    join_timeout: float | None = None,
    poll_interval: float = 0.5,
):
    """Watch ``dir_path`` byte growth on a background thread for load/download progress."""
    if progress_cb is None:
        yield
        return

    total = float(approx_mb)
    start = _dir_bytes(dir_path)
    done = threading.Event()

    def watch() -> None:
        try:
            while not done.wait(poll_interval):
                mb = max(0.0, (_dir_bytes(dir_path) - start) / (1024 * 1024))
                pct = min(99, int(mb / total * 100)) if total else 0
                progress_cb({
                    "model": model_key,
                    "mb_done": round(mb, 1),
                    "mb_total": total,
                    "pct": pct,
                })
        except Exception:
            _log.exception("model progress watcher failed")
        finally:
            if close_db_thread:
                from . import db

                close_current_thread = getattr(db, "close_current_thread", None)
                if close_current_thread is not None:
                    close_current_thread()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join(join_timeout)
    progress_cb({"model": model_key, "mb_done": total, "mb_total": total, "pct": 100})


def hf_snapshot_download(
    hf_id: str,
    revision: str,
    cache_dir: Path,
    allow_patterns: list[str] | None,
    progress_cb: Callable[[dict], None] | None = None,
    *,
    model_key: str,
    approx_mb: float,
) -> str:
    """Download a pinned HuggingFace snapshot while reporting cache byte growth."""
    from huggingface_hub import snapshot_download

    repo_dir = cache_dir / ("models--" + hf_id.replace("/", "--"))
    with watch_dir_bytes(
        repo_dir,
        approx_mb,
        model_key,
        progress_cb,
        close_db_thread=False,
        join_timeout=1.0,
    ):
        return snapshot_download(
            hf_id,
            revision=revision,
            cache_dir=str(cache_dir),
            allow_patterns=allow_patterns,
        )


def load_yaml_config(
    path: Path,
    defaults: dict,
    *,
    nested_keys: tuple[str, ...] = (),
    state: dict | None = None,
    lock: threading.Lock | None = None,
) -> dict:
    """Load a YAML config merged onto ``defaults`` with mtime-based hot reload."""
    use_lock = lock or _CFG_LOCK
    cache_key = (str(path), id(defaults))
    with use_lock:
        try:
            mtime: float | None = path.stat().st_mtime
        except OSError:
            mtime = None
        if state is not None:
            cached_mtime, cached_cfg = state.get("mtime"), state.get("cfg")
        else:
            cached_mtime, cached_cfg = _CFG_CACHE.get(cache_key, (None, None))
        if cached_cfg is None or cached_mtime != mtime:
            cfg = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in defaults.items()
            }
            if mtime is not None:
                try:
                    user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                    for k, v in user.items():
                        if k in nested_keys and isinstance(v, dict) and isinstance(cfg.get(k), dict):
                            for sub_k, sub_v in v.items():
                                base = dict(cfg[k].get(sub_k, {}))
                                base.update(sub_v or {})
                                cfg[k][sub_k] = base
                        else:
                            cfg[k] = v
                except Exception:
                    pass
            if state is not None:
                state["cfg"] = cfg
                state["mtime"] = mtime
            else:
                _CFG_CACHE[cache_key] = (mtime, cfg)
            return cfg
        return cached_cfg


def run_resumable_batch_job(
    context: Any,
    items: Sequence[Any],
    batch_size: int,
    process_batch: Callable[[list[Any], dict], None],
    *,
    phase: str,
    progress: dict | None = None,
    on_progress: Callable[[dict], None] | None = None,
    min_report_interval: float = 0.0,
) -> dict:
    """Run ``process_batch`` over ``items`` in chunks with checkpoints and progress updates."""
    state = progress if progress is not None else {
        "phase": phase,
        "total": len(items),
        "done": 0,
        "errors": [],
    }
    state["phase"] = phase
    state.setdefault("total", len(items))
    state.setdefault("done", 0)
    last_report = 0.0

    for chunk in in_batches(items, max(1, int(batch_size))):
        context.checkpoint()
        process_batch(chunk, state)
        state["done"] += len(chunk)
        now = time.monotonic()
        if min_report_interval <= 0 or now - last_report >= min_report_interval:
            last_report = now
            if on_progress is not None:
                on_progress(state)
            else:
                context.report_progress(dict(state))
    return state
