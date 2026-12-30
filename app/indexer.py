"""Directory scanner: finds images, hashes/thumbnails them, embeds them with
every enabled CLIP model. Runs entirely as background jobs (see jobs.py) so
it survives restarts and reports progress through the generic job API
instead of a bespoke status endpoint.
"""
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import artifacts, classifiers, db, hashing, jobs, minor_guard, models, util
from .i18n import tr
from .image_io import oriented_rgb
from .infrastructure.resources import artifact_leases
from .search import (invalidate_embedding_cache, invalidate_region_cache,
                      invalidate_video_cache, refresh_embedding_rows)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
THUMB_MAX = 384
PIPELINE_BATCH = 24
# Keep native pixels for both encoders while bounding one waiting batch to
# 32 MP (decoder/model overhead is separate). Oversized photos run alone.
PIPELINE_MAX_PIXELS = 32_000_000


class _VisualDisabled(Exception):
    """Internal control flow: DINO is intentionally off, not an error."""


class _CacheInvalidations:
    """Track derived-search writes until a handler has fully unwound.

    A typed cancellation or shutdown checkpoint can run immediately after a
    database write.  Keeping the invalidation state outside the handler body
    lets the wrapper clear every affected cache from ``finally`` without
    turning lifecycle exceptions into ordinary failures.
    """

    __slots__ = ("embedding", "embedding_rows", "video", "region", "pose", "face")

    def __init__(self) -> None:
        self.embedding = False
        # Only these images' vectors changed (one scan batch): patch into the cache instead of rebuilding.
        # Ignored when embedding=True, which clears the entire cache.
        self.embedding_rows: set[int] = set()
        self.video = False
        self.region = False
        self.pose = False
        self.face = False

    def flush_embedding(self) -> None:
        if self.embedding:
            invalidate_embedding_cache()
        elif self.embedding_rows:
            refresh_embedding_rows(self.embedding_rows)
        self.embedding = False
        self.embedding_rows = set()

    def flush(self) -> None:
        self.flush_embedding()
        if self.video:
            invalidate_video_cache()
        if self.region:
            invalidate_region_cache()
        if self.pose:
            from . import pose
            pose.invalidate_cache()
        if self.face:
            from . import face
            face.invalidate_similarity_cache()


def _download_progress(context, progress: dict, info) -> None:
    """Report model download progress without swallowing lifecycle signals."""
    context.checkpoint()
    progress["download"] = info
    context.report_progress(progress)


def thumb_path(image_id: int) -> Path:
    return db.THUMB_DIR / f"{image_id}.jpg"


def start_scan() -> int | None:
    """Enqueue a scan_index job. Returns None if one is already queued/running."""
    if jobs.has_active("scan_index"):
        return None
    return jobs.enqueue("scan_index")


def request_scan() -> int | None:
    """Ensure a scan_index will run after the latest upload completes.

    Unlike start_scan(), if a scan is currently running we enqueue one follow-up
    queued scan (and reuse any already-queued scan so bursts collapse into one).
    """
    queued = db.query(
        "SELECT id FROM jobs WHERE kind='scan_index' AND state='queued' LIMIT 1"
    )
    if queued:
        return int(queued[0]["id"])
    return jobs.enqueue("scan_index")


def start_model_backfill(model_key: str) -> int:
    return jobs.enqueue("backfill_model", {"model": model_key})


# What both embedding backfills still have to do (CLIP-family models and the
# DINO visual model store into the same table); the jobs and pending_embeddings()
# share it so the nightly top-up counts what a run would process.
_PENDING_EMBEDDINGS_SQL = """FROM images i
    WHERE i.missing=0 AND i.indexed_at IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.image_id=i.id AND e.model=?)"""


def pending_embeddings(model_key: str) -> int:
    """Indexed photos that still lack an embedding for ``model_key``."""
    return int(db.query(f"SELECT COUNT(*) AS n {_PENDING_EMBEDDINGS_SQL}",
                        (model_key,))[0]["n"])


def run_scan_job(context: jobs.JobContext) -> None:
    cache = _CacheInvalidations()
    try:
        _run_scan_job(context, cache)
    finally:
        cache.flush()


def _run_scan_job(context: jobs.JobContext,
                  cache: _CacheInvalidations) -> None:
    progress = {"phase": "scanning", "total": 0, "done": 0, "current": "",
                "new_images": 0, "removed": 0, "errors": []}
    context.report_progress(progress)

    from . import video
    context.checkpoint()
    videos_on = video.is_enabled()

    dirs = db.query("SELECT * FROM directories")
    found: dict[str, tuple[int, Path]] = {}
    found_videos: dict[str, tuple[int, Path]] = {}
    for d in dirs:
        context.checkpoint()
        root = Path(d["path"])
        if not root.is_dir():
            progress["errors"].append(f"directory not found: {root}")
            continue
        for p in root.rglob("*"):
            context.checkpoint()
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                found[str(p)] = (d["id"], p)
            elif videos_on and ext in video.VIDEO_EXTS:
                found_videos[str(p)] = (d["id"], p)

    known = {r["path"]: r for r in db.query("SELECT * FROM images")}
    # Images blocked by app/minor_guard.py stay hidden via missing=1;
    # do not flip them back just because the file still exists on disk.
    blocked = {r["image_id"] for r in db.query(
        "SELECT image_id FROM minor_blocks WHERE allowed=0")}
    for path, row in known.items():
        context.checkpoint()
        if row["id"] in blocked:
            continue
        exists = path in found
        if exists and row["missing"]:
            db.execute("UPDATE images SET missing=0 WHERE id=?", (row["id"],))
            cache.embedding = cache.region = cache.pose = cache.face = True
        elif not exists and not row["missing"]:
            db.execute("UPDATE images SET missing=1 WHERE id=?", (row["id"],))
            progress["removed"] += 1
            cache.embedding = cache.region = cache.pose = cache.face = True

    # Face matrices exclude missing images, so a scan that changes membership
    # must not leave the optional face-search cache serving stale candidates.
    from . import face
    face.invalidate_similarity_cache()

    todo: list[tuple[int, Path, str]] = []
    for path, (dir_id, p) in found.items():
        context.checkpoint()
        try:
            st = p.stat()
        except OSError as exc:
            progress["errors"].append(f"{p.name}: {exc}")
            continue
        fingerprint = artifacts.source_fingerprint(st.st_size, st.st_mtime)
        row = known.get(path)
        if row is not None and row["id"] in blocked:
            if minor_guard.release_if_changed(row["id"], st.st_size, st.st_mtime):
                continue
            # File changed: re-evaluate all derived artifacts as new content.
            cache.embedding = cache.region = cache.pose = cache.face = True
            with db.transaction():
                db.execute(
                    "UPDATE images SET size=?, mtime=?, directory_id=?, missing=0 WHERE id=?",
                    (st.st_size, st.st_mtime, dir_id, row["id"]))
                artifacts.invalidate_image(row["id"], fingerprint)
            todo.append((row["id"], p, fingerprint))
            continue
        if row is None:
            image_id = db.execute(
                "INSERT INTO images(path, directory_id, size, mtime) VALUES (?,?,?,?)",
                (path, dir_id, st.st_size, st.st_mtime))
            todo.append((image_id, p, fingerprint))
            progress["new_images"] += 1
        elif row["size"] != st.st_size or row["mtime"] != st.st_mtime:
            cache.embedding = cache.region = cache.pose = cache.face = True
            with db.transaction():
                db.execute(
                    "UPDATE images SET size=?, mtime=?, directory_id=? WHERE id=?",
                    (st.st_size, st.st_mtime, dir_id, row["id"]))
                artifacts.invalidate_image(row["id"], fingerprint)
            todo.append((row["id"], p, fingerprint))
        elif row["content_hash"] is None:
            todo.append((row["id"], p, fingerprint))  # backfill-only

    progress["total"] = len(todo)
    enabled = models.enabled_models()
    from . import visual_model
    visual_key = visual_model.active_key()

    # Thousands of images must not turn status bookkeeping into thousands of
    # individual SQLite commits.  Status transitions are still per-artifact,
    # but each phase is committed as one unit.
    with db.transaction():
        for image_id, _, fingerprint in todo:
            context.checkpoint()
            for artifact in ("metadata", "thumbnail", "hash"):
                artifacts.pending("image", image_id, artifact, fingerprint=fingerprint)
            for key in enabled:
                artifacts.pending("image", image_id, "clip", model=key,
                                  fingerprint=fingerprint)
            if visual_key:
                artifacts.pending("image", image_id, "visual", model=visual_key,
                                  fingerprint=fingerprint)

    # Load (first run: download) every enabled model before embedding, so the
    # UI can show a "downloading model" progress bar instead of appearing to
    # hang on the first batch while ~600MB downloads.
    if todo:
        progress["phase"] = "loading_model"
        context.report_progress(progress)
        for key in enabled:
            context.checkpoint()
            models.load_with_progress(
                key, lambda info: _download_progress(context, progress, info))
            context.checkpoint()
        # Preload the DINOv2 visual space too (first run downloads ~90MB), so
        # its download shows the same progress bar rather than stalling the
        # first batch. Guarded: a failure here just skips visual for this scan.
        # Face detector and age model for minor guard (downloaded on first run).
        # Fail the scan if unavailable: this gate is mandatory and unscreened images must not enter the library.
        if models.primary_model() in enabled:
            context.checkpoint()
            minor_guard.prepare(lambda info: _download_progress(context, progress, info))
            context.checkpoint()
        if visual_key:
            try:
                context.checkpoint()
                visual_model.load_with_progress(
                    lambda info: _download_progress(context, progress, info),
                    key=visual_key)
                context.checkpoint()
            except (jobs.JobCancelled, jobs.JobShutdownRequested):
                raise
            except Exception as exc:
                progress["errors"].append(f"visual(DINOv2) load failed: {exc}")
        progress.pop("download", None)

    progress["phase"] = "processing"
    context.report_progress(progress)

    batch: list[tuple[int, Path, Image.Image, str]] = []
    # Keep thumbnails in memory until images pass minor guard screening (see _guard_scan_batch).
    thumbs: dict[int, Image.Image] = {}
    batch_pixels = 0
    try:
        for image_id, p, fingerprint in todo:
            context.checkpoint()
            progress["current"] = p.name
            with db.transaction():
                for artifact in ("metadata", "thumbnail", "hash"):
                    artifacts.running("image", image_id, artifact, fingerprint=fingerprint)
            rgb = None
            thumb_img = None
            try:
                with Image.open(p) as orig:
                    taken_at = hashing.extract_taken_at(orig)
                    rgb = oriented_rgb(orig)
                width, height = rgb.size
                thumb_img = rgb.copy()
                thumb_img.thumbnail((THUMB_MAX, THUMB_MAX))
                phash = hashing.perceptual_hash(rgb)
                chash = hashing.content_hash(p)
                with db.transaction():
                    db.execute(
                        "UPDATE images SET width=?, height=?, content_hash=?, phash=?, taken_at=? "
                        "WHERE id=?", (width, height, chash, phash, taken_at, image_id))
                    artifacts.ready("image", image_id, "metadata", fingerprint=fingerprint,
                                    detail={"width": width, "height": height})
                    artifacts.ready("image", image_id, "hash", fingerprint=fingerprint,
                                    detail={"content_hash": chash})
            except Exception as exc:
                if rgb is not None:
                    rgb.close()
                if thumb_img is not None:
                    thumb_img.close()
                progress["errors"].append(f"{p.name}: {exc}")
                with db.transaction():
                    for artifact in ("metadata", "thumbnail", "hash"):
                        artifacts.failed("image", image_id, artifact, str(exc),
                                         fingerprint=fingerprint)
                    for key in enabled:
                        artifacts.failed("image", image_id, "clip", "image decode failed",
                                         model=key, fingerprint=fingerprint)
                    if visual_key:
                        artifacts.failed("image", image_id, "visual", "image decode failed",
                                         model=visual_key, fingerprint=fingerprint)
                progress["done"] += 1
                continue
            pixels = width * height
            if batch and batch_pixels + pixels > PIPELINE_MAX_PIXELS:
                try:
                    _embed_scan_batch(batch, enabled, visual_key, progress, context, cache,
                                      thumbs=thumbs)
                    context.report_progress(progress)
                except BaseException:
                    rgb.close()
                    thumb_img.close()
                    raise
                batch = []
                thumbs = {}
                batch_pixels = 0
            batch.append((image_id, p, rgb, fingerprint))
            thumbs[image_id] = thumb_img
            batch_pixels += pixels
            if len(batch) >= PIPELINE_BATCH or batch_pixels >= PIPELINE_MAX_PIXELS:
                _embed_scan_batch(batch, enabled, visual_key, progress, context, cache,
                                  thumbs=thumbs)
                context.report_progress(progress)
                batch = []
                thumbs = {}
                batch_pixels = 0
        if batch:
            _embed_scan_batch(batch, enabled, visual_key, progress, context, cache,
                              thumbs=thumbs)
            batch = []
            thumbs = {}
    finally:
        for _, _, img, _ in batch:
            try:
                img.close()
            except Exception:
                pass
        for t in thumbs.values():
            try:
                t.close()
            except Exception:
                pass
    progress["current"] = ""

    # Sweep pre-existing or previously unscreened images using stored primary embeddings.
    try:
        context.checkpoint()
        swept = minor_guard.sweep(context)
        if swept["blocked"]:
            progress["minor_blocked"] = progress.get("minor_blocked", 0) + swept["blocked"]
            cache.embedding = cache.region = cache.pose = cache.face = True
    except (jobs.JobCancelled, jobs.JobShutdownRequested):
        raise
    except Exception as exc:
        progress["errors"].append(f"minor guard sweep failed: {exc}")

    # Register/probe video files (content indexing is manual, per video, from
    # the videos page — it's expensive and needs a preset choice).
    if videos_on:
        try:
            # ``sync_scanned`` may mark rows missing or remove all derived
            # frames before its next checkpoint.  Those writes stale both
            # video and neighborhood search matrices.
            cache.video = True
            cache.region = True
            cache.pose = True
            cache.face = True
            context.checkpoint()
            video.sync_scanned(found_videos, progress, context.report_progress,
                               context=context)
            context.checkpoint()
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            progress["errors"].append(f"video scan failed: {exc}")

    # Sweep indexed video frames as well (blocks whole video on match), then release the age model.
    try:
        if videos_on:
            context.checkpoint()
            swept = minor_guard.sweep_videos(context)
            if swept["blocked"]:
                progress["minor_blocked_videos"] = swept["blocked"]
                cache.video = cache.region = cache.pose = cache.face = True
    except (jobs.JobCancelled, jobs.JobShutdownRequested):
        raise
    except Exception as exc:
        progress["errors"].append(f"minor guard video sweep failed: {exc}")
    finally:
        minor_guard.release()

    from . import uploads
    context.checkpoint()
    uploads.apply_pending_collections()

    progress["phase"] = "rescoring"
    context.checkpoint()
    context.report_progress(progress)
    classifiers.rescore_all(context=context)
    context.checkpoint()
    # Evaluate auto-organize suggestions only after new images are embedded and scored.
    from . import auto_organize
    auto_organize.suggest_all_new_images(context=context)
    context.checkpoint()
    from . import collection_recommender
    collection_recommender.reconcile_all(force=True)

    # Chain pose indexing after scan (can be disabled via auto_index in pose_config.yaml).
    from . import pose
    context.checkpoint()
    if pose.config().get("auto_index", True) and not jobs.has_active("pose_index"):
        jobs.enqueue("pose_index")
    from . import face
    context.checkpoint()
    if face.is_enabled() and not jobs.has_active("face_index"):
        jobs.enqueue("face_index")
    # Run OCR on new photos if enabled and already downloaded (never downloads silently).
    from . import ocr_index
    context.checkpoint()
    ocr_index.enqueue_if_auto()
    # In instant mode, top up other already-built indexes right after scanning (no-op otherwise).
    from . import job_schedule
    context.checkpoint()
    job_schedule.after_scan()

    # First-run optional pipelines begin only after the media rows exist.
    if videos_on and video.auto_index_enabled():
        primary = models.primary_model()
        for row in db.query(
                """SELECT v.id FROM videos v WHERE v.missing=0
                   AND NOT EXISTS (SELECT 1 FROM video_frames f
                                   WHERE f.video_id=v.id AND f.model=?)
                   ORDER BY v.id""", (primary,)):
            context.checkpoint()
            video.start_index(row["id"], video.default_preset())

    progress["phase"] = "done"
    context.report_progress(progress)


def _embed_scan_batch(batch, enabled_keys, visual_key, progress, context, cache,
                      *, thumbs: dict[int, Image.Image] | None = None) -> None:
    thumbs = thumbs or {}
    try:
        kept, precomputed = _guard_scan_batch(batch, enabled_keys, progress, context,
                                              cache, thumbs)
        if not kept:
            return
        if precomputed:
            _embed_batch_all_models(kept, enabled_keys, visual_key, progress, context, cache,
                                    precomputed=precomputed)
        else:
            _embed_batch_all_models(kept, enabled_keys, visual_key, progress, context, cache)
    finally:
        for _, _, image, _ in batch:
            image.close()
        for image in thumbs.values():
            image.close()


def _guard_scan_batch(batch, enabled_keys, progress, context, cache,
                      thumbs: dict[int, Image.Image]):
    """Mandatory minor-guard screening (app/minor_guard.py): blocked items get no thumbnail or embeddings.

    Returns ``(passed_items, precomputed_primary_vectors)`` so primary vectors
    are reused directly by ``_embed_batch_all_models``. Fails the scan if
    screening itself fails so unscreened images never enter the library.
    """
    primary = models.primary_model()
    hits: dict[int, float] = {}
    precomputed = None
    if primary in enabled_keys and batch:
        imgs = [img for _, _, img, _ in batch]
        bs = models.batch_size_for(primary)
        chunks = []
        for img_chunk in util.in_batches(imgs, bs):
            if context is not None:
                context.checkpoint()
            chunks.append(models.embed_images(primary, img_chunk))
        vecs = np.concatenate(chunks, axis=0)
        images = {i: img for i, _, img, _ in batch}
        hits = minor_guard.screen(primary, list(images), vecs, images.__getitem__)
        keep = [n for n, (i, _, _, _) in enumerate(batch) if i not in hits]
        precomputed = {primary: vecs[keep]}
    for image_id, score in hits.items():
        minor_guard.block(image_id, score, primary)
    if hits:
        progress["minor_blocked"] = progress.get("minor_blocked", 0) + len(hits)
        progress["done"] += len(hits)
        if cache is not None:
            cache.embedding_rows.update(hits)
    kept = [item for item in batch if item[0] not in hits]
    passed = {}
    for image_id, _, _, fingerprint in kept:
        thumb = thumbs.get(image_id)
        if thumb is None:
            continue
        try:
            thumb.save(thumb_path(image_id), "JPEG", quality=85)
            artifacts.ready("image", image_id, "thumbnail", fingerprint=fingerprint)
        except OSError as exc:
            artifacts.failed("image", image_id, "thumbnail", str(exc), fingerprint=fingerprint)
        passed[image_id] = fingerprint
    if precomputed is not None and passed:
        minor_guard.mark_passed(list(passed), primary, passed)
    return kept, precomputed


def _embed_batch_all_models(batch: list[tuple[int, Path, Image.Image, str]],
                            enabled_keys: list[str], visual_key: str | None,
                            progress: dict, context=None,
                            cache: _CacheInvalidations | None = None,
                            precomputed: dict[str, np.ndarray] | None = None) -> None:
    imgs = [img for _, _, img, _ in batch]
    batch_ids = [image_id for image_id, _, _, _ in batch]
    primary_ready: set[int] = set()
    for key in enabled_keys:
        if context is not None:
            context.checkpoint()
        if cache is not None:
            cache.embedding_rows.update(batch_ids)
        with db.transaction():
            for image_id, _, _, fingerprint in batch:
                artifacts.running("image", image_id, "clip", model=key,
                                  fingerprint=fingerprint)
        bs = models.batch_size_for(key)
        try:
            if precomputed and key in precomputed:
                vecs = precomputed[key]
            else:
                chunks = []
                for img_chunk in util.in_batches(imgs, bs):
                    if context is not None:
                        context.checkpoint()
                    chunks.append(models.embed_images(key, img_chunk))
                vecs = np.concatenate(chunks, axis=0)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            progress["errors"].append(f"{key} embedding failed: {exc}")
            with db.transaction():
                for image_id, _, _, fingerprint in batch:
                    artifacts.failed("image", image_id, "clip", str(exc), model=key,
                                     fingerprint=fingerprint)
            continue
        rows = [(image_id, key, np.asarray(v, dtype=np.float32).tobytes())
                for (image_id, _, _, _), v in zip(batch, vecs)]
        with db.transaction():
            db.executemany(
                "INSERT OR REPLACE INTO embeddings(image_id, model, vector) VALUES (?,?,?)", rows)
            for image_id, _, _, fingerprint in batch:
                artifacts.ready("image", image_id, "clip", model=key,
                                fingerprint=fingerprint)
        if cache is not None:
            cache.embedding_rows.update(batch_ids)
        if key == models.primary_model():
            primary_ready.update(image_id for image_id, _, _, _ in batch)
    # DINOv2 visual-similarity space (legacy/docs/PLAN-VISUAL-SIMILARITY.md), stored
    # under its own reserved model key alongside the CLIP vectors. Guarded so a
    # visual-model failure (e.g. download hiccup) never aborts the CLIP scan.
    try:
        from . import visual_model
        if context is not None:
            context.checkpoint()
        if cache is not None:
            cache.embedding_rows.update(batch_ids)
        if not visual_key:
            raise _VisualDisabled()
        with db.transaction():
            for image_id, _, _, fingerprint in batch:
                artifacts.running("image", image_id, "visual", model=visual_key,
                                  fingerprint=fingerprint)
        bs = models.batch_size_for(models.primary_model())
        vchunks = []
        for img_chunk in util.in_batches(imgs, bs):
            if context is not None:
                context.checkpoint()
            vchunks.append(visual_model.embed_images(img_chunk, key=visual_key))
        vvecs = np.concatenate(vchunks, axis=0)
        with db.transaction():
            db.executemany(
                "INSERT OR REPLACE INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                [(image_id, visual_key, np.asarray(v, dtype=np.float32).tobytes())
                 for (image_id, _, _, _), v in zip(batch, vvecs)])
            for image_id, _, _, fingerprint in batch:
                artifacts.ready("image", image_id, "visual", model=visual_key,
                                fingerprint=fingerprint)
        if cache is not None:
            cache.embedding_rows.update(batch_ids)
    except _VisualDisabled:
        pass
    except (jobs.JobCancelled, jobs.JobShutdownRequested):
        raise
    except Exception as exc:
        progress["errors"].append(f"visual(DINOv2) embedding failed: {exc}")
        with db.transaction():
            for image_id, _, _, fingerprint in batch:
                artifacts.failed("image", image_id, "visual", str(exc), model=visual_key,
                                 fingerprint=fingerprint)
    if primary_ready:
        db.executemany("UPDATE images SET indexed_at=? WHERE id=?",
                       [(db.now(), image_id) for image_id in primary_ready])
    progress["done"] += len(batch)
    if cache is None:
        invalidate_embedding_cache()
    else:
        # A completed image batch always reaches the embedding matrix, including
        # a model-disabled batch — but only its own rows: refreshing just these
        # keeps searches during a scan from re-reading every vector per batch.
        # A pending full invalidation (missing flips earlier in the scan) still wins.
        cache.embedding_rows.update(batch_ids)
        cache.flush_embedding()


def run_backfill_job(context: jobs.JobContext) -> None:
    cache = _CacheInvalidations()
    try:
        _run_backfill_job(context, cache)
    finally:
        cache.flush()


def _run_backfill_job(context: jobs.JobContext,
                      cache: _CacheInvalidations) -> None:
    """Compute embeddings for one model across every already-indexed image
    that doesn't have them yet — used when a new model is enabled after the
    library already exists, so existing models are never recomputed."""
    payload = context.payload
    key = payload["model"]
    rows = db.query(f"SELECT i.id, i.path, i.size, i.mtime {_PENDING_EMBEDDINGS_SQL}", (key,))
    progress = {"phase": f"backfill:{key}", "total": len(rows), "done": 0, "errors": []}
    context.report_progress(progress)
    if not rows:
        return
    bs = models.batch_size_for(key)
    def _process_chunk(chunk, state):
        imgs, valid_ids = [], []
        with db.transaction():
            for r in chunk:
                fingerprint = artifacts.source_fingerprint(r["size"], r["mtime"])
                artifacts.running("image", r["id"], "clip", model=key,
                                  fingerprint=fingerprint)
        for r in chunk:
            context.checkpoint()
            fingerprint = artifacts.source_fingerprint(r["size"], r["mtime"])
            try:
                with Image.open(r["path"]) as im:
                    imgs.append(oriented_rgb(im))
                    valid_ids.append(r["id"])
            except Exception as exc:
                state["errors"].append(f"{r['path']}: {exc}")
                artifacts.failed("image", r["id"], "clip", str(exc), model=key,
                                 fingerprint=fingerprint)
        if imgs:
            context.checkpoint()
            cache.embedding = True
            try:
                vecs = models.embed_images(key, imgs)
                with db.transaction():
                    db.executemany(
                        "INSERT OR REPLACE INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                        [(iid, key, np.asarray(v, dtype=np.float32).tobytes())
                         for iid, v in zip(valid_ids, vecs)])
                    for r in chunk:
                        if r["id"] in valid_ids:
                            artifacts.ready(
                                "image", r["id"], "clip", model=key,
                                fingerprint=artifacts.source_fingerprint(r["size"], r["mtime"]))
                    cache.embedding = True
            except (jobs.JobCancelled, jobs.JobShutdownRequested):
                raise
            except Exception as exc:
                state["errors"].append(f"{key} embedding failed: {exc}")
                with db.transaction():
                    for r in chunk:
                        if r["id"] in valid_ids:
                            artifacts.failed(
                                "image", r["id"], "clip", str(exc), model=key,
                                fingerprint=artifacts.source_fingerprint(
                                    r["size"], r["mtime"]))

    util.run_resumable_batch_job(
        context, rows, bs, _process_chunk,
        phase=f"backfill:{key}", progress=progress,
    )
    cache.embedding = True


def start_visual_backfill(model_key: str | None = None) -> int | None:
    """Enqueue a DINOv2 backfill for the active visual model; None if one is
    already queued/running. Only ever targets the active model — switching
    models sets the new one active first, so backfill always embeds with the
    model whose vectors it stores (legacy/docs/PLAN-VISUAL-SIMILARITY.md §0.3)."""
    from . import visual_model
    key = model_key or visual_model.active_key()
    if key is None:
        return None
    if jobs.has_active_for("backfill_visual", "model", key):
        return None
    return jobs.enqueue("backfill_visual", {"model": key})


def run_visual_backfill_job(context: jobs.JobContext) -> None:
    cache = _CacheInvalidations()
    try:
        _run_visual_backfill_job(context, cache)
    finally:
        cache.flush()


def _run_visual_backfill_job(context: jobs.JobContext,
                             cache: _CacheInvalidations) -> None:
    """Compute active-model DINOv2 visual embeddings for every already-indexed
    image that lacks them — lights up visual similarity on an existing library (or a
    newly-switched-to model) without recomputing any CLIP vectors, and without
    touching the previous visual model's vectors (they're retained for a
    painless switch back)."""
    payload = context.payload
    from . import visual_model
    key = payload.get("model") or visual_model.active_key()
    if key is None:
        raise RuntimeError("DINOv2 is disabled")
    if key not in visual_model.VISUAL_MODELS:
        raise RuntimeError(f"unknown visual model {key}")
    rows = db.query(f"SELECT i.id, i.path, i.size, i.mtime {_PENDING_EMBEDDINGS_SQL}", (key,))
    progress = {"phase": f"backfill:{key}", "total": len(rows), "done": 0, "errors": []}
    context.report_progress(progress)
    if not rows:
        return
    # Show the one-time model download before the first batch, same as scan.
    try:
        context.checkpoint()
        visual_model.load_with_progress(
            lambda info: _download_progress(context, progress, info),
            key=key)
        context.checkpoint()
        progress.pop("download", None)
    except (jobs.JobCancelled, jobs.JobShutdownRequested):
        raise
    except Exception as exc:
        reason = f"visual(DINOv2) load failed: {exc}"
        progress["errors"].append(reason)
        context.report_progress(progress)
        raise RuntimeError(reason) from exc
    bs = models.batch_size_for(models.primary_model())
    success_count = 0

    def _process_chunk(chunk, state):
        nonlocal success_count
        imgs, valid_ids = [], []
        with db.transaction():
            for r in chunk:
                fingerprint = artifacts.source_fingerprint(r["size"], r["mtime"])
                artifacts.running("image", r["id"], "visual", model=key,
                                  fingerprint=fingerprint)
        for r in chunk:
            context.checkpoint()
            fingerprint = artifacts.source_fingerprint(r["size"], r["mtime"])
            try:
                with Image.open(r["path"]) as im:
                    imgs.append(oriented_rgb(im))
                    valid_ids.append(r["id"])
            except Exception as exc:
                state["errors"].append(f"{r['path']}: {exc}")
                artifacts.failed("image", r["id"], "visual", str(exc), model=key,
                                 fingerprint=fingerprint)
        if imgs:
            context.checkpoint()
            cache.embedding = True
            try:
                vecs = visual_model.embed_images(imgs, key=key)
                with db.transaction():
                    db.executemany(
                        "INSERT OR REPLACE INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                        [(iid, key, np.asarray(v, dtype=np.float32).tobytes())
                         for iid, v in zip(valid_ids, vecs)])
                    for r in chunk:
                        if r["id"] in valid_ids:
                            artifacts.ready(
                                "image", r["id"], "visual", model=key,
                                fingerprint=artifacts.source_fingerprint(r["size"], r["mtime"]))
                    cache.embedding = True
                    success_count += len(valid_ids)
            except (jobs.JobCancelled, jobs.JobShutdownRequested):
                raise
            except Exception as exc:
                state["errors"].append(f"visual({key}) embedding failed: {exc}")
                with db.transaction():
                    for r in chunk:
                        if r["id"] in valid_ids:
                            artifacts.failed(
                                "image", r["id"], "visual", str(exc), model=key,
                                fingerprint=artifacts.source_fingerprint(
                                    r["size"], r["mtime"]))

    util.run_resumable_batch_job(
        context, rows, bs, _process_chunk,
        phase=f"backfill:{key}", progress=progress,
    )
    cache.embedding = True
    if rows and success_count == 0:
        reason = progress["errors"][-1] if progress["errors"] \
            else f"visual({key}) backfill produced no embeddings"
        raise RuntimeError(reason)
    # A completed DINO backfill changes the scalar gate's DINO prototype
    # features.  Rebuild all semantic gates from the preserved labels once,
    # after the vector source is complete.
    context.checkpoint()
    classifiers.mark_gates_stale(f"DINO backfill complete: {key}")
    if not jobs.has_active("retrain_all_gates"):
        jobs.enqueue("retrain_all_gates", {"reason": f"DINO backfill complete: {key}"})


def start_regions_backfill(axes: list[str] | None = None,
                           model_key: str | None = None) -> int | None:
    """Enqueue a backfill for the neighborhood axes (scene, clothing,
    interaction, exposure). Opt-in and cancellable on purpose: each axis
    multiplies the per-image model work — clothing runs two encoders over up to
    two crops per person — so it must never ride along with a scan
    (legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md D1)."""
    from . import regions, visual_model
    key = model_key or visual_model.active_key()
    # REQUESTABLE, not ALL: the SAM2 axes are opt-in but must survive the
    # filter when asked for by name — filtering on ALL_AXES here silently
    # turned "backfill scene_sam2" into "nothing to do" (409).
    wanted = [a for a in (axes or list(regions.DEFAULT_AXES)) if a in regions.REQUESTABLE_AXES]
    if key is None:
        # Exposure needs no weights, so "DINOv2 is off" must not cancel it —
        # refusing the whole job would make an axis that works look broken.
        # (Its SAM2 version needs SAM2 but still no DINOv2.)
        wanted = [a for a in wanted if a in regions.DINO_FREE_AXES]
    if not wanted or jobs.has_active("backfill_regions"):
        return None
    return jobs.enqueue("backfill_regions", {"model": key, "axes": wanted})


ETA_SAMPLE_FRAMES = 8      # Measure several frames before committing to an ETA estimate


def _pending_frames(key: str | None, axes: list[str] | None = None) -> list:
    """Sampled frames that at least one frame-capable axis has not looked at.

    Keyed by (video_id, ts) because that *is* a frame's identity — the same
    instant already has two `video_frames` rows (the search model's and
    DINOv2's) and REPLACE reissues their ids on every re-index. The union is
    taken across axes because one decode answers all of them: visiting a frame
    once per axis would pay this job's only real cost twice.
    """
    from . import regions

    primary = models.primary_model()
    seen: dict[tuple[int, float], object] = {}
    for axis in (axes or regions.VIDEO_FRAME_AXES):
        if key is None and axis not in regions.DINO_FREE_AXES:
            continue
        for row in regions.pending_video_frames(axis, primary):
            seen.setdefault((int(row["video_id"]), float(row["ts"])), row)
    return [seen[k] for k in sorted(seen)]


def start_video_axes_backfill(axes: list[str] | None = None,
                              model_key: str | None = None) -> int | None:
    """Enqueue the frame half of the neighborhood axes (D-6).

    Opt-in and cancellable like the photo backfill, and single-flight — but on
    the **video** lane rather than the general one, because its real cost is an
    ffmpeg seek per frame and because nothing else may be writing the same
    `(video_id, ts)` while it runs. `video_index` is on that lane too, so the
    queue itself provides that exclusion instead of a lock nobody can see.
    """
    from . import visual_model

    from . import regions

    if jobs.has_active("backfill_video_axes"):
        return None
    key = model_key or visual_model.active_key()
    # The SAM2 frame axes are accepted by name, never implied by "all".
    wanted = [a for a in (axes or list(regions.VIDEO_FRAME_AXES))
              if a in regions.VIDEO_REQUESTABLE_AXES]
    if key is None:
        # Coverage axes do not require model weights, so disabling DINOv2 only skips axes that need it.
        wanted = [a for a in wanted if a in regions.DINO_FREE_AXES]
    if not wanted or not _pending_frames(key, wanted):
        return None
    return jobs.enqueue("backfill_video_axes", {"model": key, "axes": wanted})


def run_video_axes_backfill_job(context: jobs.JobContext) -> None:
    cache = _CacheInvalidations()
    try:
        _run_video_axes_backfill_job(context, cache)
    finally:
        cache.flush()


def _run_video_axes_backfill_job(context: jobs.JobContext,
                                 cache: _CacheInvalidations) -> None:
    """Run every frame-capable axis over frames sampled before it existed.

    Deliberately the same call the sampler makes (`index_video_frame_axes`), so
    a frame filled in here is indistinguishable from one indexed at sampling
    time — two code paths both writing "the scene of this frame" would drift.

    D-6: the pixels are **re-decoded** to `frame_max_side`, never read back from
    `data/thumbs/video`. A thumbnail is a smaller second-generation JPEG, and
    these vectors go into the same space as the sampler's: one instant must not
    land somewhere else in that space because of which path reached it first.
    The price is one ffmpeg seek per frame — the whole cost of this job — so the
    ETA is measured on this machine rather than guessed (5b).
    """
    payload = context.payload
    from . import regions, video as video_mod
    from . import visual_model

    key = payload.get("model") or visual_model.active_key()
    axes = [a for a in (payload.get("axes") or list(regions.VIDEO_FRAME_AXES))
            if a in regions.VIDEO_REQUESTABLE_AXES]
    if all(a in regions.DINO_FREE_AXES for a in axes):
        key = None          # Coverage-only backfill: no need to load a ~90 MB model
    uses_sam2 = any(a in regions.VIDEO_FRAME_SAM2_AXES for a in axes)
    if uses_sam2:
        from . import sam2_seg
        if not sam2_seg.is_downloaded():
            raise RuntimeError(tr(
                "SAM2 權重尚未下載,影片幀的輪廓軸無法回填。({hf_id},約 {mb} MB)",
                hf_id=sam2_seg.MODEL['hf_id'], mb=sam2_seg.MODEL['approx_download_mb']))
    try:
        _run_video_axes_frames(context, cache, key, axes)
    finally:
        if uses_sam2:
            # Same release rule as the photo backfill (plan §3.2).
            from . import sam2_seg
            sam2_seg.unload()


def _run_video_axes_frames(context: jobs.JobContext, cache: _CacheInvalidations,
                           key: str | None, axes: list[str]) -> None:
    from . import regions, video as video_mod
    from . import visual_model
    frames = _pending_frames(key, axes)
    max_side = int(video_mod.config()["frame_max_side"])
    progress = {"phase": "video_axes", "total": len(frames), "done": 0,
                "decoded": 0, "axes": axes, "current": "",
                "scene": 0, "coverage": 0,
                "per_frame_ms": None, "eta_sec": None, "errors": [],
                "skipped": 0}
    context.report_progress(progress)
    if not frames:
        return
    if key:
        try:
            context.checkpoint()
            visual_model.load_with_progress(
                lambda info: _download_progress(context, progress, info), key=key)
            context.checkpoint()
            progress.pop("download", None)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            # Coverage axes work without DINO; scenes remain unmarked so they are picked up once the model returns.
            progress["errors"].append(
                tr("visual(DINOv2) 載入失敗,這次只算穿著程度: {reason}", reason=exc))
            key = None
    done = 0
    elapsed = 0.0
    for row in frames:
        context.checkpoint()
        video_id, ts = int(row["video_id"]), float(row["ts"])
        progress["current"] = f"{Path(row['path']).name} @ {ts:.1f}s"
        rgb = None
        started = time.monotonic()
        # The candidate list is only a snapshot.  Serialize the complete
        # decode-to-derived-write window with the same video artifact lease as
        # rebuild/clear/index jobs, then re-read both source path and frame
        # existence after acquiring it.  No SQLite transaction is held while
        # waiting for the lease.
        with artifact_leases.write(video_id, checkpoint=context.checkpoint):
            fresh = db.query(
                """SELECT v.path FROM videos v
                   JOIN video_frames f ON f.video_id=v.id AND f.ts=?
                  WHERE v.id=? AND v.missing=0 AND f.model=?
                  LIMIT 1""",
                (ts, video_id, models.primary_model()))
            if not fresh:
                progress["skipped"] += 1
            else:
                source_path = fresh[0]["path"]
                context.checkpoint()
                needs_pixels = (regions.AXIS_SCENE in axes
                                or regions.AXIS_SCENE_SAM2 in axes
                                or bool(db.query(
                                    "SELECT 1 FROM video_pose_instances "
                                    "WHERE video_id=? AND ts=? LIMIT 1",
                                    (video_id, ts))))
                if not needs_pixels:
                    rgb = Image.new("RGB", (8, 8))
                else:
                    try:
                        rgb = video_mod.extract_frame_at(source_path, ts, max_side)
                    except Exception as exc:
                        # Do NOT stamp a scan mark on decode failure: the file may be on an offline drive
                        # or still being written, so future runs should retry it (unlike "no vector").
                        progress["errors"].append(
                            tr("{name} @ {ts}s 解碼失敗: {reason}",
                               name=Path(source_path).name, ts=f"{ts:.1f}", reason=exc))
                if rgb is not None:
                    progress["decoded"] += 1
                    try:
                        context.checkpoint()
                        # The axis helper writes scan sentinels and vectors in
                        # several statements; mark the caches before entering
                        # it so a partial write followed by an exception still
                        # gets invalidated.
                        cache.video = True
                        cache.region = True
                        stored = regions.index_video_frame_axes(
                            video_id, ts, rgb, key, axes=axes)
                        progress["scene"] += stored.get(regions.AXIS_SCENE, 0)
                        progress["coverage"] += stored.get(regions.AXIS_EXPOSURE, 0)
                        for sam2_axis in regions.VIDEO_FRAME_SAM2_AXES:
                            if sam2_axis in axes:
                                progress[sam2_axis] = (progress.get(sam2_axis, 0)
                                                       + stored.get(sam2_axis, 0))
                        # The helper also records scan sentinels when no vector
                        # is produced, so both derived caches are stale after
                        # every completed frame write.
                        done += 1
                    except (jobs.JobCancelled, jobs.JobShutdownRequested):
                        raise
                    except Exception as exc:
                        progress["errors"].append(
                            f"{Path(source_path).name} @ {ts:.1f}s: {exc}")
        # Shared epilogue: failed seeks still consume time, and ETA divides by visited frames.
        # Skipping this on failure would distort per-frame cost (e.g. disconnected drive)
        # or leave the ETA stuck on "estimating...".
        elapsed += time.monotonic() - started
        progress["done"] += 1
        if progress["done"] >= ETA_SAMPLE_FRAMES:
            # Measure on this hardware before reporting an ETA.
            per_frame = elapsed / progress["done"]
            progress["per_frame_ms"] = int(per_frame * 1000)
            progress["eta_sec"] = int(per_frame * (progress["total"] - progress["done"]))
        context.report_progress(progress)
        context.checkpoint()
    if done:
        # Global-axis DINO vectors live in video_frames, not region_embeddings — that matrix has its own cache.
        cache.video = True
        cache.region = True


def run_regions_backfill_job(context: jobs.JobContext) -> None:
    cache = _CacheInvalidations()
    try:
        _run_regions_backfill_job(context, cache)
    finally:
        cache.flush()


def _run_regions_backfill_job(context: jobs.JobContext,
                              cache: _CacheInvalidations) -> None:
    """Fill in the region axes (scene, clothing, interaction, exposure) for
    pose-indexed images.

    Scene comes from the *patch tokens* of one DINOv2 forward pass with the
    person cells masked out, so it costs one forward per image and no
    pixel-level inpainting (D5). Clothing crops each person into upper and
    lower body from the stored keypoints and embeds both with DINO and CLIP
    plus a colour histogram — the expensive axis, and the reason this job is
    opt-in. Interaction is the cheapest of the three: one DINO forward over the
    union box of the closest pair of people, and only for the images that have
    such a pair (4a). Exposure is cheaper still and the only axis here that
    loads no model at all: it walks the skeleton and counts how much of each
    body region is not that person's own skin colour.

    Not producing a vector is a normal outcome (a close-up has no scene, a
    cropped-off body has no usable garment box), so images are marked as
    "looked at" by the batch itself rather than by the presence of a vector.
    """
    payload = context.payload
    from . import regions, visual_model
    key = payload.get("model") or visual_model.active_key()
    # Optional axes remain available when explicitly requested.
    axes = [a for a in (payload.get("axes") or list(regions.DEFAULT_AXES))
            if a in regions.REQUESTABLE_AXES]
    needs_model = [a for a in axes if a not in regions.DINO_FREE_AXES]
    uses_sam2 = any(a in regions.SAM2_AXES for a in axes)
    if uses_sam2:
        from . import sam2_seg
        if not sam2_seg.is_downloaded():
            raise RuntimeError(tr(
                "SAM2 權重尚未下載,輪廓軸無法回填。({hf_id},約 {mb} MB)",
                hf_id=sam2_seg.MODEL['hf_id'], mb=sam2_seg.MODEL['approx_download_mb']))
    try:
        _run_region_axes(context, cache, key, axes, needs_model)
    finally:
        if uses_sam2:
            # Plan §3.2: a finished, cancelled or shut-down job releases the
            # model it loaded. SAM2 has no idle evictor of its own (the CLIP
            # lifecycle manager does not know it exists), so without this it
            # would sit on ~460 MB of VRAM until the app closes.
            from . import sam2_seg
            sam2_seg.unload()


def _run_region_axes(context: jobs.JobContext, cache: _CacheInvalidations,
                     key: str | None, axes: list[str], needs_model: list[str]) -> None:
    from . import regions, visual_model
    if key is None:
        if needs_model:
            raise RuntimeError("DINOv2 is disabled")
        axes = [a for a in axes if a in regions.DINO_FREE_AXES]
    work = {axis: regions.pending_image_rows(axis) for axis in axes}
    total = sum(len(rows) for rows in work.values())
    progress = {"phase": f"regions:{key or 'no-model'}", "total": total, "done": 0,
                "axis": "", "stored": 0, "no_scene": 0, "no_clothing": 0,
                "no_pair": 0, "no_coverage": 0, "ambiguous": 0,
                "box_fallback_images": 0, "errors": []}
    context.report_progress(progress)
    if not total:
        return
    try:
        if needs_model:
            context.checkpoint()
            visual_model.load_with_progress(
                lambda info: _download_progress(context, progress, info),
                key=key)
        context.checkpoint()
        progress.pop("download", None)
    except (jobs.JobCancelled, jobs.JobShutdownRequested):
        raise
    except Exception as exc:
        reason = f"region model load failed: {exc}"
        progress["errors"].append(reason)
        context.report_progress(progress)
        raise RuntimeError(reason) from exc

    bs = models.batch_size_for(models.primary_model())
    clip_key = models.primary_model()
    produced = 0
    for axis, rows in work.items():
        context.checkpoint()
        progress["axis"] = axis

        def _process_region_chunk(chunk, state, axis=axis):
            nonlocal produced
            try:
                # Each batch can write vectors and its scan sentinel through
                # several SQL statements before raising, so arm invalidation
                # before calling the mutating helper.
                cache.region = True
                if axis == regions.AXIS_SCENE:
                    stored, skipped, errors = regions.index_scene_batch(chunk, key)
                    state["no_scene"] += skipped
                elif axis == regions.AXIS_SCENE_SAM2:
                    counts = regions.index_scene_sam2_batch(chunk, key)
                    stored, errors = counts["stored"], counts["errors"]
                    skipped = counts["no_scene"]
                    state["no_scene"] += skipped
                    state["ambiguous"] += counts["ambiguous"]
                    state["box_fallback_images"] += counts["fallback_images"]
                elif axis == regions.AXIS_CLOTHING_SAM2:
                    counts = regions.index_clothing_sam2_batch(chunk, key, clip_key)
                    stored, errors = counts["stored"], counts["errors"]
                    skipped = counts["no_clothing"]
                    state["no_clothing"] += skipped
                    state["ambiguous"] += counts["ambiguous"]
                    reasons = state.setdefault("refusals", {})
                    for reason, n in counts["reasons"].items():
                        reasons[reason] = reasons.get(reason, 0) + n
                elif axis == regions.AXIS_EXPOSURE_SAM2:
                    counts = regions.index_exposure_sam2_batch(chunk)
                    stored, errors = counts["stored"], counts["errors"]
                    skipped = counts["no_coverage"]
                    state["no_coverage"] += skipped
                    state["ambiguous"] += counts["ambiguous"]
                    reasons = state.setdefault("exposure_refusals", {})
                    for reason, n in counts["reasons"].items():
                        reasons[reason] = reasons.get(reason, 0) + n
                elif axis == regions.AXIS_INTERACTION:
                    stored, skipped, errors = regions.index_interaction_batch(chunk, key)
                    state["no_pair"] += skipped
                elif axis == regions.AXIS_EXPOSURE:
                    # No model key: this axis measures pixels (regions.COVER_MODEL).
                    stored, skipped, errors = regions.index_exposure_batch(chunk)
                    state["no_coverage"] += skipped
                else:
                    stored, skipped, errors = regions.index_clothing_batch(
                        chunk, key, clip_key)
                    state["no_clothing"] += skipped
                state["stored"] += stored
                produced += stored + skipped
                state["errors"].extend(errors)
            except (jobs.JobCancelled, jobs.JobShutdownRequested):
                raise
            except Exception as exc:
                state["errors"].append(f"{axis}({key}) failed: {exc}")

        util.run_resumable_batch_job(
            context, rows, bs, _process_region_chunk,
            phase="regions", progress=progress,
        )
    # Only region_embeddings changed here — clearing the CLIP/DINO image matrix
    # as well would also bump cache_generation and throw away lucky.py's
    # interest profile for nothing.
    context.checkpoint()
    cache.region = True
    if produced == 0:
        raise RuntimeError(progress["errors"][-1] if progress["errors"]
                           else f"regions({key}) backfill produced nothing")


def list_directories() -> list[dict]:
    out = []
    for d in db.query("SELECT * FROM directories ORDER BY path"):
        count = db.query(
            "SELECT COUNT(*) AS n FROM images WHERE directory_id=? AND missing=0",
            (d["id"],))[0]["n"]
        out.append({"id": d["id"], "path": d["path"], "image_count": count})
    return out


def library_stats() -> dict:
    from . import face, video

    image_counts = db.query(
        "SELECT COUNT(*) total, COUNT(indexed_at) n_indexed FROM images WHERE missing=0")[0]
    n_images, n_indexed = image_counts["total"], image_counts["n_indexed"]
    n_tags = db.query("SELECT COUNT(*) n FROM tags")[0]["n"]
    n_labels = db.query("SELECT COUNT(*) n FROM labels")[0]["n"]
    n_pose_imgs = db.query(
        "SELECT COUNT(DISTINCT image_id) n FROM pose_instances")[0]["n"]
    n_pose_frames = db.query("SELECT COUNT(*) n FROM video_pose_scans")[0]["n"]
    n_face_imgs = db.query("SELECT COUNT(DISTINCT image_id) n FROM faces")[0]["n"]
    scan = jobs.get_latest("scan_index")
    videos_on = video.is_enabled()
    n_videos = n_videos_indexed = 0
    if videos_on:
        video_counts = db.query(
            "SELECT COUNT(*) total, COUNT(indexed_at) n_indexed FROM videos WHERE missing=0")[0]
        n_videos, n_videos_indexed = video_counts["total"], video_counts["n_indexed"]
    return {
        "images": n_images,
        "indexed": n_indexed,
        "tags": n_tags,
        "labels": n_labels,
        "pose_images": n_pose_imgs,
        "pose_frames": n_pose_frames,
        "face_images": n_face_imgs,
        "persons": face.count_persons(),
        "videos_enabled": videos_on,
        "videos": n_videos,
        "videos_indexed": n_videos_indexed,
        "primary_model": models.primary_model(),
        "scan_job": scan,
        "pose_job": jobs.get_latest("pose_index"),
        "face_job": jobs.get_latest("face_index"),
        "video_job": jobs.get_latest("video_index"),
    }
