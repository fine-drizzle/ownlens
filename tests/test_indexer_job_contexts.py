"""Context and lifecycle contracts for the five indexer jobs."""

from __future__ import annotations

import inspect
import json
import threading
import time

import numpy as np
from PIL import Image

from app import indexer, models, regions, video, visual_model
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from tests.conftest import make_video, make_video_frame, unit_vec
from tests.job_context_helpers import make_runner, stop_runner as _stop, wait_state as _wait_state


INDEXER_HANDLERS = (
    indexer.run_scan_job,
    indexer.run_backfill_job,
    indexer.run_visual_backfill_job,
    indexer.run_video_axes_backfill_job,
    indexer.run_regions_backfill_job,
)


def _runner(db, kind: str, handler):
    return make_runner(db, kind, handler, lane="indexer-test")


def _insert_indexed_image(db, path, *, mtime: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (20, 30, 40)).save(path)
    db.execute(
        "INSERT INTO images(path, size, mtime, width, height, indexed_at) "
        "VALUES (?,?,?,?,?,?)",
        (str(path), path.stat().st_size, mtime, 8, 8, db.now()),
    )


def test_indexer_handlers_have_one_context_parameter():
    assert all(tuple(inspect.signature(handler).parameters) == ("context",)
               for handler in INDEXER_HANDLERS)


def test_scan_context_completes_on_real_runner_with_fake_models(
        app_db, tmp_path, monkeypatch):
    """The scan handler is invoked through a real worker/thread context."""
    from app import classifiers, collection_recommender, face, pose, video

    source = tmp_path / "empty-library"
    source.mkdir()
    app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(source), app_db.now()),
    )
    monkeypatch.setattr(video, "is_enabled", lambda: False)
    monkeypatch.setattr(models, "enabled_models", lambda: [])
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(classifiers, "rescore_all", lambda context=None: None)
    monkeypatch.setattr(collection_recommender, "reconcile_all",
                        lambda force=False: [])
    monkeypatch.setattr(pose, "config", lambda: {"auto_index": False})
    monkeypatch.setattr(face, "is_enabled", lambda: False)

    runner = _runner(app_db, "scan_index", indexer.run_scan_job)
    job_id = runner.enqueue("scan_index")
    runner.start()
    try:
        assert _wait_state(app_db, job_id, "done")
        row = app_db.query("SELECT progress FROM jobs WHERE id=?", (job_id,))[0]
        assert json.loads(row["progress"])["phase"] == "done"
    finally:
        _stop(runner)


def test_visual_backfill_shutdown_checkpoint_requeues_on_real_runner(
        app_db, tmp_path, monkeypatch):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _insert_indexed_image(app_db, first)
    _insert_indexed_image(app_db, second)

    key = visual_model.DEFAULT_VISUAL_MODEL
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    monkeypatch.setattr(visual_model, "active_key", lambda: key)
    monkeypatch.setattr(visual_model, "load_with_progress",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(models, "batch_size_for", lambda _key: 1)

    def fake_embed(images, *, key=None):
        if calls["count"] == 0:
            entered.set()
            assert release.wait(3)
        calls["count"] += 1
        return np.ones((len(images), 4), dtype=np.float32)

    monkeypatch.setattr(visual_model, "embed_images", fake_embed)
    invalidated = []
    monkeypatch.setattr(indexer, "invalidate_embedding_cache",
                        lambda: invalidated.append("embedding"))
    runner = _runner(app_db, "backfill_visual", indexer.run_visual_backfill_job)
    job_id = runner.enqueue("backfill_visual", {"model": key})
    runner.start()
    try:
        assert entered.wait(2)
        runner.request_stop("shutdown")
        release.set()
        assert _wait_state(app_db, job_id, "queued")
        assert invalidated == ["embedding"]
    finally:
        _stop(runner)


def test_visual_backfill_user_cancel_is_cancelled_on_real_runner(
        app_db, tmp_path, monkeypatch):
    source = tmp_path / "cancel.png"
    _insert_indexed_image(app_db, source)
    key = visual_model.DEFAULT_VISUAL_MODEL
    entered = threading.Event()
    release = threading.Event()

    monkeypatch.setattr(visual_model, "active_key", lambda: key)
    monkeypatch.setattr(visual_model, "load_with_progress",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(models, "batch_size_for", lambda _key: 1)

    def fake_embed(images, *, key=None):
        entered.set()
        assert release.wait(3)
        return np.ones((len(images), 4), dtype=np.float32)

    monkeypatch.setattr(visual_model, "embed_images", fake_embed)
    invalidated = []
    monkeypatch.setattr(indexer, "invalidate_embedding_cache",
                        lambda: invalidated.append("embedding"))
    runner = _runner(app_db, "backfill_visual", indexer.run_visual_backfill_job)
    job_id = runner.enqueue("backfill_visual", {"model": key})
    runner.start()
    try:
        assert entered.wait(2)
        assert runner.cancel(job_id)
        release.set()
        assert _wait_state(app_db, job_id, "cancelled")
        assert invalidated == ["embedding"]
    finally:
        _stop(runner)


def test_video_axes_lease_revalidates_after_snapshot_before_clear(
        app_db, tmp_path, monkeypatch):
    """A clear racing a queued frame cannot leave a derived orphan behind."""
    monkeypatch.setattr(artifact_leases, "manager", ArtifactLeaseManager())
    video_id = make_video(app_db, str(tmp_path / "source.mp4"))
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    app_db.execute(
        "INSERT INTO video_pose_instances"
        "(video_id, ts, person_idx, bbox, kp2d, desc2d, desc2d_mirror, conf2d, quality2d) "
        "VALUES (?,?,0,'[0,0,1,1]',?,?,?,?,1.0)",
        (video_id, 1.0, b"", b"", b"", b""),
    )
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(
        indexer, "_pending_frames",
        lambda key, axes: [{"video_id": video_id, "ts": 1.0,
                            "path": "stale-snapshot-path.mp4"}],
    )
    entered = threading.Event()
    release = threading.Event()
    clear_done = threading.Event()

    def fake_extract(path, ts, max_side):
        assert path == str(tmp_path / "source.mp4")
        entered.set()
        assert release.wait(3)
        return Image.new("RGB", (8, 8), (50, 60, 70))

    monkeypatch.setattr(video, "extract_frame_at", fake_extract)

    def fake_index(video_id_arg, ts, rgb, key, *, axes):
        app_db.execute(
            "INSERT OR REPLACE INTO video_axis_scans(video_id, ts, axis, scanned_at) "
            "VALUES (?,?,?,?)",
            (video_id_arg, ts, regions.AXIS_EXPOSURE, app_db.now()),
        )
        return {regions.AXIS_EXPOSURE: 1}

    monkeypatch.setattr(regions, "index_video_frame_axes", fake_index)
    runner = _runner(app_db, "backfill_video_axes",
                     indexer.run_video_axes_backfill_job)
    job_id = runner.enqueue(
        "backfill_video_axes",
        {"model": None, "axes": [regions.AXIS_EXPOSURE]},
    )
    runner.start()
    clear_thread = threading.Thread(
        target=lambda: (video.purge_video_derived(video_id), clear_done.set()),
        daemon=True,
    )
    try:
        assert entered.wait(2)
        clear_thread.start()
        assert not clear_done.wait(0.15)
        release.set()
        assert _wait_state(app_db, job_id, "done")
        clear_thread.join(3)
        assert clear_done.is_set()
        assert app_db.query(
            "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=?",
            (video_id,),
        )[0]["c"] == 0
    finally:
        release.set()
        clear_thread.join(3)
        _stop(runner)


def test_video_axes_shutdown_after_frame_write_invalidates_search_caches(
        app_db, tmp_path, monkeypatch):
    video_id = make_video(app_db, str(tmp_path / "source.mp4"))
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    app_db.execute(
        "INSERT INTO video_pose_instances"
        "(video_id, ts, person_idx, bbox, kp2d, desc2d, desc2d_mirror, conf2d, quality2d) "
        "VALUES (?,?,0,'[0,0,1,1]',?,?,?,?,1.0)",
        (video_id, 1.0, b"", b"", b"", b""),
    )
    make_video_frame(app_db, video_id, 2.0, unit_vec(4, 1))
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(
        indexer, "_pending_frames",
        lambda key, axes: [
            {"video_id": video_id, "ts": 1.0, "path": "source.mp4"},
            {"video_id": video_id, "ts": 2.0, "path": "source.mp4"},
        ],
    )
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    monkeypatch.setattr(video, "extract_frame_at",
                        lambda path, ts, max_side: Image.new("RGB", (8, 8)))

    def fake_index(video_id_arg, ts, rgb, key, *, axes):
        app_db.execute(
            "INSERT OR REPLACE INTO video_axis_scans(video_id, ts, axis, scanned_at) "
            "VALUES (?,?,?,?)",
            (video_id_arg, ts, regions.AXIS_EXPOSURE, app_db.now()),
        )
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            assert release.wait(3)
        return {regions.AXIS_EXPOSURE: 1}

    monkeypatch.setattr(regions, "index_video_frame_axes", fake_index)
    invalidated = []
    monkeypatch.setattr(indexer, "invalidate_video_cache",
                        lambda: invalidated.append("video"))
    monkeypatch.setattr(indexer, "invalidate_region_cache",
                        lambda: invalidated.append("region"))
    runner = _runner(app_db, "backfill_video_axes",
                     indexer.run_video_axes_backfill_job)
    job_id = runner.enqueue(
        "backfill_video_axes",
        {"model": None, "axes": [regions.AXIS_EXPOSURE]},
    )
    runner.start()
    try:
        assert entered.wait(2)
        runner.request_stop("shutdown")
        release.set()
        assert _wait_state(app_db, job_id, "queued")
        assert invalidated == ["video", "region"]
        assert app_db.query(
            "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=?",
            (video_id,),
        )[0]["c"] == 1
    finally:
        release.set()
        _stop(runner)


def test_regions_cancel_after_batch_write_invalidates_region_cache(
        app_db, tmp_path, monkeypatch):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _insert_indexed_image(app_db, first)
    _insert_indexed_image(app_db, second)
    image_rows = [
        {"id": row["id"], "path": row["path"]}
        for row in app_db.query("SELECT id, path FROM images ORDER BY id")
    ]
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(regions, "pending_image_rows",
                        lambda axis: image_rows if axis == regions.AXIS_EXPOSURE else [])
    monkeypatch.setattr(models, "batch_size_for", lambda _key: 1)
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def fake_exposure(rows):
        app_db.execute(
            "INSERT OR REPLACE INTO region_embeddings(scope, ref_id, space, model, vector) "
            "VALUES (?,?,?,?,?)",
            (regions.SCOPE_IMAGE, rows[0]["id"], regions.COVER_SPACE,
             regions.COVER_MODEL, unit_vec(4, 0).tobytes()),
        )
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            assert release.wait(3)
        return 1, 0, []

    monkeypatch.setattr(regions, "index_exposure_batch", fake_exposure)
    invalidated = []
    monkeypatch.setattr(indexer, "invalidate_region_cache",
                        lambda: invalidated.append("region"))
    runner = _runner(app_db, "backfill_regions", indexer.run_regions_backfill_job)
    job_id = runner.enqueue(
        "backfill_regions",
        {"model": None, "axes": [regions.AXIS_EXPOSURE]},
    )
    runner.start()
    try:
        assert entered.wait(2)
        assert runner.cancel(job_id)
        release.set()
        assert _wait_state(app_db, job_id, "cancelled")
        assert invalidated == ["region"]
        assert app_db.query("SELECT COUNT(*) c FROM region_embeddings")[0]["c"] == 1
    finally:
        release.set()
        _stop(runner)
