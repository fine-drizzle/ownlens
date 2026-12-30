"""Immich-style job control: per-lane pause that parks a running job back in
the queue, and the nightly schedule."""

from __future__ import annotations

import datetime as dt
import threading
import time

from app import job_schedule, jobs
from app.infrastructure.jobs import JobRunner
from tests.test_jobs_runner_lifecycle import TEST_LANES, ThreadDb, state, stop, wait_until


def test_pausing_a_lane_parks_its_running_job_and_leaves_other_lanes_alone(tmp_path):
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    paused: set[str] = set()
    steps = {"n": 0}
    finished = threading.Event()
    other_ran = threading.Event()

    def long_handler(ctx):
        while steps["n"] < 40:
            ctx.checkpoint()
            steps["n"] += 1          # resumable: continues where it stopped
            time.sleep(0.01)
        finished.set()

    runner = JobRunner(
        {"scan_index": long_handler, "video_index": lambda _ctx: other_ran.set()},
        max_parallel_jobs=3, db_module=db,
        lane_for=lambda kind: TEST_LANES.get(kind, "general"),
        error_formatter=str, paused_lanes=lambda: frozenset(paused))
    job = db.insert("scan_index")
    runner.start()
    try:
        assert wait_until(lambda: steps["n"] >= 3)
        paused.add("library")
        assert wait_until(lambda: state(db, job) == "queued")
        parked_at = steps["n"]
        assert runner.get(job)["paused"] is True

        # Another lane keeps working while "library" is paused.
        other = db.insert("video_index")
        runner.wake()
        assert other_ran.wait(2) and wait_until(lambda: state(db, other) == "done")
        time.sleep(0.3)
        assert state(db, job) == "queued" and steps["n"] == parked_at

        paused.discard("library")
        runner.wake()
        assert finished.wait(3) and wait_until(lambda: state(db, job) == "done")
        assert steps["n"] == 40
    finally:
        stop(runner)


def test_pausing_lane_after_acquire_slot_does_not_kill_worker(tmp_path):
    """Regression test: pausing a lane between _acquire_slot and job claim must not
    raise TypeError on self._paused_lanes or kill the lane worker."""
    db = ThreadDb(tmp_path / "jobs.sqlite3")
    paused: set[str] = set()
    ran = threading.Event()
    paused_mid_claim = threading.Event()

    runner = JobRunner(
        {"scan_index": lambda _ctx: ran.set()},
        max_parallel_jobs=1,
        db_module=db,
        lane_for=lambda kind: TEST_LANES.get(kind, "general"),
        error_formatter=str,
        paused_lanes=lambda: frozenset(paused),
    )
    orig_acquire = runner._acquire_slot

    def pause_once_on_acquire():
        ok = orig_acquire()
        if ok and not paused_mid_claim.is_set():
            paused.add("library")
            paused_mid_claim.set()
        return ok

    runner._acquire_slot = pause_once_on_acquire
    job = db.insert("scan_index")
    runner.start()
    try:
        assert paused_mid_claim.wait(3)
        time.sleep(0.15)
        assert runner.active_worker_count >= 1
        assert state(db, job) == "queued"
        assert not ran.is_set()

        paused.discard("library")
        runner.wake()
        assert ran.wait(3) and wait_until(lambda: state(db, job) == "done")
    finally:
        stop(runner)


def test_paused_lanes_are_persisted_and_validated(app_db):
    assert jobs.paused_lanes() == frozenset()
    assert jobs.set_paused(["ocr", "nope"], True) == frozenset({"ocr"})
    assert app_db.get_setting(jobs.PAUSED_SETTING) == '["ocr"]'
    assert jobs.set_paused(jobs.ALL_LANES, True) == frozenset(jobs.ALL_LANES)
    assert jobs.set_paused(["ocr"], False) == frozenset(jobs.ALL_LANES) - {"ocr"}
    rows = {r["lane"]: r for r in jobs.lane_summary()}
    assert rows["library"]["paused"] is True and rows["ocr"]["paused"] is False


def test_paused_lanes_cold_read_does_not_clobber_concurrent_set_paused(app_db, monkeypatch):
    """Regression test: a cold paused_lanes() read racing with set_paused() must not
    overwrite _paused_cache with stale empty state after set_paused() commits."""
    with jobs._paused_lock:
        jobs._paused_cache.update(path=None, lanes=frozenset())

    orig_get_setting = app_db.get_setting
    entered_get = threading.Event()
    proceed_get = threading.Event()

    def paused_on_first_read(key, default=None):
        val = orig_get_setting(key, default)
        if key == jobs.PAUSED_SETTING and not entered_get.is_set():
            entered_get.set()
            assert proceed_get.wait(2)
        return val

    monkeypatch.setattr(app_db, "get_setting", paused_on_first_read)
    reader = threading.Thread(target=jobs.paused_lanes, name="paused-lanes-reader")
    reader.start()
    try:
        assert entered_get.wait(2)
        assert jobs.set_paused(["ocr"], True) == frozenset({"ocr"})
    finally:
        proceed_get.set()
        reader.join(2)
        assert not reader.is_alive()

    assert jobs.paused_lanes() == frozenset({"ocr"})


def _nightly(**kw):
    return job_schedule.NightlySettings(enabled=True, start="03:00", **kw)


def test_nightly_is_due_once_per_slot_and_only_catches_up_briefly():
    n = _nightly()
    at = lambda h, m=0, d=10: dt.datetime(2026, 9, d, h, m)
    assert not job_schedule.is_due(at(2, 59), n, None)
    assert job_schedule.is_due(at(3, 0), n, None)
    assert not job_schedule.is_due(at(3, 30), n, at(3, 0))           # already ran tonight
    assert job_schedule.is_due(at(3, 0, d=11), n, at(3, 0))          # tomorrow's slot
    assert job_schedule.is_due(at(8, 59), n, at(3, 0, d=9))          # woke up late: catch up
    assert not job_schedule.is_due(at(9, 0), n, at(3, 0, d=9))       # too late: wait for tomorrow
    assert not job_schedule.is_due(at(3, 0), job_schedule.NightlySettings(), None)   # off by default
    late = job_schedule.NightlySettings(enabled=True, start="23:30")
    assert job_schedule.is_due(at(1, 0, d=11), late, at(23, 30, d=9))   # slot crosses midnight


def test_schedule_validation():
    import pytest
    with pytest.raises(Exception):
        job_schedule.NightlySettings(start="25:00")
    assert job_schedule.NightlySettings(start="3:05").start == "03:05"


def test_nightly_run_scans_and_tops_up_only_built_indexes(app_db, monkeypatch):
    from app import indexer
    started = []
    monkeypatch.setattr(indexer, "start_scan", lambda: started.append("scan") or 11)
    monkeypatch.setattr(job_schedule, "missing_indexes", lambda: [
        {"key": "ocr", "label": "圖中文字", "pending": 5, "start": lambda: started.append("ocr") or 12}])
    job_schedule.save(job_schedule.ScheduleSettings(nightly=_nightly()))
    now = dt.datetime(2026, 9, 10, 3, 1)
    got = job_schedule.tick(now)
    assert started == ["scan", "ocr"]
    assert [q["job_id"] for q in got["queued"]] == [11, 12]
    assert job_schedule.tick(now + dt.timedelta(minutes=5)) is None      # once per night
    assert started == ["scan", "ocr"]


def test_missing_indexes_skips_indexes_never_built(app_db, monkeypatch):
    from app import ocr, ocr_index
    monkeypatch.setattr(ocr, "is_downloaded", lambda: True)
    monkeypatch.setattr(ocr_index, "status", lambda: {"images": {"done": 0, "pending": 9}, "frames": {"done": 0, "pending": 0}})
    assert "ocr" not in [m["key"] for m in job_schedule.missing_indexes()]
    monkeypatch.setattr(ocr_index, "status", lambda: {"images": {"done": 3, "pending": 9}, "frames": {"done": 0, "pending": 0}})
    assert "ocr" in [m["key"] for m in job_schedule.missing_indexes()]


def test_missing_indexes_embedding_backfills_follow_enabled_models_and_dino(app_db, monkeypatch):
    from app import indexer, models, visual_model
    monkeypatch.setattr(models, "enabled_models", lambda: ["a", "b"])
    monkeypatch.setattr(visual_model, "active_key", lambda: "dino")
    pend = {"a": 0, "b": 7, "dino": 3}
    monkeypatch.setattr(indexer, "pending_embeddings", lambda key: pend[key])
    calls = []
    monkeypatch.setattr(indexer, "start_model_backfill", lambda key: calls.append(("model", key)) or 1)
    monkeypatch.setattr(indexer, "start_visual_backfill", lambda key=None: calls.append(("visual", key)) or 2)
    got = {m["key"]: m for m in job_schedule.missing_indexes()}
    assert "model:a" not in got and got["model:b"]["pending"] == 7 and got["visual"]["pending"] == 3
    got["model:b"]["start"]()
    got["visual"]["start"]()
    assert calls == [("model", "b"), ("visual", "dino")]
    monkeypatch.setattr(visual_model, "active_key", lambda: None)      # DINO disabled
    assert "visual" not in [m["key"] for m in job_schedule.missing_indexes()]


def test_pending_embeddings_counts_indexed_photos_without_that_model(app_db):
    from app import db, indexer
    db.execute("INSERT INTO directories(path, added_at) VALUES ('d', 't')")
    d = db.query("SELECT id FROM directories")[0]["id"]
    for i in (1, 2):
        db.execute("INSERT INTO images(id, directory_id, path, missing, indexed_at) VALUES (?,?,?,0,'t')",
                   (i, d, f"p{i}"))
    db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (1, 'm', x'00')")
    assert indexer.pending_embeddings("m") == 1
    assert indexer.pending_embeddings("other") == 2


def test_missing_indexes_pose_needs_model_and_a_built_index(app_db, monkeypatch):
    from app import pose
    stat = {"images": {"done": 3, "pending": 2}, "frames": {"done": 0, "pending": 4}}
    monkeypatch.setattr(pose, "status", lambda: stat)
    monkeypatch.setattr(pose, "model_ready", lambda variant=None: False)
    assert "pose" not in [m["key"] for m in job_schedule.missing_indexes()]
    monkeypatch.setattr(pose, "model_ready", lambda variant=None: True)
    got = {m["key"]: m for m in job_schedule.missing_indexes()}
    assert got["pose"]["pending"] == 6
    stat["images"]["done"] = 0
    assert "pose" not in [m["key"] for m in job_schedule.missing_indexes()]


def test_missing_indexes_chapters_for_videos_without_them(app_db, monkeypatch):
    from app import chapters, video
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    monkeypatch.setattr(chapters, "status", lambda model=None: {"done": 0, "pending": 3})
    got = {m["key"]: m for m in job_schedule.missing_indexes()}
    assert got["chapters"]["pending"] == 3
    monkeypatch.setattr(chapters, "status", lambda model=None: {"done": 5, "pending": 0})
    assert "chapters" not in [m["key"] for m in job_schedule.missing_indexes()]


def test_pose_and_chapters_status_count_real_rows(app_db):
    from app import chapters, pose
    assert pose.status() == {"images": {"done": 0, "pending": 0},
                             "frames": {"done": 0, "pending": 0}}
    assert chapters.status() == {"done": 0, "pending": 0}


def test_missing_indexes_binds_each_top_up_to_its_own_axes(app_db, monkeypatch):
    """Both photo and video-frame sections use `axes`: the photo lambda must not
    late-bind to the video list — an empty video axis list would make
    start_regions_backfill treat it as 'all axes'."""
    from app import indexer, regions, video
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    monkeypatch.setattr(regions, "status", lambda: {"spaces": {
        regions.AXIS_SCENE: {"indexed": 4, "pending": 2, "label": "場景"},
        regions.AXIS_CLOTHING: {"indexed": 0, "pending": 6, "label": "衣著"}}})
    monkeypatch.setattr(regions, "video_frame_status", lambda: {"spaces": {
        regions.AXIS_EXPOSURE: {"indexed": 0, "pending": 9}}})
    calls = []
    monkeypatch.setattr(indexer, "start_regions_backfill",
                        lambda axes=None: calls.append(("photo", axes)) or 1)
    monkeypatch.setattr(indexer, "start_video_axes_backfill",
                        lambda axes=None: calls.append(("video", axes)) or 2)
    for item in job_schedule.missing_indexes():
        if item["key"] in ("regions", "video_axes"):
            item["start"]()
    assert calls == [("photo", [regions.AXIS_SCENE])]


def test_job_control_api(api_client, app_db):
    r = api_client.post("/api/jobs/pause", json={"lanes": ["ocr"]})
    assert r.status_code == 200 and r.json()["paused_lanes"] == ["ocr"]
    assert api_client.post("/api/jobs/pause", json={"lanes": ["bogus"]}).status_code == 400
    assert set(api_client.post("/api/jobs/pause").json()["paused_lanes"]) == set(jobs.ALL_LANES)
    assert api_client.post("/api/jobs/resume").json()["paused_lanes"] == []

    r = api_client.put("/api/jobs/schedule", json={"nightly": {"enabled": True, "start": "02:30"}})
    assert r.status_code == 200 and r.json()["nightly"]["start"] == "02:30"
    assert r.json()["next_run"] is not None
    assert api_client.put("/api/jobs/schedule", json={"nightly": {"start": "99:00"}}).status_code == 400
    control = api_client.get("/api/jobs/control").json()
    assert control["nightly"]["enabled"] is True and "lanes" in control and "missing" in control


def test_mode_drives_nightly_after_scan_and_ocr(app_db, monkeypatch):
    """Three-way new-files mode: drives nightly toggle, post-scan top-up, and auto OCR."""
    from app import ocr_index
    started = []
    monkeypatch.setattr(job_schedule, "missing_indexes", lambda: [
        {"key": "ocr", "label": "圖中文字", "pending": 5, "start": lambda: started.append("ocr") or 12}])
    # No explicit mode: legacy behavior (infer from nightly toggle, OCR reads its own flag, no post-scan top-up).
    assert job_schedule.load().effective_mode() == "manual"
    assert job_schedule.ocr_follows_new_files() is None and ocr_index.auto_enabled()
    assert job_schedule.after_scan() == [] and started == []

    saved = job_schedule.save(job_schedule.ScheduleSettings(mode="instant", nightly=_nightly()))
    assert saved.nightly.enabled is False and job_schedule.load().effective_mode() == "instant"
    assert ocr_index.auto_enabled() is True
    assert job_schedule.after_scan() == [{"key": "ocr", "job_id": 12}]

    job_schedule.save(job_schedule.ScheduleSettings(mode="nightly"))
    assert job_schedule.load().nightly.enabled is True
    assert ocr_index.auto_enabled() is False and job_schedule.after_scan() == []

    job_schedule.save(job_schedule.ScheduleSettings(mode="manual", nightly=_nightly()))
    assert job_schedule.load().nightly.enabled is False and ocr_index.auto_enabled() is False


def test_schedule_api_mode(api_client, app_db):
    r = api_client.put("/api/jobs/schedule", json={"mode": "nightly"})
    assert r.status_code == 200 and r.json()["mode"] == "nightly" and r.json()["nightly"]["enabled"] is True
    # Updating time alone preserves the mode.
    r = api_client.put("/api/jobs/schedule", json={"nightly": {"start": "04:15", "scan": True, "missing": True}})
    assert r.json()["mode"] == "nightly" and r.json()["nightly"]["start"] == "04:15"
    assert api_client.put("/api/jobs/schedule", json={"mode": "sometimes"}).status_code == 400
    # Legacy direct toggle of nightly reverts to no explicit mode.
    r = api_client.put("/api/jobs/schedule", json={"nightly": {"enabled": False}})
    assert r.json()["mode"] == "manual" and r.json()["nightly"]["enabled"] is False


def test_index_status_routes(api_client, app_db):
    assert set(api_client.get("/api/pose/status").json()) >= {"images", "frames", "model_ready"}
    assert set(api_client.get("/api/videos/chapters/status").json()) == {"done", "pending"}
    assert api_client.get("/api/moments/sync/status").json() == {"total": 0, "pending": 0}
