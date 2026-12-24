"""Moment sync: full-size keep copies, searchable moment frames, export and cover frames.

Synthetic data only: no real models and no ffmpeg (``_extract_jpeg`` is replaced).
"""
import io
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app import (collections, frame_capture, models, moment_sync, pose, regions, search,
                 video as video_mod, video_bookmarks)
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from conftest import make_video, make_video_frame, unit_vec

DIM = 512
FAKE_JPEG = b"\xff\xd8fake-jpeg"


def real_jpeg(color=(10, 120, 200), size=(64, 48)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "JPEG")
    return out.getvalue()


@pytest.fixture(autouse=True)
def fresh_lease_manager(monkeypatch):
    monkeypatch.setattr(artifact_leases, "manager", ArtifactLeaseManager())


@pytest.fixture
def fake_extract(monkeypatch):
    calls = []

    def _fake(path, ts, max_side, quality):
        calls.append((path, ts, max_side))
        return FAKE_JPEG
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", _fake)
    return calls


@pytest.fixture
def videos_on(monkeypatch):
    monkeypatch.setattr(video_mod, "is_enabled", lambda: True)


def make_original(db, tmp_path, name="a.mp4", data=b"synthetic original", duration=100,
                  indexed=True, subdir=None):
    folder = tmp_path / subdir if subdir else tmp_path
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / name
    source.write_bytes(data)
    vid = make_video(db, str(source))
    stat = source.stat()
    db.execute("UPDATE videos SET size=?,mtime=?,duration=?,indexed_at=? WHERE id=?",
               (stat.st_size, stat.st_mtime, duration, db.now() if indexed else None, vid))
    return vid, source


def fake_context():
    progress = []
    ctx = SimpleNamespace(job_id=1, payload={}, report_progress=progress.append,
                          checkpoint=lambda: None)
    return ctx, progress


# ---------- 1. plan ----------

def test_plan_decides_which_moments_need_frames_and_keeps(app_db, tmp_path):
    db = app_db
    vid, _ = make_original(db, tmp_path, "indexed.mp4")
    for ts in (10.0, 20.0, 30.0):
        video_bookmarks.save(vid, ts)
    make_video_frame(db, vid, 20.05, unit_vec(DIM, 0))          # sampler frame within 0.1s
    make_video_frame(db, vid, 30.05, unit_vec(DIM, 1))          # reference-only frame within 0.1s
    db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
               (vid, 30.05, db.now()))
    unindexed, _ = make_original(db, tmp_path, "unindexed.mp4", indexed=False)
    video_bookmarks.save(unindexed, 5.0)
    stale, stale_source = make_original(db, tmp_path, "stale.mp4")
    video_bookmarks.save(stale, 7.0)
    stale_source.write_bytes(b"replaced with a different size so the signature changes")

    p = moment_sync.plan()
    assert (vid, 10.0) in p["frames"]
    assert (vid, 20.0) not in p["frames"]           # a searchable frame is already there
    assert (vid, 30.0) in p["frames"]               # a reference frame is not searchable
    assert not any(v == unindexed for v, _ in p["frames"])
    assert not any(v == stale for v, _ in p["frames"])
    keep_keys = {(m["video_id"], m["ts"]) for m in p["keeps"]}
    assert {(vid, 10.0), (vid, 20.0), (vid, 30.0), (unindexed, 5.0)} <= keep_keys
    assert not any(v == stale for v, _ in keep_keys)    # not live: nothing to copy
    assert p["demote"] == [] and p["gone"] == []


# ---------- 2. run_job ----------

def test_run_job_writes_keep_and_captures_the_missing_frame(app_db, tmp_path, monkeypatch,
                                                            fake_extract, videos_on):
    vid, _ = make_original(app_db, tmp_path)
    moment = video_bookmarks.save(vid, 12.4)
    captures = []

    def fake_capture(video_id, ts, *, reference=True):
        captures.append((video_id, ts, reference))
        return {"ts": ts, "created": True, "reference": reference, "errors": []}
    monkeypatch.setattr(frame_capture, "capture", fake_capture)

    ctx, progress = fake_context()
    moment_sync.run_job(ctx)

    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    keep = video_bookmarks.keep_path(vid, 12400, signature)
    assert keep.is_file() and keep.read_bytes() == FAKE_JPEG
    assert captures == [(vid, 12.4, False)]
    assert progress[-1]["phase"] == "done"
    assert progress[-1]["keeps"] == 1 and progress[-1]["frames"] == 1
    assert moment["id"]


def test_run_job_skips_frames_while_videos_are_disabled(app_db, tmp_path, monkeypatch, fake_extract):
    vid, _ = make_original(app_db, tmp_path)
    video_bookmarks.save(vid, 3.0)
    monkeypatch.setattr(video_mod, "is_enabled", lambda: False)
    monkeypatch.setattr(frame_capture, "capture",
                        lambda *a, **k: pytest.fail("capture must not run while videos are off"))
    ctx, _progress = fake_context()
    moment_sync.run_job(ctx)
    assert video_bookmarks._keeps_at(vid, 3000)          # the copy is still made


# ---------- 3. frame_capture reference=False ----------

def test_capture_non_reference_promotes_a_snapped_reference_frame(app_db, tmp_path, videos_on):
    db = app_db
    vid, _ = make_original(db, tmp_path)
    make_video_frame(db, vid, 10.0, unit_vec(DIM, 0))
    db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
               (vid, 10.0, db.now()))
    result = frame_capture.capture(vid, 10.04, reference=False)
    assert result["created"] is False and result["ts"] == 10.0 and result["reference"] is False
    assert not db.query("SELECT 1 FROM reference_frames WHERE video_id=?", (vid,))
    assert db.query("SELECT 1 FROM moment_frames WHERE video_id=? AND ts=10.0", (vid,))


def _stub_pipeline(monkeypatch):
    monkeypatch.setattr(video_mod, "extract_frame_at",
                        lambda path, ts, max_side: Image.new("RGB", (16, 16), (100, 110, 120)))
    monkeypatch.setattr(models, "embed_images", lambda key, imgs: [unit_vec(DIM, 3)])
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: None)
    monkeypatch.setattr(regions, "index_video_frame_axes", lambda *a, **k: {})


def test_capture_non_reference_records_a_moment_frame_not_a_reference(app_db, tmp_path,
                                                                      videos_on, monkeypatch):
    db = app_db
    vid, _ = make_original(db, tmp_path)
    _stub_pipeline(monkeypatch)
    result = frame_capture.capture(vid, 42.0, reference=False)
    assert result["created"] is True and result["reference"] is False
    assert db.query("SELECT 1 FROM moment_frames WHERE video_id=? AND ts=42.0", (vid,))
    assert not db.query("SELECT 1 FROM reference_frames")
    assert db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=42.0", (vid,))
    # The default is still a throwaway reference frame.
    other = frame_capture.capture(vid, 50.0)
    assert other["reference"] is True
    assert db.query("SELECT 1 FROM reference_frames WHERE video_id=? AND ts=50.0", (vid,))


# ---------- 4. demote / gone ----------

def test_removed_moment_frame_is_demoted_to_a_reference_frame(app_db, tmp_path):
    db = app_db
    vid, _ = make_original(db, tmp_path)
    moment = video_bookmarks.save(vid, 10.0)
    make_video_frame(db, vid, 10.0, unit_vec(DIM, 0))
    db.execute("INSERT INTO moment_frames(video_id, ts, created_at) VALUES (?,?,?)",
               (vid, 10.0, db.now()))
    assert moment_sync.plan()["demote"] == []           # still backed by the moment

    video_bookmarks.remove(vid, moment["id"])
    assert moment_sync.plan()["demote"] == [(vid, 10.0)]

    assert frame_capture.demote(vid, 10.0) is True
    assert not db.query("SELECT 1 FROM moment_frames")
    assert db.query("SELECT 1 FROM reference_frames WHERE video_id=? AND ts=10.0", (vid,))
    assert frame_capture.demote(vid, 10.0) is False     # nothing left to demote
    assert moment_sync.plan()["demote"] == []


def test_moment_frame_whose_frame_row_is_gone_is_cleaned_up(app_db, tmp_path, videos_on):
    db = app_db
    vid, _ = make_original(db, tmp_path)
    db.execute("INSERT INTO moment_frames(video_id, ts, created_at) VALUES (?,?,?)",
               (vid, 8.0, db.now()))
    assert moment_sync.plan()["gone"] == [(vid, 8.0)]
    ctx, _progress = fake_context()
    moment_sync.run_job(ctx)
    assert not db.query("SELECT 1 FROM moment_frames")


# ---------- 5. scheduling ----------

def test_schedule_enqueues_once_while_one_is_queued(app_db):
    first = moment_sync.schedule()
    assert isinstance(first, int)
    assert moment_sync.schedule() is None
    rows = app_db.query("SELECT state FROM jobs WHERE kind='moment_sync'")
    assert [r["state"] for r in rows] == ["queued"]
    # A running pass may have read the state before this change: queue another one.
    app_db.execute("UPDATE jobs SET state='running' WHERE id=?", (first,))
    assert isinstance(moment_sync.schedule(), int)
    assert app_db.query("SELECT COUNT(*) n FROM jobs WHERE kind='moment_sync'")[0]["n"] == 2


def test_saving_a_moment_through_the_api_enqueues_a_sync(app_db, api_client, tmp_path):
    vid, _ = make_original(app_db, tmp_path)
    assert not app_db.query("SELECT 1 FROM jobs WHERE kind='moment_sync'")
    assert api_client.post(f"/api/videos/{vid}/bookmarks", json={"ts": 4.0}).status_code == 200
    assert app_db.query("SELECT COUNT(*) n FROM jobs WHERE kind='moment_sync' AND state='queued'"
                        )[0]["n"] == 1
    # Saving the same moment again changes nothing and queues nothing more.
    api_client.post(f"/api/videos/{vid}/bookmarks", json={"ts": 4.0})
    assert app_db.query("SELECT COUNT(*) n FROM jobs WHERE kind='moment_sync'")[0]["n"] == 1


def test_schedule_if_needed_is_quiet_when_nothing_is_out_of_line(app_db):
    assert moment_sync.schedule_if_needed() is None
    assert not app_db.query("SELECT 1 FROM jobs")


# ---------- 6. keep copy outlives the original ----------

def test_keep_copy_survives_the_original_disappearing(app_db, tmp_path, monkeypatch):
    vid, source = make_original(app_db, tmp_path, "gone.mp4")
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", lambda *a: real_jpeg())
    video_bookmarks.save(vid, 5.0)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    keep = video_bookmarks.ensure_keep(vid, 5000, signature)
    assert keep and keep.is_file()
    source.unlink()

    thumb = video_bookmarks.moment_thumbnail(vid, 5000)
    assert thumb.is_file() and thumb.read_bytes().startswith(b"\xff\xd8")
    data, name = video_bookmarks.moment_frame(vid, 5000)
    assert data == keep.read_bytes() and name.endswith("00m05s000.jpg")


def test_moment_frame_prefers_the_copy_after_the_original_is_replaced(app_db, tmp_path, monkeypatch):
    vid, source = make_original(app_db, tmp_path)
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", lambda *a: b"\xff\xd8original-copy")
    video_bookmarks.save(vid, 5.0)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    video_bookmarks.ensure_keep(vid, 5000, signature)
    source.write_bytes(b"a replacement original of another size")
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg",
                        lambda *a: pytest.fail("must not re-extract from the replaced original"))
    assert video_bookmarks.moment_frame(vid, 5000)[0] == b"\xff\xd8original-copy"


def test_moment_thumbnail_uses_the_copy_when_the_original_is_replaced(app_db, tmp_path, monkeypatch):
    vid, source = make_original(app_db, tmp_path)
    old_color = (200, 10, 10)
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", lambda *a: real_jpeg(old_color))
    video_bookmarks.save(vid, 5.0)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    video_bookmarks.ensure_keep(vid, 5000, signature)
    source.write_bytes(b"a replacement original of another size")
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", lambda *a: real_jpeg((10, 10, 200)))
    thumb = video_bookmarks.moment_thumbnail(vid, 5000)
    r, _g, b = Image.open(thumb).convert("RGB").getpixel((5, 5))
    assert r > b                # still the red frame the user saved


def test_without_a_copy_and_without_the_original_there_is_nothing_to_show(app_db, tmp_path):
    vid, source = make_original(app_db, tmp_path)
    video_bookmarks.save(vid, 5.0)
    source.unlink()
    with pytest.raises(ValueError):
        video_bookmarks.moment_thumbnail(vid, 5000)
    with pytest.raises(ValueError):
        video_bookmarks.moment_frame(vid, 5000)


def test_ensure_keep_refuses_when_the_original_changed(app_db, tmp_path, fake_extract):
    vid, source = make_original(app_db, tmp_path)
    video_bookmarks.save(vid, 5.0)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    source.write_bytes(b"a replacement original of another size")
    assert video_bookmarks.ensure_keep(vid, 5000, signature) is None
    assert fake_extract == []


# ---------- 7. export names ----------

def test_export_names_sanitize_labels_and_number_duplicates(app_db, tmp_path, fake_extract):
    a, _ = make_original(app_db, tmp_path, "clip.mp4", subdir="one")
    b, _ = make_original(app_db, tmp_path, "clip.mp4", subdir="two")
    first = video_bookmarks.save(a, 12.4, 'x/y')
    second = video_bookmarks.save(b, 12.4, 'x/y')
    third = video_bookmarks.save(a, 61.0)
    files, skipped = video_bookmarks.export([first["id"], second["id"], third["id"]])
    names = [name for name, _path in files]
    assert skipped == 0
    assert "clip 00m12s400 x y.jpg" in names
    assert "clip 00m12s400 x y (2).jpg" in names
    assert "clip 01m01s000.jpg" in names
    assert len(set(n.lower() for n in names)) == 3
    # Every character Windows rejects in a file name is replaced.
    nasty = video_bookmarks._frame_name("clip.mp4", 1000, 'a\\/:*?"<>|\nb')
    assert not (set(video_bookmarks._UNSAFE) & set(nasty)) and "\n" not in nasty
    assert nasty.startswith("clip 00m01s000 a") and nasty.endswith("b.jpg")


def test_export_counts_moments_that_cannot_be_exported(app_db, tmp_path, fake_extract):
    ok, _ = make_original(app_db, tmp_path, "ok.mp4")
    stale, stale_source = make_original(app_db, tmp_path, "stale.mp4")
    keep_ok = video_bookmarks.save(ok, 1.0)
    gone = video_bookmarks.save(stale, 2.0)
    stale_source.write_bytes(b"replaced before any copy was made")
    files, skipped = video_bookmarks.export([keep_ok["id"], gone["id"], 9999])
    assert [n for n, _ in files] == ["ok 00m01s000.jpg"]
    assert skipped == 2                    # the stale one and the unknown id
    assert video_bookmarks.export([]) == ([], 0)


# ---------- 8. export API ----------

def test_export_api_single_file(app_db, api_client, tmp_path, fake_extract):
    vid, _ = make_original(app_db, tmp_path, "solo.mp4")
    moment = video_bookmarks.save(vid, 2.5, "peak")
    response = api_client.post("/api/video-bookmarks/export", json={"ids": [moment["id"]]})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert "attachment" in response.headers["content-disposition"]
    assert "00m02s500 peak.jpg" in response.headers["content-disposition"]
    assert response.headers["x-moments-skipped"] == "0"
    assert response.content == FAKE_JPEG


def test_export_api_several_files_make_a_zip(app_db, api_client, tmp_path, fake_extract):
    a, _ = make_original(app_db, tmp_path, "aa.mp4")
    b, _ = make_original(app_db, tmp_path, "bb.mp4")
    ids = [video_bookmarks.save(a, 1.0)["id"], video_bookmarks.save(b, 2.0)["id"]]
    response = api_client.post("/api/video-bookmarks/export", json={"ids": ids + [4242]})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["x-moments-skipped"] == "1"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["aa 00m01s000.jpg", "bb 00m02s000.jpg"]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist())
        assert archive.read("aa 00m01s000.jpg") == FAKE_JPEG


def test_export_api_rejects_empty_and_unexportable(app_db, api_client, tmp_path, fake_extract):
    assert api_client.post("/api/video-bookmarks/export", json={"ids": []}).status_code == 400
    vid, source = make_original(app_db, tmp_path)
    moment = video_bookmarks.save(vid, 1.0)
    source.write_bytes(b"replaced before any copy was made")
    assert api_client.post("/api/video-bookmarks/export",
                           json={"ids": [moment["id"]]}).status_code == 409
    assert api_client.post("/api/video-bookmarks/export", json={"ids": [777]}).status_code == 409


# ---------- 9. pruning ----------

def test_removing_a_moment_deletes_its_keep_copy_and_orphans_are_pruned(app_db, tmp_path, fake_extract):
    vid, _ = make_original(app_db, tmp_path)
    gone = video_bookmarks.save(vid, 1.0)
    kept = video_bookmarks.save(vid, 2.0)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    gone_copy = video_bookmarks.ensure_keep(vid, 1000, signature)
    kept_copy = video_bookmarks.ensure_keep(vid, 2000, signature)
    assert gone_copy.is_file() and kept_copy.is_file()

    video_bookmarks.remove(vid, gone["id"])
    assert not gone_copy.exists() and kept_copy.exists()

    stray = app_db.MOMENT_DIR / "999_5000_deadbeef00.jpg"
    stray.write_bytes(FAKE_JPEG)
    assert video_bookmarks.prune_orphan_keeps() == 1
    assert not stray.exists() and kept_copy.exists()
    assert kept["id"]


def test_moving_a_moment_drops_the_copy_at_the_old_time(app_db, tmp_path, fake_extract):
    vid, _ = make_original(app_db, tmp_path)
    moment = video_bookmarks.save(vid, 5.0)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    old = video_bookmarks.ensure_keep(vid, 5000, signature)
    video_bookmarks.update(vid, moment["id"], ts=5.5)
    assert not old.exists()
    assert video_bookmarks.ensure_keep(vid, 5500, signature).is_file()


# ---------- 10. _merge_hits ----------

def _merge(scores, ts, moments=None, sharpness=None):
    return search._merge_hits(np.array([1] * len(ts)), np.array(ts, dtype=float),
                              np.array(scores, dtype=float), gap=5.0, top_k=10, min_score=0.0,
                              sharpness=sharpness, moments=moments)


def test_merge_hits_prefers_a_moment_frame_within_the_score_slack():
    out = _merge([1.0, 0.995], [10.0, 11.0], moments={1: [11.04]})
    segment = out[1]["segments"][0]
    assert segment["rep_ts"] == 11.0
    assert segment["score"] == 1.0                     # the score itself is untouched


def test_merge_hits_without_moments_lets_sharpness_decide():
    sharp = {(1, 10.0): 1.0, (1, 11.0): 9.0}
    assert _merge([1.0, 0.995], [10.0, 11.0], moments=None, sharpness=sharp)[1]["segments"][0]["rep_ts"] == 11.0
    assert _merge([1.0, 0.995], [10.0, 11.0], moments={}, sharpness={(1, 10.0): 9.0, (1, 11.0): 1.0}
                  )[1]["segments"][0]["rep_ts"] == 10.0
    # The moment wins over sharpness when both frames are within the slack.
    both = _merge([1.0, 0.995], [10.0, 11.0], moments={1: [11.0]}, sharpness={(1, 10.0): 9.0, (1, 11.0): 1.0})
    assert both[1]["segments"][0]["rep_ts"] == 11.0


def test_merge_hits_ignores_a_moment_frame_that_scores_well_below_the_slack():
    out = _merge([1.0, 0.9], [10.0, 11.0], moments={1: [11.0]})
    assert out[1]["segments"][0]["rep_ts"] == 10.0
    # A moment elsewhere in the video, far from either frame, changes nothing either.
    out = _merge([1.0, 0.995], [10.0, 11.0], moments={1: [50.0]})
    assert out[1]["segments"][0]["rep_ts"] == 10.0


# ---------- 11. cover_times + album covers ----------

def test_cover_times_is_the_newest_live_moment_per_video(app_db, tmp_path):
    db = app_db
    a, _ = make_original(db, tmp_path, "a.mp4")
    b, b_source = make_original(db, tmp_path, "b.mp4")
    old = video_bookmarks.save(a, 3.0)
    new = video_bookmarks.save(a, 9.0)
    stale = video_bookmarks.save(b, 4.0)
    db.execute("UPDATE video_bookmarks SET created_at='2026-01-01T00:00:00' WHERE id=?", (old["id"],))
    db.execute("UPDATE video_bookmarks SET created_at='2026-02-01T00:00:00' WHERE id=?", (new["id"],))
    assert video_bookmarks.cover_times() == {a: 9.0, b: 4.0}
    b_source.write_bytes(b"replaced so the moment is no longer live")
    assert video_bookmarks.cover_times() == {a: 9.0}
    assert stale["id"]


def test_library_cover_uses_exact_moment_and_falls_back_after_removal(
        app_db, api_client, tmp_path, monkeypatch):
    from conftest import PRIMARY_MODEL
    vid, _ = make_original(app_db, tmp_path)
    make_video_frame(app_db, vid, 5.0, unit_vec(DIM, 0))
    moment = video_bookmarks.save(vid, 12.345)

    def browse():
        _, items = search._video_results(
            PRIMARY_MODEL, None, None, [], [], [],
            0.5, None, None, "all", None, browse_sort="added")
        return items[vid]

    item = browse()
    assert item["rep_ts"] == item["cover_ts"] == 12.345
    assert item["preview_ts"] == 5.0
    assert item["evidence"]["representative"] == "preview"
    extracted = []
    def extract(path, ts, max_side, quality):
        extracted.append(ts)
        return real_jpeg()
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", extract)
    response = api_client.get(f"/api/videos/{vid}/moment-thumb/12345")
    assert response.status_code == 200
    assert extracted == [12.345]  # no snap to the indexed frame at 5 seconds
    assert response.headers["cache-control"] == "private, no-store"

    video_bookmarks.remove(vid, moment["id"])
    item = browse()
    assert item["cover_ts"] is None
    assert item["rep_ts"] == item["preview_ts"] == 5.0


def test_album_video_rep_ts_prefers_evidence_then_moment_then_first_frame(app_db, api_client, tmp_path):
    db = app_db
    with_evidence, _ = make_original(db, tmp_path, "e.mp4")
    with_moment, _ = make_original(db, tmp_path, "m.mp4")
    plain, _ = make_original(db, tmp_path, "p.mp4")
    for vid in (with_evidence, with_moment, plain):
        make_video_frame(db, vid, 5.0, unit_vec(DIM, 0))
        make_video_frame(db, vid, 50.0, unit_vec(DIM, 1))
    video_bookmarks.save(with_evidence, 40.0)
    video_bookmarks.save(with_moment, 40.0)
    cid = api_client.post("/api/collections", json={"name": "covers"}).json()["id"]
    api_client.post(f"/api/collections/{cid}/add", json={"videos": [
        {"video_id": with_evidence, "evidence_ts": 8, "evidence_source": "player"},
        {"video_id": with_moment}, {"video_id": plain}]})
    items = {item["video_id"]: item["rep_ts"] for item in collections.collection_items(cid)}
    assert items == {with_evidence: 8.0, with_moment: 40.0, plain: 5.0}
