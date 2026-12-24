"""影片章節 — the free layer of stage 5
(legacy/docs/PLAN-VISUAL-NEIGHBORHOOD.md 階段 5).

No ffmpeg and no model here: chapters are pure post-processing over the frame
embeddings the video index already stored. What is worth protecting is the
honesty of the thing — a relative cut rule (the indexer already dedups at
cosine 0.97, so an absolute threshold is meaningless), a minimum chapter
length so a busy video does not shatter into confetti, and an `accuracy_sec`
that admits a boundary is only as precise as the sampling interval.
"""
import numpy as np
import pytest

from app import chapters, db as db_mod, models, video
from tests.conftest import PRIMARY_MODEL, make_video, make_video_frame, unit_vec

DIM = 16


def _blend(a: int, b: int, w: float) -> np.ndarray:
    v = unit_vec(DIM, a) * (1.0 - w) + unit_vec(DIM, b) * w
    return (v / np.linalg.norm(v)).astype(np.float32)


def _video(db, name="clip.mp4", duration=600.0) -> int:
    video_id = make_video(db, name)
    db.execute("UPDATE videos SET duration=?, indexed_at=? WHERE id=?",
               (duration, db.now(), video_id))
    return video_id


def _frames(db, video_id, specs):
    """specs = [(ts, vector)] — written in the order given."""
    for ts, vec in specs:
        make_video_frame(db, video_id, ts, vec)


def _two_scene_video(db, duration=600.0, name="clip.mp4"):
    """Ten frames a minute apart: five of scene A, then five of scene B.

    Within a scene the frames drift slightly (real footage is never identical);
    between them the similarity collapses. That single collapse is the cut.
    """
    video_id = _video(db, name=name, duration=duration)
    specs = []
    for i in range(5):
        specs.append((60.0 * i, _blend(0, 2, 0.05 * i)))
    for i in range(5):
        specs.append((60.0 * (5 + i), _blend(1, 3, 0.05 * i)))
    _frames(db, video_id, specs)
    return video_id


# ---------- the cut rule ----------

def test_one_collapse_in_similarity_becomes_one_boundary(app_db):
    db = app_db
    video_id = _two_scene_video(db)
    out = chapters.derive(video_id, 600.0, PRIMARY_MODEL)

    assert len(out) == 2
    assert out[0]["start_ts"] == 0.0
    assert out[0]["end_ts"] == out[1]["start_ts"] == pytest.approx(270.0)
    assert out[1]["end_ts"] == 600.0
    assert [c["frame_count"] for c in out] == [5, 5]
    assert out[0]["boundary_score"] is None          # the first chapter is not a cut
    assert out[1]["boundary_score"] > 0.5


def test_a_continuous_take_stays_one_chapter(app_db):
    """A single steady shot has no unusually low gap — the answer is one
    chapter, not "no chapters" and not a cut at the least-similar pair."""
    db = app_db
    video_id = _video(db)
    _frames(db, video_id, [(60.0 * i, _blend(0, 2, 0.06 * i)) for i in range(10)])

    out = chapters.derive(video_id, 600.0, PRIMARY_MODEL)
    assert len(out) == 1
    assert (out[0]["start_ts"], out[0]["end_ts"]) == (0.0, 600.0)
    assert out[0]["frame_count"] == 10


def _angled(deg: float) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[0], v[1] = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return v


def test_the_cut_rule_is_relative_not_absolute(app_db):
    """Every consecutive pair here sits at cosine 0.5 — below any absolute
    threshold one might pick — yet only the 120° jump is unusual *for this
    video*, and only it becomes a boundary."""
    db = app_db
    video_id = _video(db, duration=600.0)
    angles = [0, 60, 120, 180, 240,          # scene A: 60° apart, cos 0.5
              0, 60, 120, 180, 240]          # scene B: the seam jumps 120°
    _frames(db, video_id, [(60.0 * i, _angled(a)) for i, a in enumerate(angles)])

    out = chapters.derive(video_id, 600.0, PRIMARY_MODEL)
    assert len(out) == 2
    assert out[1]["start_ts"] == pytest.approx(270.0)


def test_boundaries_never_carve_chapters_shorter_than_the_minimum(app_db):
    """Alternating frames a few seconds apart would give a cut between every
    pair; the strongest wins and the rest are dropped."""
    db = app_db
    video_id = _video(db, duration=120.0)
    specs = []
    for i in range(20):
        base = unit_vec(DIM, i % 2)
        specs.append((5.0 * i, base if i != 10 else unit_vec(DIM, 7)))
    _frames(db, video_id, specs)

    out = chapters.derive(video_id, 120.0, PRIMARY_MODEL)
    assert len(out) >= 1
    for chapter in out:
        assert chapter["end_ts"] - chapter["start_ts"] >= chapters.MIN_CHAPTER_SEC


def test_accuracy_is_the_sampling_interval(app_db):
    """The honest error bar. A boundary derived from one frame a minute cannot
    be quoted to the second, and the UI is told so rather than guessing."""
    db = app_db
    video_id = _two_scene_video(db)
    out = chapters.derive(video_id, 600.0, PRIMARY_MODEL)
    assert all(c["accuracy_sec"] == pytest.approx(60.0) for c in out)


def test_adaptive_spacing_reports_each_boundarys_local_accuracy(app_db):
    db = app_db
    video_id = _video(db, duration=150.0)
    specs = [(0.0, _blend(0, 2, 0.00)),
             (10.0, _blend(0, 2, 0.05)),
             (20.0, _blend(0, 2, 0.10)),
             (25.0, _blend(1, 3, 0.00)),
             (55.0, _blend(1, 3, 0.05)),
             (100.0, _blend(1, 3, 0.10))]
    _frames(db, video_id, specs)

    out = chapters.derive(video_id, 150.0, PRIMARY_MODEL)

    assert len(out) == 2
    assert [row["accuracy_sec"] for row in out] == [5.0, 5.0]


def test_frame_api_can_return_an_even_contact_sheet_for_one_chapter(
        api_client, app_db):
    video_id = _video(app_db, duration=100.0)
    _frames(app_db, video_id,
            [(float(ts), unit_vec(DIM, ts // 10 % DIM))
             for ts in range(0, 101, 10)])

    response = api_client.get(
        f"/api/videos/{video_id}/frames?start=20&end=80&limit=4")

    assert response.status_code == 200
    assert [row["ts"] for row in response.json()] == [20.0, 40.0, 60.0, 80.0]


def test_keyframe_is_the_most_representative_frame(app_db):
    """The medoid, not the first frame — the opening frame of a slow pan is as
    likely to be the transition into the chapter as anything else."""
    db = app_db
    video_id = _video(db, duration=600.0)
    # One continuous pan: each frame is close to the next, the ends are the
    # least like the rest.
    _frames(db, video_id, [(60.0 * i, _angled(13.0 * i)) for i in range(4)])
    out = chapters.derive(video_id, 600.0, PRIMARY_MODEL)
    assert len(out) == 1
    assert out[0]["keyframe_ts"] in (60.0, 120.0)          # never an end frame


def test_a_video_with_no_frames_has_no_chapters(app_db):
    db = app_db
    video_id = _video(db)
    assert chapters.derive(video_id, 600.0, PRIMARY_MODEL) == []
    assert chapters.build(video_id, PRIMARY_MODEL) == 0


def test_a_video_shorter_than_one_chapter_is_still_one_chapter(app_db):
    db = app_db
    video_id = _video(db, duration=8.0)
    _frames(db, video_id, [(0.0, unit_vec(DIM, 0)), (4.0, unit_vec(DIM, 5))])
    out = chapters.derive(video_id, 8.0, PRIMARY_MODEL)
    assert len(out) == 1 and out[0]["end_ts"] == 8.0


def test_missing_duration_falls_back_to_the_last_frame(app_db):
    db = app_db
    video_id = _two_scene_video(db)
    db.execute("UPDATE videos SET duration=NULL WHERE id=?", (video_id,))
    out = chapters.derive(video_id, None, PRIMARY_MODEL)
    assert out[-1]["end_ts"] == pytest.approx(540.0)      # the last sampled frame


# ---------- storage ----------

def test_rebuilding_the_free_layer_leaves_a_precise_one_alone(app_db):
    """The ffmpeg layer costs the user a full decode; a free recompute must
    never take it away."""
    db = app_db
    video_id = _two_scene_video(db)
    chapters.store(video_id, chapters.SOURCE_FFMPEG, [
        {"idx": 0, "start_ts": 0.0, "end_ts": 261.4, "keyframe_ts": 10.0,
         "frame_count": 0, "boundary_score": None, "accuracy_sec": 0.5,
         "model": None}])

    assert chapters.build(video_id, PRIMARY_MODEL) == 2
    assert db.query("SELECT COUNT(*) c FROM video_shots WHERE video_id=? AND source=?",
                    (video_id, chapters.SOURCE_FFMPEG))[0]["c"] == 1


def test_build_is_idempotent(app_db):
    db = app_db
    video_id = _two_scene_video(db)
    assert chapters.build(video_id, PRIMARY_MODEL) == 2
    assert chapters.build(video_id, PRIMARY_MODEL) == 2
    assert db.query("SELECT COUNT(*) c FROM video_shots")[0]["c"] == 2


def test_purging_video_derived_data_takes_the_chapters(app_db):
    db = app_db
    video_id = _two_scene_video(db)
    chapters.build(video_id, PRIMARY_MODEL)
    video.purge_video_derived(video_id)
    assert db.query("SELECT COUNT(*) c FROM video_shots")[0]["c"] == 0


# ---------- reading ----------

def test_the_precise_layer_wins_when_both_exist(app_db):
    db = app_db
    video_id = _two_scene_video(db)
    chapters.build(video_id, PRIMARY_MODEL)
    out = chapters.chapters(video_id)
    assert out["source"] == chapters.SOURCE_FRAMES
    assert out["precise"] is False and out["accuracy_sec"] == pytest.approx(60.0)

    chapters.store(video_id, chapters.SOURCE_FFMPEG, [
        {"idx": 0, "start_ts": 0.0, "end_ts": 600.0, "keyframe_ts": 3.0,
         "frame_count": 0, "boundary_score": None, "accuracy_sec": 0.5,
         "model": None}])
    out = chapters.chapters(video_id)
    assert out["source"] == chapters.SOURCE_FFMPEG and out["precise"] is True
    assert sorted(out["available_sources"]) == [chapters.SOURCE_FFMPEG,
                                                chapters.SOURCE_FRAMES]
    # …and the free layer is still readable on request
    assert chapters.chapters(video_id, source=chapters.SOURCE_FRAMES)["total"] == 2


def test_api_reads_and_rebuilds_chapters(api_client, app_db):
    db = app_db
    video_id = _two_scene_video(db)

    body = api_client.get(f"/api/videos/{video_id}/chapters").json()
    assert body["total"] == 0 and body["message"]          # not built yet

    r = api_client.post(f"/api/videos/{video_id}/chapters")
    assert r.status_code == 200 and r.json()["total"] == 2

    body = api_client.get(f"/api/videos/{video_id}/chapters").json()
    assert body["total"] == 2
    assert body["accuracy_sec"] == pytest.approx(60.0)
    assert [c["idx"] for c in body["items"]] == [0, 1]
    assert body["items"][1]["keyframe_ts"] >= body["items"][1]["start_ts"]


# ---------- backfill ----------

def test_backfill_only_takes_videos_without_chapters(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)
    done = _two_scene_video(db, name="done.mp4")
    pending = _two_scene_video(db, name="pending.mp4")
    chapters.build(done, PRIMARY_MODEL)

    assert chapters.pending_video_ids(PRIMARY_MODEL) == [pending]

    job_id = chapters.start_backfill()
    assert job_id is not None
    assert chapters.start_backfill() is None            # single flight
    progress = []
    from types import SimpleNamespace
    chapters.run_chapters_backfill_job(SimpleNamespace(
        payload={"model": PRIMARY_MODEL}, checkpoint=lambda: None,
        report_progress=progress.append))
    assert progress[-1]["done"] == 1 and progress[-1]["chapters"] == 2
    assert chapters.pending_video_ids(PRIMARY_MODEL) == []


def test_a_single_frame_with_no_duration_is_still_one_chapter(app_db, monkeypatch):
    """Returning nothing here would leave the video looking unprocessed and put
    it back in the backfill queue on every run."""
    db = app_db
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)
    video_id = _video(db, name="one-frame.mp4")
    db.execute("UPDATE videos SET duration=NULL WHERE id=?", (video_id,))
    _frames(db, video_id, [(0.0, unit_vec(DIM, 0))])

    out = chapters.derive(video_id, None, PRIMARY_MODEL)
    assert len(out) == 1 and out[0]["frame_count"] == 1
    assert chapters.build(video_id, PRIMARY_MODEL) == 1
    assert chapters.pending_video_ids(PRIMARY_MODEL) == []
    # accuracy 0.0 is a real value, not a missing one
    assert chapters.chapters(video_id)["accuracy_sec"] == 0.0
