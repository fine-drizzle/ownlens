"""NudeNet as the exposure verdict of record (app/nudenet_index.py) — without
the weights.

Pinned down here: (1) boxes → level and per-part states, and that the part
states ignore the grade table, (2) the rule table is one table, inherited from
the removed Sapiens2 debug page's settings until the index saves its own, (3) the index job walks photos
and sampled frames, marks them like the neighborhood axes do, resumes and
prunes, (4) the filters answer per image / per frame / per video with MAX over
people and "unknown" for not-yet-indexed people, and (5) the API shapes.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import app.jobs as jobs
import app.nudenet as nn
import app.nudenet_index as ni
from tests.conftest import (
    add_image_row as _add_image,
    add_pose_row as _add_pose,
    make_video,
    synth_kp2d,
    write_image_file as _write_image,
)

CROP = {"bbox": [0.25, 0.2, 0.75, 0.98], "crop_box": [0.2, 0.12, 0.8, 1.0], "size": [800, 1200]}


def _job_context(payload=None, progress=None, checkpoint=None, job_id=1):
    return SimpleNamespace(
        job_id=job_id,
        payload=payload or {},
        report_progress=progress or (lambda _value: None),
        checkpoint=checkpoint or (lambda: None),
    )


def _boxes():
    return [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.81, "box": [0.4, 0.3, 0.6, 0.45]},
            {"label": "BELLY_EXPOSED", "score": 0.7, "box": [0.4, 0.5, 0.6, 0.6]},
            {"label": "FEMALE_GENITALIA_COVERED", "score": 0.6, "box": [0.45, 0.7, 0.55, 0.78]},
            {"label": "FACE_FEMALE", "score": 0.9, "box": [0.45, 0.05, 0.55, 0.15]},
            {"label": "BUTTOCKS_EXPOSED", "score": 0.3, "box": [0.95, 0.7, 1.0, 0.8]},   # a neighbour, outside the pose box
            {"label": "ANUS_EXPOSED", "score": 0.2, "box": [0.5, 0.7, 0.55, 0.75]}]      # below the score floor


def _add_frame_pose(db, video_id: int, ts: float, person_idx: int = 0) -> int:
    kp2d, score = synth_kp2d("toward")
    kp = np.column_stack((kp2d, score)).astype(np.float32)
    desc = np.zeros((14, 2), dtype=np.float32)
    return db.execute(
        "INSERT INTO video_pose_instances(video_id,ts,person_idx,bbox,kp2d,desc2d,desc2d_mirror,conf2d,quality2d) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, json.dumps([0.2, 0.1, 0.7, 0.95]), kp.tobytes(), desc.tobytes(),
         desc.tobytes(), np.ones(14, dtype=np.float32).tobytes(), 0.9))


def _fake_detector(monkeypatch, boxes_for=lambda image: _boxes()):
    calls = []
    monkeypatch.setattr(nn, "is_downloaded", lambda: True)
    monkeypatch.setattr(nn, "load", lambda: None)
    monkeypatch.setattr(nn, "provider", lambda: "CPUExecutionProvider")

    def detect(image):
        calls.append(image.size)
        return boxes_for(image)
    monkeypatch.setattr(nn, "detect", detect)
    return calls


def _mark_pose_indexed(db, image_id: int) -> None:
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))


# ---------- boxes → verdict ----------

def test_derive_gives_a_level_from_the_table_and_part_states_from_the_boxes():
    out = ni.derive(_boxes(), CROP, ni.NudeNetSettings())
    assert out["level"] == 3 and out["top_label"] == "FEMALE_BREAST_EXPOSED"
    # breast bare, genitalia covered (panties on view), belly bare; the neighbour's buttocks
    # fall outside the pose box and the anus box is below the floor → none.
    assert {p: out[p] for p in ni.PARTS} == {"breast": 2, "genitalia": 1, "buttocks": 0, "anus": 0, "belly": 2}
    # Part states do not move with the grade table — only the level does.
    lenient = ni.derive(_boxes(), CROP, ni.NudeNetSettings(grades={"FEMALE_BREAST_EXPOSED": "low", "BELLY_EXPOSED": "none",
                                                                    "FEMALE_GENITALIA_COVERED": "none"}))
    assert lenient["level"] == 1 and lenient["breast"] == 2 and lenient["genitalia"] == 1
    # Not run yet: everything unknown.
    assert ni.derive(None, {}, ni.NudeNetSettings()) == {"level": None, "top_label": None,
                                                         **{p: None for p in ni.PARTS}}
    # A part both covered and exposed counts as exposed (an open shirt).
    both = [{"label": "FEMALE_BREAST_COVERED", "score": 0.6, "box": [0.4, 0.3, 0.6, 0.45]},
            {"label": "FEMALE_BREAST_EXPOSED", "score": 0.5, "box": [0.4, 0.3, 0.6, 0.45]}]
    assert ni.part_states(ni.kept_boxes(both, CROP, ni.NudeNetSettings()))["breast"] == 2


def test_defaults_are_the_table_the_user_settled_on():
    d = ni.NUDENET_GRADE_DEFAULTS
    assert d["FEMALE_GENITALIA_COVERED"] == "medium" and d["FEMALE_BREAST_COVERED"] == "low" and d["BUTTOCKS_COVERED"] == "low"
    assert d["BELLY_COVERED"] == "none" and d["FACE_FEMALE"] == "none" and d["ARMPITS_EXPOSED"] == "none"
    assert set(d) == set(nn.LABELS)


# ---------- one rule table ----------

def test_rules_inherit_the_legacy_table_until_the_index_saves_its_own(app_db):
    # Before this index existed the table was tuned on a since-removed debug page,
    # which stored it under {"scoring": {"nudenet": ...}} in its own settings key.
    legacy = {"scoring": {"nudenet": ni.NudeNetSettings(grades={"BUTTOCKS_EXPOSED": "high"}).model_dump()}}
    app_db.set_setting(ni.LEGACY_SETTINGS_KEY, json.dumps(legacy))
    assert ni.rules().grades["BUTTOCKS_EXPOSED"] == "high"
    assert app_db.get_setting(ni.SETTINGS_KEY) is None            # inherited, not copied
    # Once the index saves its own table, that table wins, whole.
    ni.save_settings(ni.IndexSettings(rules=ni.NudeNetSettings(grades={"BELLY_EXPOSED": "medium"})))
    assert ni.rules().grades["BELLY_EXPOSED"] == "medium"
    assert ni.rules().grades["BUTTOCKS_EXPOSED"] == ni.NUDENET_GRADE_DEFAULTS["BUTTOCKS_EXPOSED"]
    # A corrupt legacy value is ignored rather than breaking the defaults.
    app_db.delete_setting(ni.SETTINGS_KEY)
    app_db.set_setting(ni.LEGACY_SETTINGS_KEY, "{not json")
    assert ni.rules() == ni.NudeNetSettings()


# ---------- the index job ----------

def test_index_job_walks_photos_and_frames_marks_them_and_resumes(app_db, tmp_path, monkeypatch):
    calls = _fake_detector(monkeypatch)
    import app.video as video_mod
    monkeypatch.setattr(video_mod, "extract_frame_at", lambda path, ts, max_side: Image.new("RGB", (640, 360)))

    a = _add_image(app_db, _write_image(tmp_path / "a.png", size=(400, 300)))
    b = _add_image(app_db, _write_image(tmp_path / "b.png", size=(400, 300)))
    empty = _add_image(app_db, _write_image(tmp_path / "c.png", size=(400, 300)))   # no people
    pa = _add_pose(app_db, a)
    pb1, pb2 = _add_pose(app_db, b), _add_pose(app_db, b, person_idx=1)
    for image_id in (a, b, empty):
        _mark_pose_indexed(app_db, image_id)
    vid = make_video(app_db, str(tmp_path / "v.mp4"))
    fp = _add_frame_pose(app_db, vid, 2.5)
    assert len(ni.pending_images()) == 2 and len(ni.pending_frames()) == 1

    seen = []
    ni.run_index_job(_job_context({}, seen.append, job_id=1))
    # 4 people, then the whole-picture sweep over the 3 photos (the person-less one included) and the frame.
    assert seen[-1]["phase"] == "done" and seen[-1]["done"] == 8 and seen[-1]["images"] == 2 and seen[-1]["frames"] == 1
    assert seen[-1]["scenes"] == 4
    assert len(calls) == 8 and all(w > 0 and h > 0 for w, h in calls)
    scenes = {(r["scope"], r["media_id"], r["ts"]): dict(r) for r in app_db.query("SELECT * FROM nudenet_scenes")}
    assert set(scenes) == {(ni.SCENE_IMAGE, a, 0.0), (ni.SCENE_IMAGE, b, 0.0), (ni.SCENE_IMAGE, empty, 0.0),
                           (ni.SCENE_FRAME, vid, 2.5)}
    assert scenes[(ni.SCENE_IMAGE, empty, 0.0)]["level"] == 3 and scenes[(ni.SCENE_IMAGE, empty, 0.0)]["error"] is None
    assert not ni.pending_scene_images() and not ni.pending_scene_frames()
    rows = {(r["scope"], r["ref_id"]): dict(r) for r in app_db.query("SELECT * FROM nudenet_persons")}
    assert set(rows) == {(ni.SCOPE_IMAGE, pa), (ni.SCOPE_IMAGE, pb1), (ni.SCOPE_IMAGE, pb2), (ni.SCOPE_FRAME, fp)}
    assert rows[(ni.SCOPE_IMAGE, pa)]["level"] == 3 and rows[(ni.SCOPE_IMAGE, pa)]["media_id"] == a
    assert rows[(ni.SCOPE_FRAME, fp)]["media_id"] == vid and rows[(ni.SCOPE_FRAME, fp)]["ts"] == 2.5
    crop = json.loads(rows[(ni.SCOPE_IMAGE, pa)]["crop"])
    assert crop["size"] == [400, 300] and crop["bbox"] == [0.25, 0.2, 0.75, 0.98]
    # The crop is the pose box padded by 0.3 of its longer side, clipped to the image.
    x0, y0, x1, y1 = crop["crop_box"]
    assert x0 < 0.25 and y0 < 0.2 and x1 > 0.75 and y1 == 1.0
    # Marks: photos by column, frames by axis scan; the person-less photo is not touched.
    assert app_db.query("SELECT COUNT(*) n FROM images WHERE nudenet_indexed_at IS NOT NULL")[0]["n"] == 2
    assert app_db.query("SELECT nudenet_indexed_at FROM images WHERE id=?", (empty,))[0][0] is None
    assert app_db.query("SELECT axis FROM video_axis_scans WHERE video_id=? AND ts=?", (vid, 2.5))[0]["axis"] == "nudenet"
    assert not ni.pending_images() and not ni.pending_frames()

    # A second run has nothing to do and does not call the detector.
    ni.run_index_job(_job_context({}, seen.append, job_id=2))
    assert seen[-1]["phase"] == "done" and seen[-1]["total"] == 0 and len(calls) == 8

    # Re-detected poses: new instance ids, newer pose mark → the photo is pending again and
    # the stale row is pruned when it runs.
    app_db.execute("DELETE FROM pose_instances WHERE id=?", (pa,))
    pa2 = _add_pose(app_db, a)
    time.sleep(0.01)                                   # db.now() is microsecond ISO; be strictly later
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (app_db.now(), a))
    assert [int(r["id"]) for r in ni.pending_images()] == [a]
    assert [int(r["id"]) for r in ni.pending_scene_images()] == [a]
    ni.run_index_job(_job_context({}, seen.append, job_id=3))
    ids = {int(r["ref_id"]) for r in app_db.query("SELECT ref_id FROM nudenet_persons WHERE scope=?", (ni.SCOPE_IMAGE,))}
    assert pa not in ids and pa2 in ids and len(calls) == 10

    status = ni.status()
    assert status["images"] == {"eligible": 2, "done": 2, "pending": 0}
    assert status["frames"] == {"eligible": 1, "done": 1, "pending": 0}
    assert status["scenes"]["eligible"] == 4 and status["scenes"]["done"] == 4 and status["scenes"]["pending"] == 0
    assert status["persons"]["total"] == 4 and status["persons"]["levels"][ni.SCOPE_IMAGE]["high"] == 3
    assert status["rules_stale"] == 0 and status["downloaded"] is True


def test_index_job_records_decode_and_detector_failures_per_person(app_db, tmp_path, monkeypatch):
    def flaky(image):
        raise RuntimeError("onnx boom")
    _fake_detector(monkeypatch, flaky)
    good = _add_image(app_db, _write_image(tmp_path / "a.png", size=(400, 300)))
    gone = _add_image(app_db, tmp_path / "missing.png")
    pg, pm = _add_pose(app_db, good), _add_pose(app_db, gone)
    tiny = _add_image(app_db, _write_image(tmp_path / "t.png", size=(60, 40)))
    pt = _add_pose(app_db, tiny)
    for image_id in (good, gone, tiny):
        _mark_pose_indexed(app_db, image_id)
    seen = []
    ni.run_index_job(_job_context({"frames": False}, seen.append, job_id=1))
    errors = {int(r["ref_id"]): r["error"] for r in app_db.query("SELECT ref_id, error FROM nudenet_persons")}
    assert errors[pg].startswith("detect:") and errors[pm].startswith("decode:") and errors[pt] == "too_small"
    assert seen[-1]["phase"] == "done" and seen[-1]["done"] == 6      # 3 people + 3 whole-picture sweeps
    scene_errors = {int(r["media_id"]): r["error"] for r in app_db.query("SELECT media_id, error FROM nudenet_scenes")}
    assert all(msg and msg.startswith("detect:") for msg in scene_errors.values()) and set(scene_errors) == {good, gone, tiny}
    # Failed people are "unknown", not "none": the filter must not call them dressed.
    assert ni.image_ids(ni.parse_filter("unknown")) == {good, gone, tiny}
    assert ni.image_ids(ni.parse_filter("none")) == set()


def test_index_job_stops_at_cancel_and_leaves_unmarked_media_pending(app_db, tmp_path, monkeypatch):
    _fake_detector(monkeypatch)
    ids = []
    for name in ("a", "b", "c"):
        image_id = _add_image(app_db, _write_image(tmp_path / f"{name}.png", size=(400, 300)))
        _add_pose(app_db, image_id)
        _mark_pose_indexed(app_db, image_id)
        ids.append(image_id)
    cancelled = {"value": False}
    original_mark = ni._mark_image

    def mark_and_cancel(image_id):
        original_mark(image_id)
        if image_id == ids[1]:
            cancelled["value"] = True

    monkeypatch.setattr(ni, "_mark_image", mark_and_cancel)

    from app.infrastructure.jobs import JobCancelled

    def checkpoint():
        if cancelled["value"]:
            raise JobCancelled("test cancellation")

    seen = []
    with pytest.raises(JobCancelled, match="test cancellation"):
        ni.run_index_job(_job_context({}, seen.append, checkpoint=checkpoint, job_id=1))
    assert app_db.query(
        "SELECT COUNT(*) n FROM images WHERE nudenet_indexed_at IS NOT NULL",
    )[0]["n"] == 2
    assert [int(r["id"]) for r in ni.pending_images()] == [ids[2]]


# ---------- filters ----------

def _seed_person(app_db, scope, ref_id, media_id, ts, boxes, settings=None):
    ni.store_person(scope, ref_id, media_id, ts, CROP, boxes, None, settings or ni.NudeNetSettings())


def test_filters_answer_with_the_most_exposed_person_per_image_and_per_frame(app_db, tmp_path):
    nude = _add_image(app_db, _write_image(tmp_path / "a.png"))
    bikini = _add_image(app_db, _write_image(tmp_path / "b.png"))
    dressed = _add_image(app_db, _write_image(tmp_path / "c.png"))
    pending = _add_image(app_db, _write_image(tmp_path / "d.png"))
    nobody = _add_image(app_db, _write_image(tmp_path / "e.png"))
    p_nude, p_nude_2 = _add_pose(app_db, nude), _add_pose(app_db, nude, person_idx=1)
    p_bikini, p_dressed, p_pending = _add_pose(app_db, bikini), _add_pose(app_db, dressed), _add_pose(app_db, pending)
    _seed_person(app_db, ni.SCOPE_IMAGE, p_nude, nude, None, _boxes())                       # high, breast bare
    _seed_person(app_db, ni.SCOPE_IMAGE, p_nude_2, nude, None, [])                            # a dressed friend in the same photo
    _seed_person(app_db, ni.SCOPE_IMAGE, p_bikini, bikini, None, [
        {"label": "FEMALE_BREAST_COVERED", "score": 0.8, "box": [0.4, 0.3, 0.6, 0.45]},
        {"label": "FEMALE_GENITALIA_COVERED", "score": 0.7, "box": [0.45, 0.7, 0.55, 0.78]}])  # medium (panties = medium)
    _seed_person(app_db, ni.SCOPE_IMAGE, p_dressed, dressed, None, [
        {"label": "FACE_FEMALE", "score": 0.9, "box": [0.45, 0.05, 0.55, 0.15]}])            # none

    assert ni.parse_filter(None, None, None, None) is None and ni.parse_filter("", "", "", "") is None
    assert ni.image_ids(ni.parse_filter("high")) == {nude}
    assert ni.image_ids(ni.parse_filter("medium,high")) == {nude, bikini}
    assert ni.image_ids(ni.parse_filter("none")) == {dressed}
    assert ni.image_ids(ni.parse_filter("unknown")) == {pending}
    assert ni.image_ids(ni.parse_filter(breast="exposed")) == {nude}
    assert ni.image_ids(ni.parse_filter(breast="covered")) == {bikini}
    assert ni.image_ids(ni.parse_filter(genitalia="covered")) == {nude, bikini}
    assert ni.image_ids(ni.parse_filter(breast="none")) == {dressed}      # not the pending one: unknown ≠ none
    assert ni.image_ids(ni.parse_filter("high", breast="covered")) == set()
    assert nobody not in ni.image_ids(ni.parse_filter("none,low,medium,high,unknown"))

    # Frames: the video answers through any frame.
    vid = make_video(app_db, str(tmp_path / "v.mp4"))
    f1, f2 = _add_frame_pose(app_db, vid, 1.0), _add_frame_pose(app_db, vid, 2.0)
    _seed_person(app_db, ni.SCOPE_FRAME, f1, vid, 1.0, [])
    _seed_person(app_db, ni.SCOPE_FRAME, f2, vid, 2.0, _boxes())
    assert ni.frame_keys(ni.parse_filter("high")) == {(vid, 2.0)}
    assert ni.frame_keys(ni.parse_filter("none")) == {(vid, 1.0)}
    assert ni.video_ids(ni.parse_filter("high")) == {vid} and ni.video_ids(ni.parse_filter("low")) == set()


def test_album_items_sort_by_exposure_with_unjudged_last(api_client, app_db, tmp_path):
    full = _add_image(app_db, _write_image(tmp_path / "full.png"))
    top = _add_image(app_db, _write_image(tmp_path / "top.png"))
    bikini = _add_image(app_db, _write_image(tmp_path / "bikini.png"))
    dressed = _add_image(app_db, _write_image(tmp_path / "dressed.png"))
    pending = _add_image(app_db, _write_image(tmp_path / "pending.png"))
    bare = [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.8, "box": [0.4, 0.3, 0.6, 0.45]}]
    _seed_person(app_db, ni.SCOPE_IMAGE, _add_pose(app_db, full), full, None, bare + [
        {"label": "FEMALE_GENITALIA_EXPOSED", "score": 0.8, "box": [0.45, 0.7, 0.55, 0.78]}])
    _seed_person(app_db, ni.SCOPE_IMAGE, _add_pose(app_db, top), top, None, bare)
    _seed_person(app_db, ni.SCOPE_IMAGE, _add_pose(app_db, bikini), bikini, None, [
        {"label": "FEMALE_BREAST_COVERED", "score": 0.8, "box": [0.4, 0.3, 0.6, 0.45]},
        {"label": "FEMALE_GENITALIA_COVERED", "score": 0.7, "box": [0.45, 0.7, 0.55, 0.78]}])
    _seed_person(app_db, ni.SCOPE_IMAGE, _add_pose(app_db, dressed), dressed, None, [])
    _add_pose(app_db, pending)                      # has a person, but NudeNet has not run yet
    vid = make_video(app_db, str(tmp_path / "v.mp4"))
    frame = _add_frame_pose(app_db, vid, 1.0)
    _seed_person(app_db, ni.SCOPE_FRAME, frame, vid, 1.0, [
        {"label": "BELLY_EXPOSED", "score": 0.8, "box": [0.4, 0.5, 0.6, 0.6]}])   # video takes the most exposed sampled frame: low

    cid = api_client.post("/api/collections", json={"name": "排序"}).json()["id"]
    api_client.post(f"/api/collections/{cid}/add",
                    json={"image_ids": [pending, dressed, bikini, top, full], "video_ids": [vid]})

    def order(sort):
        got = api_client.get(f"/api/collections/{cid}/items", params={"sort": sort})
        assert got.status_code == 200
        return [("v" if it["type"] == "video" else "i", it["id"]) for it in got.json()["items"]]

    # full > exposed > lingerie (medium) > video belly (low) > none; unjudged is always last, asc or desc
    assert order("nudity_desc") == [("i", full), ("i", top), ("i", bikini), ("v", vid),
                                    ("i", dressed), ("i", pending)]
    assert order("nudity_asc") == [("i", dressed), ("v", vid), ("i", bikini), ("i", top),
                                   ("i", full), ("i", pending)]
    assert sorted(order("added")) == sorted(order("nudity_asc"))
    assert api_client.get(f"/api/collections/{cid}/items", params={"sort": "bogus"}).status_code == 400


def test_parse_filter_rejects_unknown_values():
    with pytest.raises(ValueError, match="exposure must be one of"):
        ni.parse_filter("naked")
    with pytest.raises(ValueError, match="breast must be one of"):
        ni.parse_filter(None, "bare")
    flt = ni.parse_filter(["medium", "high"], buttocks=["exposed"])
    assert flt.levels == ["medium", "high"] and flt.buttocks == ["exposed"] and flt.breast == []


def test_rederive_moves_levels_when_the_table_changes_without_touching_boxes(app_db, tmp_path):
    image_id = _add_image(app_db, _write_image(tmp_path / "a.png"))
    pid = _add_pose(app_db, image_id)
    _seed_person(app_db, ni.SCOPE_IMAGE, pid, image_id, None, [
        {"label": "BUTTOCKS_EXPOSED", "score": 0.8, "box": [0.45, 0.7, 0.55, 0.78]}])
    before = app_db.query("SELECT level, boxes, rules_key FROM nudenet_persons")[0]
    assert before["level"] == 2
    strict = ni.NudeNetSettings(grades={"BUTTOCKS_EXPOSED": "high"})
    assert ni.rederive(strict) == 1
    after = app_db.query("SELECT level, boxes, rules_key FROM nudenet_persons")[0]
    assert after["level"] == 3 and after["boxes"] == before["boxes"] and after["rules_key"] != before["rules_key"]
    assert ni.rederive(strict) == 0                       # nothing stale a second time


# ---------- API ----------

def test_status_rules_and_person_endpoints(api_client, app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(nn, "is_downloaded", lambda: False)
    status = api_client.get("/api/nudenet/status").json()
    assert status["downloaded"] is False and "sha256" not in status["model"] and status["license"]["label"]
    assert status["images"] == {"eligible": 0, "done": 0, "pending": 0} and status["job"] is None
    assert set(status["parts"]) == set(ni.PARTS) and len(status["labels"]) == 18

    image_id = _add_image(app_db, _write_image(tmp_path / "a.png"))
    pid = _add_pose(app_db, image_id)
    _seed_person(app_db, ni.SCOPE_IMAGE, pid, image_id, None, _boxes())
    person = api_client.get(f"/api/nudenet/persons/pose_instance/{pid}").json()
    assert person["grade"] == "high" and person["parts"]["genitalia"] == "covered" and person["parts"]["buttocks"] == "none"
    # Boxes come back in image coordinates: crop_box [0.2,0.12,0.8,1.0] maps x 0.4 → 0.44.
    assert person["detections"][0]["box"][0] == pytest.approx(0.44, abs=1e-3) and len(person["raw"]) == 6
    assert api_client.get(f"/api/nudenet/persons/pose_instance/{pid + 99}").status_code == 404
    assert api_client.get(f"/api/nudenet/persons/what/{pid}").status_code == 400

    rules = api_client.get("/api/nudenet/rules").json()
    assert rules["rules"]["grades"]["FEMALE_BREAST_EXPOSED"] == "high" and rules["defaults"]["BUTTOCKS_COVERED"] == "low"
    new_rules = {**rules["rules"], "grades": {**rules["rules"]["grades"], "FEMALE_BREAST_EXPOSED": "medium"}}
    r = api_client.put("/api/nudenet/rules", json={"rules": new_rules})
    assert r.status_code == 200 and r.json()["rederived"] == 1
    assert app_db.query("SELECT level FROM nudenet_persons")[0]["level"] == 2
    assert api_client.get(f"/api/nudenet/persons/pose_instance/{pid}").json()["grade"] == "medium"
    assert api_client.put("/api/nudenet/rules", json={"rules": {**new_rules, "grades": {"NIPPLE": "high"}}}).status_code == 422


def test_index_endpoints_queue_once_and_cancel_only_when_running(api_client, app_db, monkeypatch):
    assert api_client.post("/api/nudenet/index/cancel").status_code == 409
    r = api_client.post("/api/nudenet/index", json={"frames": False})
    assert r.status_code == 200
    job = jobs.get(r.json()["job_id"])
    payload = job["payload"] if isinstance(job["payload"], dict) else json.loads(job["payload"])
    assert job["kind"] == "nudenet_index" and payload["frames"] is False
    assert api_client.post("/api/nudenet/index").status_code == 409          # single-flight
    assert api_client.post("/api/nudenet/index/cancel").status_code == 200
    assert jobs.get(job["id"])["state"] == "cancelled"
    assert api_client.post("/api/nudenet/unload").json() == {"ok": True}
    assert jobs.lane_for("nudenet_index") == "nudenet" and "nudenet_index" in jobs.EXPECTED_HANDLER_KINDS
