import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app import face, search
from tests.conftest import (
    add_face_row as _add_face,
    add_video_face_row as _add_video_face,
    make_image,
    make_video,
    make_video_frame,
    unit_vec,
)


def test_person_count_matches_cards_and_excludes_only_missing_sources(app_db, api_client, monkeypatch):
    people = [app_db.execute("INSERT INTO persons(name,created_at) VALUES (?,?)",
                             (str(i), app_db.now())) for i in range(4)]
    photo = make_image(app_db, "photo.jpg", unit_vec(4, 0))
    pending = make_image(app_db, "pending.jpg", unit_vec(4, 1), indexed=False)
    gone = make_image(app_db, "gone.jpg", unit_vec(4, 2))
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (gone,))
    vid = make_video(app_db, "movie.mp4")
    app_db.set_setting("videos_enabled", "1")
    _add_face(app_db, photo, unit_vec(2, 0), people[0])
    _add_face(app_db, photo, unit_vec(2, 0), people[0], idx=1)
    _add_video_face(app_db, vid, 1.0, unit_vec(2, 0), people[0])
    _add_video_face(app_db, vid, 2.0, unit_vec(2, 0), people[1])
    _add_face(app_db, gone, unit_vec(2, 0), people[2])
    _add_face(app_db, pending, unit_vec(2, 0))   # unassigned faces don't create a person
    assert face.count_persons() == len(face.list_persons()) == 2

    def no_cards():
        raise AssertionError("Stats must not build person cards")

    monkeypatch.setattr(face, "list_persons", no_cards)
    result = api_client.get("/api/stats").json()
    assert (result["images"], result["indexed"], result["persons"]) == (2, 1, 2)
    assert (result["videos"], result["videos_indexed"]) == (1, 0)
    app_db.execute("UPDATE videos SET missing=1 WHERE id=?", (vid,))
    assert face.count_persons() == 1


def test_incremental_clustering_and_same_photo_guard(app_db):
    first = make_image(app_db, "first.jpg", unit_vec(4, 0))
    second = make_image(app_db, "second.jpg", unit_vec(4, 1))
    _add_face(app_db, first, np.array([1.0, 0.0], np.float32), idx=0)
    _add_face(app_db, second, np.array([0.99, 0.01], np.float32), idx=0)
    # A second face in the first photo must not be assigned to the identity
    # already present in that photo, even if its synthetic vector is similar.
    _add_face(app_db, first, np.array([0.98, 0.02], np.float32), idx=1)

    assert face.assign_unassigned() == 3
    first_people = [r["person_id"] for r in app_db.query(
        "SELECT person_id FROM faces WHERE image_id=? ORDER BY face_idx", (first,))]
    second_person = app_db.query(
        "SELECT person_id FROM faces WHERE image_id=?", (second,))[0]["person_id"]

    assert len(set(first_people)) == 2
    assert second_person == first_people[0]


def test_person_rename_merge_and_split(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    b = make_image(app_db, "b.jpg", unit_vec(4, 1))
    p1 = app_db.execute(
        "INSERT INTO persons(name, created_at) VALUES (?,?)", (None, app_db.now()))
    p2 = app_db.execute(
        "INSERT INTO persons(name, created_at) VALUES (?,?)", (None, app_db.now()))
    f1 = _add_face(app_db, a, unit_vec(2, 0), p1)
    f2 = _add_face(app_db, b, unit_vec(2, 0), p2)

    face.rename_person(p1, "Alice")
    assert face.merge_persons(p1, [p2]) == 1
    assert app_db.query("SELECT name FROM persons WHERE id=?", (p1,))[0]["name"] == "Alice"
    assert app_db.query("SELECT person_id FROM faces WHERE id=?", (f2,))[0]["person_id"] == p1

    new_id = face.split_faces(p1, [f2], "Alice (2)")
    assert new_id != p1
    assert app_db.query("SELECT person_id FROM faces WHERE id=?", (f1,))[0]["person_id"] == p1
    assert app_db.query("SELECT person_id FROM faces WHERE id=?", (f2,))[0]["person_id"] == new_id


def test_person_filter_composes_with_search(app_db):
    alice_photo = make_image(app_db, "alice.jpg", unit_vec(4, 0), mtime=2)
    other_photo = make_image(app_db, "other.jpg", unit_vec(4, 1), mtime=1)
    alice = app_db.execute(
        "INSERT INTO persons(name, created_at) VALUES (?,?)", ("Alice", app_db.now()))
    _add_face(app_db, alice_photo, unit_vec(2, 0), alice)

    result = search.search(media="photo", person_ids=[alice])
    assert [item["id"] for item in result["items"]] == [alice_photo]
    assert other_photo not in {item["id"] for item in result["items"]}


def test_face_similarity_and_api_routing(api_client, app_db):
    face.set_enabled(True)
    query = make_image(app_db, "q.jpg", unit_vec(4, 0))
    near = make_image(app_db, "near.jpg", unit_vec(4, 1))
    far = make_image(app_db, "far.jpg", unit_vec(4, 2))
    _add_face(app_db, query, np.array([1.0, 0.0], np.float32))
    _add_face(app_db, near, np.array([0.99, 0.01], np.float32))
    _add_face(app_db, far, np.array([0.0, 1.0], np.float32))

    response = api_client.get(f"/api/similar/{query}?space=face")
    assert response.status_code == 200, response.text
    assert [item["id"] for item in response.json()["items"]] == [near, far]

    people = api_client.get("/api/persons")
    assert people.status_code == 200


def test_face_toggle_queues_index_without_downloading(api_client, app_db):
    make_image(app_db, "queued.jpg", unit_vec(4, 0))
    response = api_client.post("/api/face/enabled", json={"enabled": True})
    assert response.status_code == 200, response.text
    assert response.json()["enabled"] is True
    queued = app_db.query("SELECT kind, state FROM jobs ORDER BY id DESC LIMIT 1")[0]
    assert queued["kind"] == "face_index" and queued["state"] == "queued"


def test_video_frame_faces_share_photo_person_clusters(app_db):
    image_id = make_image(app_db, "photo.jpg", unit_vec(4, 0))
    video_id = make_video(app_db, "clip.mp4")
    _add_face(app_db, image_id, np.array([1.0, 0.0], np.float32))
    _add_video_face(app_db, video_id, 1.5, np.array([0.99, 0.01], np.float32))

    assert face.assign_unassigned() == 2
    photo_person = app_db.query(
        "SELECT person_id FROM faces WHERE image_id=?", (image_id,))[0]["person_id"]
    frame_person = app_db.query(
        "SELECT person_id FROM video_faces WHERE video_id=?", (video_id,))[0]["person_id"]
    assert frame_person == photo_person
    person = next(p for p in face.list_persons() if p["id"] == photo_person)
    assert person["source_count"] == 2
    assert person["image_count"] == 1 and person["video_count"] == 1


def test_face_index_processes_sampled_video_thumbnails(app_db, monkeypatch):
    video_id = make_video(app_db, "sampled.mp4")
    make_video_frame(app_db, video_id, 2.0, unit_vec(4, 0))
    app_db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), "white").save(
        app_db.VIDEO_THUMB_DIR / f"{video_id}_2000.jpg")
    face.set_enabled(True)
    monkeypatch.setattr(face, "_load_sessions", lambda progress_cb=None: (object(), object()))
    monkeypatch.setattr(face, "detect_and_embed", lambda image: [{
        "bbox": [0.1, 0.1, 0.8, 0.8], "landmarks": [],
        "embedding": unit_vec(4, 0), "det_score": 0.9,
    }])

    updates = []
    face.run_index_job(SimpleNamespace(
        job_id=999, payload={}, report_progress=updates.append,
        checkpoint=lambda: None))

    assert app_db.query(
        "SELECT 1 FROM video_face_scans WHERE video_id=? AND ts=2.0", (video_id,))
    assert app_db.query(
        "SELECT person_id FROM video_faces WHERE video_id=? AND ts=2.0", (video_id,))[0]["person_id"]
    assert updates[-1]["phase"] == "done"


def test_person_filter_includes_matching_videos(app_db):
    app_db.set_setting("videos_enabled", "1")
    image_id = make_image(app_db, "person.jpg", unit_vec(4, 0))
    video_id = make_video(app_db, "person.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    person_id = app_db.execute(
        "INSERT INTO persons(name, created_at) VALUES (?,?)", ("Person", app_db.now()))
    _add_face(app_db, image_id, unit_vec(2, 0), person_id)
    _add_video_face(app_db, video_id, 1.0, unit_vec(2, 0), person_id)
    search.invalidate_video_cache()

    result = search.search(media="all", person_ids=[person_id])
    assert {item["type"] for item in result["items"]} == {"image", "video"}
    assert next(item for item in result["items"] if item["type"] == "video")["video_id"] == video_id


def test_split_accepts_video_frame_face_ids(app_db):
    video_id = make_video(app_db, "split.mp4")
    person_id = app_db.execute(
        "INSERT INTO persons(name, created_at) VALUES (?,?)", ("Before", app_db.now()))
    video_face_id = _add_video_face(
        app_db, video_id, 3.0, unit_vec(2, 0), person_id)

    new_id = face.split_faces(person_id, [-video_face_id], "After")
    assert app_db.query(
        "SELECT person_id FROM video_faces WHERE id=?", (video_face_id,))[0]["person_id"] == new_id


def _angle(degrees):
    radians = np.deg2rad(degrees)
    return np.array([np.cos(radians), np.sin(radians)], np.float32)


def test_moderate_similarity_no_longer_merges_automatically(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    b = make_image(app_db, "b.jpg", unit_vec(4, 0))  # same clothes/global appearance
    _add_face(app_db, a, _angle(0))
    _add_face(app_db, b, _angle(52))  # cosine .616 passed the old .58 cutoff
    assert face.assign_unassigned() == 2
    assert len(face.list_persons()) == 2


def test_ambiguous_face_does_not_join_either_person(app_db):
    group = make_image(app_db, "group.jpg", unit_vec(4, 0))
    candidate = make_image(app_db, "uncertain.jpg", unit_vec(4, 0))
    _add_face(app_db, group, _angle(0))
    _add_face(app_db, group, _angle(30), idx=1)
    _add_face(app_db, candidate, _angle(14))
    face.assign_unassigned()
    assert len(face.list_persons()) == 3


def test_same_photo_exclusion_does_not_force_runner_up_match(app_db):
    group = make_image(app_db, "group.jpg", unit_vec(4, 0))
    candidate = make_image(app_db, "two.jpg", unit_vec(4, 0))
    _add_face(app_db, group, _angle(0))
    _add_face(app_db, group, _angle(45), idx=1)
    face.assign_unassigned()
    p1 = app_db.query("SELECT person_id FROM faces WHERE image_id=? AND face_idx=0", (group,))[0][0]
    _add_face(app_db, candidate, _angle(0), p1)
    _add_face(app_db, candidate, _angle(5), idx=1)
    face.assign_unassigned()
    assert len(face.list_persons()) == 3


def test_group_mean_cannot_bridge_incompatible_members(app_db):
    p = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)", ("Manual", app_db.now()))
    for index, degrees in enumerate((-45, 45)):
        image = make_image(app_db, f"member{index}.jpg", unit_vec(4, 0))
        _add_face(app_db, image, _angle(degrees), p)
    candidate = make_video(app_db, "candidate.mp4")
    _add_video_face(app_db, candidate, 1, _angle(40))
    assert face.assign_unassigned() == 1
    # Centroid cosine is .766, but only one of the two members supports it.
    assert app_db.query("SELECT person_id FROM video_faces")[0][0] != p
    assert len(app_db.query("SELECT id FROM faces WHERE person_id=?", (p,))) == 2
    assert app_db.query("SELECT name FROM persons WHERE id=?", (p,))[0][0] == "Manual"


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-0.5", "1.2", "bad"])
def test_invalid_clustering_setting_uses_safe_default(app_db, value):
    app_db.set_setting("face_cluster_threshold", value)
    assert face.cluster_threshold() == face.DEFAULT_CLUSTER_THRESHOLD


@pytest.mark.parametrize("kind", ["image", "frame"])
def test_weak_or_invalid_legacy_faces_do_not_seed_identities(app_db, kind):
    if kind == "image":
        owner = make_image(app_db, "weak.jpg", unit_vec(4, 0))
        add = lambda v, idx: _add_face(app_db, owner, v, idx=idx)
        table = "faces"
    else:
        owner = make_video(app_db, "weak.mp4")
        add = lambda v, idx: _add_video_face(app_db, owner, 1, v, idx=idx)
        table = "video_faces"
    weak = add(_angle(0), 0)
    app_db.execute(f"UPDATE {table} SET det_score=0.6 WHERE id=?", (weak,))
    add(np.array([np.nan, 0], np.float32), 1)
    add(np.zeros(2, np.float32), 2)
    assert face.assign_unassigned() == 0
    assert not face.list_persons()
    assert all(r[0] is None for r in app_db.query(f"SELECT person_id FROM {table}"))


def test_existing_weak_detection_cannot_attract_new_faces(app_db):
    old = make_image(app_db, "old.jpg", unit_vec(4, 0))
    new = make_image(app_db, "new.jpg", unit_vec(4, 0))
    person = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)", ("Named", app_db.now()))
    weak = _add_face(app_db, old, _angle(0), person)
    app_db.execute("UPDATE faces SET det_score=0.6 WHERE id=?", (weak,))
    fresh = _add_face(app_db, new, _angle(0))
    face.assign_unassigned()
    assert app_db.query("SELECT person_id FROM faces WHERE id=?", (fresh,))[0][0] != person
    assert app_db.query("SELECT person_id FROM faces WHERE id=?", (weak,))[0][0] == person


BOX = np.array([10, 10, 110, 130], np.float32)
LANDMARKS = np.array([[38, 52], [74, 52], [56, 72], [42, 92], [71, 92]], np.float32)


def test_identity_geometry_accepts_clear_face_with_camera_roll():
    assert face._identity_geometry(BOX, 0.95, LANDMARKS)
    rotation = np.array([[0, -1], [1, 0]], np.float32)
    rolled = LANDMARKS @ rotation.T + [150, 0]
    assert face._identity_geometry(np.array([10, 0, 150, 130]), 0.95, rolled)


@pytest.mark.parametrize("problem", ["small", "eyes", "profile", "weak", "outside", "nan"])
def test_identity_geometry_rejects_unusable_faces(problem):
    box, kps, score = BOX.copy(), LANDMARKS.copy(), 0.95
    if problem == "small":
        box, kps = box * 0.25, kps * 0.25
    elif problem == "eyes":
        kps[1] = kps[0] + [10, 0]
    elif problem == "profile":
        kps[2, 0] = 76
    elif problem == "weak":
        score = 0.7
    elif problem == "outside":
        kps[2, 0] = 200
    else:
        kps[2, 0] = np.nan
    assert not face._identity_geometry(box, score, kps)


def test_failed_alignment_never_falls_back_to_body_crop(monkeypatch):
    import cv2
    monkeypatch.setattr(cv2, "estimateAffinePartial2D", lambda *a, **k: (None, None))
    assert face._aligned_face(np.zeros((140, 140, 3), np.uint8), LANDMARKS, BOX) is None


def test_blurred_faces_never_reach_identity_model(app_db, monkeypatch):
    import cv2
    # Fixed texture is only a sharpness regression fixture, not a face dataset.
    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (31, 31), 8)
    assert face._clear_face(sharp)
    assert not face._clear_face(blurred)
    monkeypatch.setattr(face, "_load_sessions", lambda cb=None: (None, None))
    monkeypatch.setattr(face, "_detect", lambda *a: (np.stack([BOX]), np.array([0.95]), np.stack([LANDMARKS])))
    monkeypatch.setattr(face, "_aligned_face", lambda *a: blurred)
    monkeypatch.setattr(face, "_embed_face", lambda *a: pytest.fail("blurred face was embedded"))
    assert face.detect_and_embed(Image.new("RGB", (140, 140))) == []


def test_only_usable_detections_are_embedded(app_db, monkeypatch):
    rng = np.random.default_rng(7)
    aligned = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
    monkeypatch.setattr(face, "_load_sessions", lambda cb=None: (None, None))
    monkeypatch.setattr(face, "_detect", lambda *a: (
        np.stack([BOX, BOX, BOX * .25]), np.array([.95, .6, .95]),
        np.stack([LANDMARKS, LANDMARKS, LANDMARKS * .25])))
    monkeypatch.setattr(face, "_aligned_face", lambda *a: aligned)
    calls = []
    monkeypatch.setattr(face, "_embed_face", lambda *a: calls.append(1) or _angle(0))
    result = face.detect_and_embed(Image.new("RGB", (140, 140)))
    assert len(result) == len(calls) == 1
    assert result[0]["det_score"] == .95


def test_rejected_faces_finish_photo_and_video_index_without_creating_people(app_db, monkeypatch, tmp_path):
    photo = tmp_path / "weak.jpg"
    Image.new("RGB", (140, 140), "white").save(photo)
    image_id = make_image(app_db, str(photo), unit_vec(4, 0))
    video_id = make_video(app_db, "weak.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    app_db.VIDEO_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (140, 140), "white").save(app_db.VIDEO_THUMB_DIR / f"{video_id}_1000.jpg")
    face.set_enabled(True)
    monkeypatch.setattr(face, "_load_sessions", lambda cb=None: (None, None))
    monkeypatch.setattr(face, "_detect", lambda *a: (
        np.stack([BOX]), np.array([0.6]), np.stack([LANDMARKS])))
    monkeypatch.setattr(face, "_embed_face", lambda *a: pytest.fail("weak face reached ArcFace"))
    updates = []
    face.run_index_job(SimpleNamespace(
        payload={}, report_progress=lambda p: updates.append(dict(p)), checkpoint=lambda: None))
    assert not app_db.query("SELECT id FROM faces")
    assert not app_db.query("SELECT id FROM video_faces")
    assert not app_db.query("SELECT id FROM persons")
    assert app_db.query("SELECT state FROM artifact_status WHERE entity_id=? AND artifact='face'", (image_id,))[0][0] == "ready"
    assert app_db.query("SELECT 1 FROM video_face_scans WHERE video_id=? AND ts=1", (video_id,))
    assert updates[-1]["phase"] == "done" and updates[-1]["done"] == 2
    assert not updates[-1]["errors"]
