"""Phase 1: record person-clustering decisions without changing any clustering behavior.

This phase only accumulates data; expanding decisions into must-link / cannot-link
constraints is deferred to phase 3. The most important test here is
``test_recorded_decisions_do_not_change_clustering`` — it acts as a tripwire that
**should** fail once phase 3 lands, and must then be updated deliberately rather than
silently dropped.
"""
import json

import numpy as np
import pytest

from app import face
from tests.conftest import (
    add_face_row as _add_face,
    add_video_face_row as _add_video_face,
    make_image,
    make_video,
    unit_vec,
)


def _decisions(db):
    return db.query("SELECT id, kind, payload, undone_at FROM person_decisions ORDER BY id")


# ---- face_key: natural key stable across re-indexing ----

def test_face_key_round_trips_both_face_kinds():
    image_key = face.face_key(image_id=1042, face_idx=0)
    video_key = face.face_key(video_id=17, ts=45.2, face_idx=1)
    assert image_key == "i:1042:0"
    assert video_key == "v:17:45200:1"
    assert face.parse_face_key(image_key) == {
        "type": "image", "image_id": 1042, "face_idx": 0}
    assert face.parse_face_key(video_key) == {
        "type": "video_frame", "video_id": 17, "ts_ms": 45200, "face_idx": 1}


def test_face_key_rejects_incomplete_and_malformed_input():
    with pytest.raises(ValueError):
        face.face_key(video_id=3)          # missing ts
    with pytest.raises(ValueError):
        face.parse_face_key("i:1042")      # missing segment
    with pytest.raises(ValueError):
        face.parse_face_key("x:1:0")       # unrecognized prefix


def test_face_key_survives_reindex_although_face_id_does_not(app_db):
    image_id = make_image(app_db, "reindexed.jpg", unit_vec(4, 0))
    other_id = make_image(app_db, "other.jpg", unit_vec(4, 1))
    before_id = _add_face(app_db, image_id, unit_vec(2, 0))
    _add_face(app_db, other_id, unit_vec(2, 1))     # advance rowid high-water mark
    before_key = face.face_key(image_id=image_id, face_idx=0)

    # run_index_job deletes and re-inserts per image; reproduce that effect here.
    app_db.execute("DELETE FROM faces WHERE image_id=?", (image_id,))
    after_id = _add_face(app_db, image_id, unit_vec(2, 0))

    assert after_id != before_id
    assert face.face_key(image_id=image_id, face_idx=0) == before_key


# ---- All three decision kinds are recorded ----

def test_merge_records_member_snapshot_of_every_group(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    b = make_image(app_db, "b.jpg", unit_vec(4, 1))
    p1 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    p2 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    _add_face(app_db, a, unit_vec(2, 0), p1)
    _add_face(app_db, b, unit_vec(2, 0), p2)

    face.merge_persons(p1, [p2])

    rows = _decisions(app_db)
    assert [r["kind"] for r in rows] == ["merge"]
    payload = json.loads(rows[0]["payload"])
    # p2 no longer exists after merge, but the snapshot preserves who belonged to which cluster.
    assert payload["groups"] == [[f"i:{a}:0"], [f"i:{b}:0"]]
    assert not app_db.query("SELECT 1 FROM persons WHERE id=?", (p2,))


def test_merge_with_an_empty_source_records_nothing(app_db):
    a = make_image(app_db, "only.jpg", unit_vec(4, 0))
    p1 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    empty = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                           (None, app_db.now()))
    _add_face(app_db, a, unit_vec(2, 0), p1)

    face.merge_persons(p1, [empty])

    # Merging an empty person is not a judgment about who is the same individual.
    assert _decisions(app_db) == []


def test_split_records_both_sides_of_the_cannot_link(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    b = make_image(app_db, "b.jpg", unit_vec(4, 1))
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               ("Mixed", app_db.now()))
    stay = _add_face(app_db, a, unit_vec(2, 0), person_id)
    wrong = _add_face(app_db, b, unit_vec(2, 1), person_id)

    face.split_faces(person_id, [wrong], "Someone else")

    rows = [r for r in _decisions(app_db) if r["kind"] == "split"]
    assert len(rows) == 1
    payload = json.loads(rows[0]["payload"])
    assert payload["out"] == [f"i:{b}:0"]
    assert payload["stay"] == [f"i:{a}:0"]
    assert stay and wrong  # both faces still exist, just in different persons


def test_split_of_every_face_records_nothing(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               (None, app_db.now()))
    only = _add_face(app_db, a, unit_vec(2, 0), person_id)

    face.split_faces(person_id, [only])

    # Without a remaining side, there is no "does not belong here" — just a moved person container.
    assert _decisions(app_db) == []


def test_split_snapshot_covers_video_frame_faces(app_db):
    video_id = make_video(app_db, "clip.mp4")
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               (None, app_db.now()))
    _add_video_face(app_db, video_id, 1.0, unit_vec(2, 0), person_id, idx=0)
    wrong = _add_video_face(app_db, video_id, 3.0, unit_vec(2, 1), person_id, idx=0)

    face.split_faces(person_id, [-wrong])

    payload = json.loads(_decisions(app_db)[0]["payload"])
    assert payload["out"] == [f"v:{video_id}:3000:0"]
    assert payload["stay"] == [f"v:{video_id}:1000:0"]


def test_naming_a_person_records_a_confirm_but_clearing_does_not(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               (None, app_db.now()))
    _add_face(app_db, a, unit_vec(2, 0), person_id)

    face.rename_person(person_id, "  Alice  ")
    face.rename_person(person_id, "")

    rows = _decisions(app_db)
    assert [r["kind"] for r in rows] == ["confirm"]
    payload = json.loads(rows[0]["payload"])
    assert payload["name"] == "Alice"
    assert payload["members"] == [f"i:{a}:0"]
    assert app_db.query("SELECT name FROM persons WHERE id=?",
                        (person_id,))[0]["name"] is None


def test_record_decision_rejects_unknown_kinds(app_db):
    with pytest.raises(ValueError):
        face.record_decision("rename", {})


# ---- Listing and undo ----

def test_list_and_undo_decisions(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    b = make_image(app_db, "b.jpg", unit_vec(4, 1))
    p1 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    p2 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    _add_face(app_db, a, unit_vec(2, 0), p1)
    _add_face(app_db, b, unit_vec(2, 0), p2)
    face.rename_person(p1, "Alice")
    face.merge_persons(p1, [p2])

    listed = face.list_decisions()
    assert [d["kind"] for d in listed] == ["merge", "confirm"]   # newest first
    assert listed[0]["summary"] == {"groups": 2, "faces": 2}
    assert listed[1]["summary"] == {"name": "Alice", "faces": 1}
    assert all(d["undone_at"] is None for d in listed)

    assert face.undo_decision(listed[0]["id"]) is True
    assert face.undo_decision(listed[0]["id"]) is False   # already undone
    with pytest.raises(KeyError):
        face.undo_decision(9999)

    after = face.list_decisions()
    assert after[0]["undone_at"] is not None
    # Undo does not move faces back: a merged-away person is not restored.
    assert not app_db.query("SELECT 1 FROM persons WHERE id=?", (p2,))


def test_person_faces_exposes_face_key(app_db):
    image_id = make_image(app_db, "a.jpg", unit_vec(4, 0))
    video_id = make_video(app_db, "clip.mp4")
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               (None, app_db.now()))
    _add_face(app_db, image_id, unit_vec(2, 0), person_id, idx=2)
    _add_video_face(app_db, video_id, 0.5, unit_vec(2, 0), person_id, idx=1)

    keys = [f["face_key"] for f in face.person_faces(person_id)]
    assert keys == [f"i:{image_id}:2", f"v:{video_id}:500:1"]
    assert keys == face.person_face_keys(person_id)


# ---- Tripwire: phase 1 must not alter clustering ----

def _cluster_fixture(db):
    """Synthetic faces that make greedy clustering yield 2 clusters, with two faces in the same photo that must stay separate."""
    first = make_image(db, "first.jpg", unit_vec(4, 0))
    second = make_image(db, "second.jpg", unit_vec(4, 1))
    third = make_image(db, "third.jpg", unit_vec(4, 2))
    _add_face(db, first, np.array([1.0, 0.0], np.float32), idx=0)
    _add_face(db, first, np.array([0.0, 1.0], np.float32), idx=1)
    _add_face(db, second, np.array([0.99, 0.01], np.float32), idx=0)
    _add_face(db, third, np.array([0.02, 0.98], np.float32), idx=0)
    return first, second, third


def _clustering_shape(db):
    """Reduce clustering output to face-equivalence sets independent of numeric person IDs."""
    rows = db.query("SELECT image_id, face_idx, person_id FROM faces ORDER BY id")
    groups = {}
    for row in rows:
        groups.setdefault(row["person_id"], []).append(
            face.face_key(image_id=row["image_id"], face_idx=row["face_idx"]))
    return sorted(sorted(keys) for keys in groups.values())


def test_recorded_decisions_do_not_change_clustering(app_db):
    """Tripwire — this test **should** fail once phase 3 (constrained reclustering) ships.

    When it fails, deliberately update it to assert that constraints take effect instead
    of deleting it. It exists to guard against silently reshuffling the entire people
    page when a user clicks merge.
    """
    _cluster_fixture(app_db)
    baseline = _clustering_shape(app_db)
    assert face.assign_unassigned() == 4
    clean = _clustering_shape(app_db)
    assert baseline != clean and len(clean) == 2

    # Same data, but pre-seed decisions that conflict with the clustering result:
    # a merge declaring two differently clustered faces as the same person, and a split separating two faces in the same cluster.
    app_db.execute("DELETE FROM faces")
    app_db.execute("DELETE FROM persons")
    app_db.execute("DELETE FROM images")
    first, second, _third = _cluster_fixture(app_db)
    face.record_decision("merge", {"groups": [[f"i:{first}:0"], [f"i:{first}:1"]]})
    face.record_decision("split", {"out": [f"i:{second}:0"], "stay": [f"i:{first}:0"]})
    face.record_decision("confirm", {"name": "Alice", "members": [f"i:{first}:1"]})

    assert face.assign_unassigned() == 4
    assert _clustering_shape(app_db) == clean


def test_clustering_itself_records_no_decisions(app_db):
    """Decisions are made by the user, not by the clusterer."""
    _cluster_fixture(app_db)
    face.assign_unassigned()
    assert _decisions(app_db) == []


# ---- API ----

def test_decisions_api_lists_and_undoes(api_client, app_db):
    face.set_enabled(True)
    a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    b = make_image(app_db, "b.jpg", unit_vec(4, 1))
    p1 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    p2 = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                        (None, app_db.now()))
    _add_face(app_db, a, unit_vec(2, 0), p1)
    _add_face(app_db, b, unit_vec(2, 0), p2)

    assert api_client.post("/api/persons/merge",
                           json={"target_id": p1, "source_ids": [p2]}).status_code == 200

    listed = api_client.get("/api/persons/decisions")
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert len(body) == 1 and body[0]["kind"] == "merge"

    undo = api_client.post(f"/api/persons/decisions/{body[0]['id']}/undo")
    assert undo.status_code == 200 and undo.json() == {"ok": True, "changed": True}
    again = api_client.post(f"/api/persons/decisions/{body[0]['id']}/undo")
    assert again.json() == {"ok": True, "changed": False}
    assert api_client.post("/api/persons/decisions/9999/undo").status_code == 404

    assert api_client.get("/api/persons/decisions").json()[0]["undone_at"] is not None


def test_decisions_route_is_not_shadowed_by_person_id_route(api_client, app_db):
    """/api/persons/decisions must be registered before /api/persons/{person_id}/...
    — including the bare GET /api/persons/{person_id} (otherwise "decisions" is parsed
    as an int path param and returns 422)."""
    face.set_enabled(True)
    assert api_client.get("/api/persons/decisions").json() == []
    # Existing routes sharing the prefix still work.
    assert api_client.get("/api/persons/12345/faces").status_code == 404
    assert api_client.get("/api/persons/12345").status_code == 404


def test_person_detail_api_backs_the_person_album_header(api_client, app_db):
    """Header for the person detail view: single-person counts and cover without fetching the full list."""
    face.set_enabled(True)
    img_a = make_image(app_db, "a.jpg", unit_vec(4, 0))
    img_b = make_image(app_db, "b.jpg", unit_vec(4, 1))
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               ("Alice", app_db.now()))
    _add_face(app_db, img_a, unit_vec(2, 0), person_id)
    _add_face(app_db, img_b, unit_vec(2, 0), person_id)

    body = api_client.get(f"/api/persons/{person_id}").json()
    assert body["id"] == person_id
    assert body["name"] == "Alice"
    assert body["image_count"] == 2
    assert body["cover_image_id"] == img_a

    # Actual media list goes through search's person filter with album-style browse params, no text query needed.
    listed = api_client.get(f"/api/search?persons={person_id}&sort=added").json()
    assert sorted(it["id"] for it in listed["items"]) == sorted([img_a, img_b])


def test_person_faces_api_returns_face_key(api_client, app_db):
    face.set_enabled(True)
    image_id = make_image(app_db, "a.jpg", unit_vec(4, 0))
    person_id = app_db.execute("INSERT INTO persons(name, created_at) VALUES (?,?)",
                               (None, app_db.now()))
    _add_face(app_db, image_id, unit_vec(2, 0), person_id)

    body = api_client.get(f"/api/persons/{person_id}/faces").json()
    assert [f["face_key"] for f in body] == [f"i:{image_id}:0"]
