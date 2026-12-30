"""The interaction axis, stage 4a: one DINO vector over the union box of the
closest pair of people.

4a is deliberately the cheapest thing that could work — no pose_pairs table,
no geometry descriptor — because RTMPose is top-down and its per-person
skeletons are *least* trustworthy exactly when the interaction is tightest.
So what is tested here is the part that decides whether the input is any good:
which pair gets picked, when there is no pair at all, and that a low-quality
detection never becomes one half of one.
"""
import json

import numpy as np
import pytest
from PIL import Image as PILImage

from app import indexer, pose, regions, search, visual_model
from tests.conftest import insert_pose_instance, make_image, unit_vec

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL
GOOD_Q = float(pose.strictness_params(pose.DEFAULT_STRICTNESS)["min_quality"]) + 0.1
BAD_Q = float(pose.strictness_params(pose.DEFAULT_STRICTNESS)["min_quality"]) - 0.01


def _image(db, path, pose_indexed=True) -> int:
    image_id = make_image(db, path, unit_vec(512, 0))
    if pose_indexed:
        db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _person(db, image_id, bbox, quality=GOOD_Q, person_idx=0) -> int:
    instance_id = insert_pose_instance(db, image_id, person_idx=person_idx,
                                       quality=quality)
    db.execute("UPDATE pose_instances SET bbox=? WHERE id=?",
               (json.dumps(list(bbox)), instance_id))
    return instance_id


def _photo(tmp_path, name="pair.jpg", size=(600, 400)):
    path = tmp_path / name
    PILImage.new("RGB", size, (60, 90, 120)).save(path)
    return str(path)


# ---------- which pair, if any ----------

def test_overlapping_beats_merely_close():
    """Two people leaning on each other must win over two strangers who happen
    to stand nearer the middle of the frame."""
    touching = regions.pair_affinity([0.10, 0.1, 0.30, 0.9], [0.25, 0.1, 0.45, 0.9])
    apart = regions.pair_affinity([0.60, 0.1, 0.70, 0.9], [0.72, 0.1, 0.82, 0.9])
    assert touching > 1.0 >= apart > 0.0


def test_people_at_opposite_ends_are_not_a_pair():
    assert regions.pair_affinity([0.0, 0.1, 0.15, 0.9], [0.85, 0.1, 1.0, 0.9]) is None


def test_a_vertical_gap_also_disqualifies():
    """Same column, but one person is at the top of a tall shot and the other
    at the bottom — adjacency on one axis is not adjacency."""
    assert regions.pair_affinity([0.4, 0.00, 0.6, 0.20], [0.4, 0.80, 0.6, 1.00]) is None


def test_degenerate_boxes_have_no_affinity():
    assert regions.pair_affinity([0.4, 0.4, 0.4, 0.8], [0.4, 0.4, 0.6, 0.8]) is None


def test_best_pair_picks_the_interacting_two_out_of_three():
    boxes = [[0.05, 0.1, 0.25, 0.9],     # 0: alone on the left
             [0.55, 0.1, 0.75, 0.9],     # 1 and 2 overlap
             [0.65, 0.1, 0.85, 0.9]]
    assert regions.best_pair(boxes) == (1, 2)
    assert regions.best_pair(boxes[:1]) is None
    assert regions.best_pair([boxes[0], boxes[1]]) is None      # too far apart


def test_union_box_covers_both_and_stays_inside_the_frame():
    box = regions.union_box([-0.1, 0.2, 0.5, 0.8], [0.4, 0.1, 1.4, 0.6])
    assert box == (0.0, 0.1, 1.0, 0.8)


# ---------- indexing ----------

def test_one_pair_vector_per_image(app_db, monkeypatch, tmp_path):
    db = app_db
    path = _photo(tmp_path)
    image_id = _image(db, path)
    _person(db, image_id, [0.10, 0.1, 0.40, 0.9], person_idx=0)
    _person(db, image_id, [0.35, 0.1, 0.65, 0.9], person_idx=1)
    _person(db, image_id, [0.90, 0.1, 1.00, 0.9], person_idx=2)

    seen = {}

    def fake_dino(images, key=None):
        seen["n"] = len(images)
        seen["size"] = images[0].size
        return np.stack([unit_vec(DIM, i) for i in range(len(images))])

    monkeypatch.setattr(visual_model, "embed_images", fake_dino)
    stored, skipped, errors = regions.index_interaction_batch(
        [{"id": image_id, "path": path}], VKEY)

    assert (stored, skipped, errors) == (1, 0, [])
    assert seen["n"] == 1                     # K=1: one pair per image, not three
    # the crop is the union of the two overlapping boxes, not the whole frame
    assert seen["size"] == (int(0.65 * 600) - int(0.10 * 600), 400 - 2 * int(0.1 * 400))
    assert regions.get_vector(regions.SCOPE_IMAGE, image_id,
                              regions.PAIR_SPACE, VKEY) is not None
    assert regions.pending_image_rows(regions.AXIS_INTERACTION) == []


def test_a_lone_person_is_done_without_a_vector(app_db, monkeypatch, tmp_path):
    db = app_db
    path = _photo(tmp_path)
    image_id = _image(db, path)
    _person(db, image_id, [0.3, 0.1, 0.7, 0.9])
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda *a, **k: pytest.fail("nothing to embed"))

    stored, skipped, errors = regions.index_interaction_batch(
        [{"id": image_id, "path": path}], VKEY)
    assert (stored, skipped, errors) == (0, 1, [])
    assert regions.pending_image_rows(regions.AXIS_INTERACTION) == []
    assert regions.axis_done_count(regions.AXIS_INTERACTION) == 1


def test_a_bad_skeleton_never_becomes_half_a_pair(app_db, monkeypatch, tmp_path):
    """A pair built on a failed detection would teach 'similar interaction' to
    match the detector's mistakes — better to have no vector."""
    db = app_db
    path = _photo(tmp_path)
    image_id = _image(db, path)
    _person(db, image_id, [0.10, 0.1, 0.40, 0.9], person_idx=0)
    _person(db, image_id, [0.35, 0.1, 0.65, 0.9], quality=BAD_Q, person_idx=1)
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda *a, **k: pytest.fail("nothing to embed"))

    stored, skipped, _ = regions.index_interaction_batch(
        [{"id": image_id, "path": path}], VKEY)
    assert (stored, skipped) == (0, 1)
    assert regions.axis_done_count(regions.AXIS_INTERACTION) == 1


def test_the_photo_is_only_opened_when_there_is_a_pair(app_db, monkeypatch):
    """A one-person library would otherwise pay a full decode per image for an
    axis that produces nothing."""
    db = app_db
    image_id = _image(db, "not-on-disk.jpg")
    _person(db, image_id, [0.3, 0.1, 0.7, 0.9])
    stored, _, errors = regions.index_interaction_batch(
        [{"id": image_id, "path": "not-on-disk.jpg"}], VKEY)
    assert (stored, errors) == (0, [])       # never touched the missing file
    assert regions.pending_image_rows(regions.AXIS_INTERACTION) == []


def test_an_encoder_failure_leaves_the_image_pending(app_db, monkeypatch, tmp_path):
    db = app_db
    path = _photo(tmp_path)
    image_id = _image(db, path)
    _person(db, image_id, [0.10, 0.1, 0.40, 0.9], person_idx=0)
    _person(db, image_id, [0.35, 0.1, 0.65, 0.9], person_idx=1)

    def boom(*a, **k):
        raise RuntimeError("no model here")

    monkeypatch.setattr(visual_model, "embed_images", boom)
    stored, skipped, errors = regions.index_interaction_batch(
        [{"id": image_id, "path": path}], VKEY)
    # skipped stays 0: the backfill job reads stored + skipped == 0 as "this run
    # achieved nothing", and a failure counted as progress would hide that.
    assert stored == 0 and skipped == 0 and len(errors) == 1
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_INTERACTION)] == [image_id]


def test_an_unreadable_file_is_an_error_not_a_completion(app_db, monkeypatch):
    db = app_db
    image_id = _image(db, "gone.jpg")
    _person(db, image_id, [0.10, 0.1, 0.40, 0.9], person_idx=0)
    _person(db, image_id, [0.35, 0.1, 0.65, 0.9], person_idx=1)
    stored, _, errors = regions.index_interaction_batch(
        [{"id": image_id, "path": "gone.jpg"}], VKEY)
    assert stored == 0 and len(errors) == 1
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_INTERACTION)] == [image_id]


# ---------- ranking & API ----------

def test_similar_interaction_ranks_in_its_own_space(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    qid = _image(db, "q.jpg")
    near = _image(db, "near.jpg")
    far = _image(db, "far.jpg")
    _image(db, "no-pair.jpg")               # eligible, never produced a vector
    regions.store(regions.SCOPE_IMAGE, qid, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 0))
    regions.store(regions.SCOPE_IMAGE, near, regions.PAIR_SPACE, VKEY,
                  np.float32([0.9, 0.436] + [0.0] * (DIM - 2)))
    regions.store(regions.SCOPE_IMAGE, far, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 1))
    search.invalidate_embedding_cache()

    r = api_client.get(f"/api/similar/{qid}?space=interaction")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [it["id"] for it in body["items"]] == [near, far]
    assert body["items"][0]["explain"]["space"] == regions.PAIR_SPACE


def test_interaction_explains_a_missing_vector(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    res = search.similar_region(1, regions.PAIR_SPACE, limit=10)
    assert res["total"] == 0 and "互動索引" in res["message"]

    other = _image(db, "other.jpg")
    regions.store(regions.SCOPE_IMAGE, other, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 0))
    solo = _image(db, "solo.jpg")
    search.invalidate_embedding_cache()
    # Not yet processed -> offers build button; already processed with no pair -> no button.
    res = search.similar_region(solo, regions.PAIR_SPACE, limit=10)
    assert res["total"] == 0 and "索引" in res["message"]
    db.execute("UPDATE images SET pair_indexed_at=? WHERE id=?", (db.now(), solo))
    res = search.similar_region(solo, regions.PAIR_SPACE, limit=10)
    assert res["total"] == 0 and "沒有互動向量" in res["message"]


def test_interaction_is_a_neighborhood_axis(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    qid = _image(db, "q.jpg")
    match = _image(db, "match.jpg")
    regions.store(regions.SCOPE_IMAGE, qid, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 0))
    regions.store(regions.SCOPE_IMAGE, match, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 0))
    search.invalidate_embedding_cache()

    assert "interaction" in search.NEIGHBORHOOD_AXES
    body = api_client.get(f"/api/neighborhood/{qid}?w_interaction=1").json()
    assert [it["id"] for it in body["items"]] == [match]
    assert body["axes"]["interaction"]["space"] == regions.PAIR_SPACE


def test_default_backfill_excludes_interaction(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    _image(app_db, "pending-default.jpg")
    job_id = indexer.start_regions_backfill()
    payload = json.loads(app_db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]["payload"])
    assert regions.AXIS_INTERACTION not in payload["axes"]
    assert payload["axes"]


def test_backfill_can_run_the_interaction_axis_alone(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    _image(db, "pending.jpg")
    job_id = indexer.start_regions_backfill(axes=[regions.AXIS_INTERACTION])
    payload = json.loads(db.query("SELECT payload FROM jobs WHERE id=?",
                                  (job_id,))[0]["payload"])
    assert payload["axes"] == [regions.AXIS_INTERACTION]
    assert regions.status()["spaces"][regions.AXIS_INTERACTION]["pending"] == 1


def test_coverage_counts_what_was_looked_at_not_what_was_stored(app_db, monkeypatch):
    """Most photos legitimately have no pair. If coverage counted vectors, a
    fully built axis would nag "50% coverage" forever and the UI would tell the
    user to go build an index that is already finished."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    qid = _image(db, "q.jpg")
    match = _image(db, "match.jpg")
    solo = _image(db, "solo.jpg")               # looked at, no pair, no vector
    regions.store(regions.SCOPE_IMAGE, qid, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 0))
    regions.store(regions.SCOPE_IMAGE, match, regions.PAIR_SPACE, VKEY, unit_vec(DIM, 0))
    regions.mark_indexed(regions.AXIS_INTERACTION, [qid, match, solo])
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_region(qid, regions.PAIR_SPACE)
    assert scores == {("image", match): pytest.approx(1.0)}
    assert warning is None                      # finished means finished
    assert meta["coverage"] == 1.0 and meta["vectors"] == 2

    # …and an axis that really is half-built still says so
    half = _image(db, "half.jpg")
    scores, warning, meta = search._axis_region(qid, regions.PAIR_SPACE)
    assert meta["coverage"] == 0.75 and meta["reach"] == "unbuilt"
    assert "還差 1 張" in warning          # a count, not a percentage
    assert ("image", half) not in scores
