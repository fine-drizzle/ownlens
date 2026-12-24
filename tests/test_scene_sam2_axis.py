"""The SAM2 silhouette scene axis: storage, outcomes and the inspection entry.

Neither SAM2 nor DINOv2 is loaded here. The segmentation result and the patch
tokens are both injected, so what is under test is the part that decides *what
a result means*: which images get a vector, which get an explicit "there was no
background", and which get flagged as unverifiable but still usable for the
background. Those three are one state each in ``artifact_status`` — collapsing
them was the failure mode the plan (§3.3) names.
"""
import json

import numpy as np
import pytest
from PIL import Image

from app import artifacts, person_masks, regions, sam2_seg, visual_model
from tests.conftest import (
    make_image, make_person_mask, make_segmentation as _result,
    patch_sam2_segmenter as _patch_segmenter, unit_vec,
)

DIM = 8
VKEY = visual_model.DEFAULT_VISUAL_MODEL
GEOM = {"patch": 14, "grid": (16, 16), "do_resize": True, "shortest_edge": 256,
        "resize_hw": (None, None), "do_center_crop": True, "crop_hw": (224, 224),
        "pixel_hw": (224, 224)}


def _image_on_disk(db, tmp_path, name="scene.jpg") -> int:
    """A pose-indexed image whose file really exists — the batch opens it."""
    path = tmp_path / name
    Image.new("RGB", (64, 48), (90, 120, 160)).save(path)
    image_id = make_image(db, str(path), unit_vec(512, 0))
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _patch_dino(monkeypatch, count=1):
    tokens = np.zeros((count, 16, 16, DIM), dtype=np.float32)
    tokens[:, :, :, 0] = 1.0
    tokens[:, :8, :, 1] = 1.0          # top half is distinguishable
    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (np.zeros((len(images), DIM), np.float32),
                                  tokens[:len(images)], GEOM))


def _person(status=person_masks.STATUS_READY, reason=None, instance_id=1):
    return make_person_mask(instance_id, status=status, reason=reason)


def _rows(db, image_id):
    return db.query("SELECT id, path FROM images WHERE id=?", (image_id,))


def _artifact(db, image_id):
    rows = db.query(
        "SELECT state, detail, error FROM artifact_status "
        "WHERE entity_type='image' AND entity_id=? AND artifact=?",
        (image_id, regions.SCENE_SAM2_ARTIFACT))
    return rows[0] if rows else None


# ---------- artifact vocabulary ----------

def test_no_evidence_and_ambiguous_are_settled_not_failures():
    assert "no_evidence" in artifacts.VALID_STATES
    assert "ambiguous" in artifacts.VALID_STATES
    assert artifacts.SETTLED_STATES == {"ready", "no_evidence", "ambiguous"}
    assert "failed" not in artifacts.SETTLED_STATES


def test_no_evidence_keeps_a_filterable_reason(app_db):
    image_id = make_image(app_db, "x.jpg", unit_vec(512, 0))

    artifacts.no_evidence("image", image_id, "probe", "people_fill_frame")

    row = app_db.query(
        "SELECT state, detail, progress FROM artifact_status WHERE entity_id=?",
        (image_id,))[0]
    assert row["state"] == "no_evidence"
    assert json.loads(row["detail"])["reason"] == "people_fill_frame"
    # Complete, so a progress bar does not sit below 100% forever.
    assert row["progress"] == 1.0


# ---------- the batch ----------

def test_a_usable_background_is_stored_and_marked_ready(app_db, tmp_path, monkeypatch):
    image_id = _image_on_disk(app_db, tmp_path)
    _patch_dino(monkeypatch)
    union = np.zeros((48, 64), dtype=bool)
    union[:24, :] = True                       # people take the top half
    _patch_segmenter(monkeypatch, _result((64, 48), union=union,
                                          people=[_person()]))

    counts = regions.index_scene_sam2_batch(_rows(app_db, image_id), VKEY)

    assert counts["stored"] == 1 and counts["no_scene"] == 0
    vectors = app_db.query(
        "SELECT vector FROM region_embeddings WHERE space=? AND ref_id=?",
        (regions.SCENE_SPACE_SAM2, image_id))
    assert len(vectors) == 1
    row = _artifact(app_db, image_id)
    assert row["state"] == "ready"
    detail = json.loads(row["detail"])
    assert detail["version"] == sam2_seg.MODEL_VERSION
    assert detail["people"][0]["status"] == person_masks.STATUS_READY
    assert detail["foreground_fraction"] == pytest.approx(0.5, abs=0.02)


def test_a_frame_full_of_people_is_no_evidence_not_an_error(app_db, tmp_path, monkeypatch):
    """A close-up genuinely has no background. That is a finished answer."""
    image_id = _image_on_disk(app_db, tmp_path)
    _patch_dino(monkeypatch)
    _patch_segmenter(monkeypatch, _result(
        (64, 48), union=np.ones((48, 64), dtype=bool), people=[_person()]))

    counts = regions.index_scene_sam2_batch(_rows(app_db, image_id), VKEY)

    assert counts["stored"] == 0 and counts["no_scene"] == 1
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE space=? AND ref_id=?",
        (regions.SCENE_SPACE_SAM2, image_id))
    row = _artifact(app_db, image_id)
    assert row["state"] == "no_evidence"
    assert json.loads(row["detail"])["reason"] == "people_fill_frame"
    # Marked as looked-at, so the next backfill does not pick it up again.
    assert not regions.pending_image_rows(regions.AXIS_SCENE_SAM2)


def test_unverified_silhouettes_still_yield_a_background_vector(app_db, tmp_path, monkeypatch):
    """Ambiguous is about *attribution*, which the background axis does not need.

    The vector is stored; the row records that no person in it may be trusted
    for a garment crop.
    """
    image_id = _image_on_disk(app_db, tmp_path)
    _patch_dino(monkeypatch)
    union = np.zeros((48, 64), dtype=bool)
    union[:12, :] = True
    _patch_segmenter(monkeypatch, _result(
        (64, 48), status=person_masks.STATUS_AMBIGUOUS, union=union,
        people=[_person(status=person_masks.STATUS_AMBIGUOUS,
                        reason="no_confident_keypoints")]))

    counts = regions.index_scene_sam2_batch(_rows(app_db, image_id), VKEY)

    assert counts["stored"] == 1 and counts["ambiguous"] == 1
    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE space=? AND ref_id=?",
        (regions.SCENE_SPACE_SAM2, image_id))
    row = _artifact(app_db, image_id)
    assert row["state"] == "ambiguous"
    assert json.loads(row["detail"])["reason"] == "unverified_silhouettes"


def test_a_box_fallback_is_counted_and_recorded(app_db, tmp_path, monkeypatch):
    image_id = _image_on_disk(app_db, tmp_path)
    _patch_dino(monkeypatch)
    union = np.zeros((48, 64), dtype=bool)
    union[:12, :] = True
    _patch_segmenter(monkeypatch, _result(
        (64, 48), union=union, sources=("box",),
        people=[_person(status=person_masks.STATUS_NO_EVIDENCE,
                        reason="mask_is_the_box")]))

    counts = regions.index_scene_sam2_batch(_rows(app_db, image_id), VKEY)

    assert counts["fallback_images"] == 1
    detail = json.loads(_artifact(app_db, image_id)["detail"])
    assert detail["sources"] == ["box"]
    assert detail["people"][0]["reason"] == "mask_is_the_box"


def test_a_segmentation_failure_is_not_marked_done(app_db, tmp_path, monkeypatch):
    """An error must never look like a finished image, or it is never retried."""
    image_id = _image_on_disk(app_db, tmp_path)
    _patch_dino(monkeypatch)
    _patch_segmenter(monkeypatch, _result(
        (64, 48), status=person_masks.STATUS_ERROR, reason="RuntimeError: cuda oom"))

    counts = regions.index_scene_sam2_batch(_rows(app_db, image_id), VKEY)

    assert counts["stored"] == 0 and counts["errors"]
    assert _artifact(app_db, image_id)["state"] == "failed"
    assert regions.pending_image_rows(regions.AXIS_SCENE_SAM2)


def test_an_unreadable_file_fails_that_image_only(app_db, tmp_path, monkeypatch):
    good = _image_on_disk(app_db, tmp_path, "good.jpg")
    missing = make_image(app_db, str(tmp_path / "gone.jpg"), unit_vec(512, 0))
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (app_db.now(), missing))
    _patch_dino(monkeypatch)
    union = np.zeros((48, 64), dtype=bool)
    union[:12, :] = True
    _patch_segmenter(monkeypatch, _result((64, 48), union=union, people=[_person()]))

    rows = app_db.query(
        "SELECT id, path FROM images WHERE id IN (?,?) ORDER BY id", (missing, good))
    counts = regions.index_scene_sam2_batch(rows, VKEY)

    assert counts["stored"] == 1
    assert len(counts["errors"]) == 1
    assert _artifact(app_db, missing)["state"] == "failed"
    assert _artifact(app_db, good)["state"] == "ready"


# ---------- scheduling & reporting ----------

def test_the_optional_axis_is_never_in_the_default_backfill_set():
    assert regions.AXIS_SCENE_SAM2 not in regions.ALL_AXES
    assert regions.AXIS_SCENE_SAM2 in regions.REQUESTABLE_AXES


def test_a_repose_reopens_the_silhouette_axis(app_db, tmp_path):
    image_id = _image_on_disk(app_db, tmp_path)
    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [image_id])
    assert not regions.pending_image_rows(regions.AXIS_SCENE_SAM2)

    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   ("2999-01-01T00:00:00+00:00", image_id))

    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_SCENE_SAM2)] == [image_id]


@pytest.mark.parametrize("state", ["ready", "no_evidence"])
def test_silhouettes_from_an_older_segmenter_recipe_reopen_the_axis(app_db, tmp_path, state):
    """sam2 recipe r2 changed the prompts, so a mark made from r1 silhouettes no
    longer stands — for pending, the done count and the per-image answer alike.
    ready rows keep the version at the top of the detail, no_evidence rows
    one level down; both must be read."""
    image_id = _image_on_disk(app_db, tmp_path)
    regions.mark_indexed(regions.AXIS_SCENE_SAM2, [image_id])
    old = {"version": "sam2-old/r1"}
    if state == "ready":
        artifacts.ready("image", image_id, regions.SCENE_SAM2_ARTIFACT, detail=old)
    else:
        artifacts.no_evidence("image", image_id, regions.SCENE_SAM2_ARTIFACT,
                              "people_fill_frame", detail=old)

    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_SCENE_SAM2)] == [image_id]
    assert regions.axis_done_count(regions.AXIS_SCENE_SAM2) == 0
    assert not regions.image_axis_done(regions.AXIS_SCENE_SAM2, image_id)

    artifacts.ready("image", image_id, regions.SCENE_SAM2_ARTIFACT,
                    detail={"version": sam2_seg.MODEL_VERSION})
    assert not regions.pending_image_rows(regions.AXIS_SCENE_SAM2)
    assert regions.axis_done_count(regions.AXIS_SCENE_SAM2) == 1


def test_an_outcome_that_never_segmented_is_not_stale(app_db, tmp_path):
    """No people -> nothing was segmented -> no version recorded; re-running it
    would change nothing."""
    image_id = _image_on_disk(app_db, tmp_path)
    regions.mark_indexed(regions.AXIS_EXPOSURE_SAM2, [image_id])
    artifacts.no_evidence("image", image_id, regions.EXPOSURE_SAM2_ARTIFACT, "no_people")

    assert not regions.pending_image_rows(regions.AXIS_EXPOSURE_SAM2)


def test_backfill_api_refuses_the_axis_without_the_weights(api_client, app_db, monkeypatch):
    from app import sam2_seg
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: False)
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)

    response = api_client.post("/api/regions/backfill",
                               json={"axes": [regions.AXIS_SCENE_SAM2]})

    assert response.status_code == 409
    assert "SAM2" in response.json()["detail"]
    assert not app_db.query("SELECT 1 FROM jobs WHERE kind='backfill_regions'")


# ---------- inspection ----------

def test_reading_a_recorded_result_loads_no_model(api_client, app_db, tmp_path, monkeypatch):
    """Opening the check page must not be able to start inference."""
    image_id = _image_on_disk(app_db, tmp_path)
    _patch_dino(monkeypatch)
    union = np.zeros((48, 64), dtype=bool)
    union[:12, :] = True
    _patch_segmenter(monkeypatch, _result((64, 48), union=union, people=[_person()]))
    regions.index_scene_sam2_batch(_rows(app_db, image_id), VKEY)

    def explode(*_a, **_k):
        raise AssertionError("the GET must not segment anything")

    monkeypatch.setattr(person_masks, "segment_people", explode)

    body = api_client.get(f"/api/regions/scene-sam2/{image_id}").json()

    assert body["state"] == "ready"
    assert body["has_vector"] is True
    assert body["detail"]["people"][0]["status"] == person_masks.STATUS_READY


def test_an_unindexed_image_reads_as_pending_not_missing(api_client, app_db, tmp_path):
    image_id = _image_on_disk(app_db, tmp_path)

    body = api_client.get(f"/api/regions/scene-sam2/{image_id}").json()

    assert body["state"] == "pending"
    assert body["has_vector"] is False


def test_inspection_requires_the_weights(api_client, app_db, tmp_path, monkeypatch):
    from app import sam2_seg
    image_id = _image_on_disk(app_db, tmp_path)
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: False)

    response = api_client.post(f"/api/regions/scene-sam2/{image_id}/inspect")

    assert response.status_code == 409


def test_inspection_returns_masks_it_does_not_store(api_client, app_db, tmp_path, monkeypatch):
    from app import sam2_seg
    image_id = _image_on_disk(app_db, tmp_path)
    monkeypatch.setattr(sam2_seg, "is_downloaded", lambda: True)
    mask = np.zeros((48, 64), dtype=bool)
    mask[:12, :20] = True
    monkeypatch.setattr(
        person_masks, "segment_people",
        lambda image, people, **kw: _result(
            (64, 48), union=mask,
            people=[person_masks.PersonMask(
                index=0, instance_id=7, box_px=(0, 0, 20, 12),
                status=person_masks.STATUS_READY, mask=mask, owned=mask,
                scores={"sam_score": 0.9})]))

    body = api_client.post(f"/api/regions/scene-sam2/{image_id}/inspect").json()

    assert body["union"].startswith("data:image/png;base64,")
    assert body["people"][0]["mask"].startswith("data:image/png;base64,")
    assert body["people"][0]["usable_for_garments"] is True
    # Inspection is read-only: nothing about it lands in the index.
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE space=?", (regions.SCENE_SPACE_SAM2,))
    assert not app_db.query(
        "SELECT 1 FROM artifact_status WHERE artifact=?", (regions.SCENE_SAM2_ARTIFACT,))
