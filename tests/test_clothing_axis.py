"""The clothing axis: "wearing something like this".

Neither DINOv2 nor CLIP is loaded here. What is tested is the part that is
easy to get silently wrong: deriving upper/lower garment boxes from Halpe-26
keypoints (and falling back to the person box when joints are missing),
refusing crops too small to carry garment detail, the colour histogram that
exists precisely because both encoders confuse black with navy, and the
person→image collapse plus rank-level fusion of the three families.
"""
import json
import os

import numpy as np
import pytest
from PIL import Image as PILImage

from app import garment, indexer, models, pose, regions, search, util, visual_model
from tests.conftest import (
    PRIMARY_MODEL, add_image_row, add_pose_row, make_image, make_video, make_video_frame,
    seed_composition_person, unit_vec, write_image_file,
)

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL
THRESH = float(pose.config()["visibility_threshold"])



def _images(out):
    """`clothing_scores` returns candidate keys (("image", id) / ("video", video_id, ts)).
    This file asserts rankings between photos, so flatten back to image_id."""
    scores, warning, meta = out
    return {c[1]: v for c, v in scores.items() if c[0] == "image"}, warning, meta

def _kp(**overrides) -> np.ndarray:
    """A (26,3) Halpe-26 array with every joint invisible, then whatever the
    test raises. Storing x,y,score is what the pose pass writes to kp2d."""
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    for joint, (x, y) in overrides.items():
        kp[getattr(pose, joint)] = (x, y, 0.9)
    return kp


STANDING = dict(L_SH=(0.60, 0.30), R_SH=(0.40, 0.30),
                L_HIP=(0.58, 0.55), R_HIP=(0.42, 0.55),
                L_KN=(0.57, 0.80), R_KN=(0.43, 0.80))


def _person(db, image_id, kp: np.ndarray, bbox=None, person_idx=0) -> int:
    return seed_composition_person(db, image_id, kp=kp, bbox=bbox, person_idx=person_idx)


def _cloth_image(db, path, pose_indexed=True) -> int:
    image_id = make_image(db, path, unit_vec(512, 0))
    if pose_indexed:
        db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _finished(db):
    """Mark every eligible image as looked-at by the clothing axis.

    Tests that store vectors by hand are simulating a *finished* index; without
    the marks the axis is legitimately `unbuilt` and says so, which is the one
    thing those tests are not about.
    """
    ids = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE pose_indexed_at IS NOT NULL")]
    regions.mark_indexed(regions.AXIS_CLOTHING, ids)


def _store_person(instance_id, *, upper=None, lower=None, family="dino",
                  model=VKEY, scope=regions.SCOPE_POSE_INSTANCE):
    for part, vec in (("upper", upper), ("lower", lower)):
        if vec is not None:
            regions.store(scope, instance_id, regions.cloth_space(part, family),
                          model, vec)


def _video_person(db, video_id, ts, person_idx=0) -> int:
    kp = _kp(**STANDING)
    desc = np.zeros(pose.N_BONES * 2, dtype=np.float32)
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    return db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), 0.8, pose.ORIENTATION_UNKNOWN, 0.0,
         pose.FACING_UNKNOWN, 0.0))


# ---------- garment boxes from keypoints ----------

def test_upper_and_lower_boxes_come_from_the_joints():
    boxes = regions.body_boxes(_kp(**STANDING), None, THRESH)
    assert set(boxes) == {"upper", "lower"}
    ux0, uy0, ux1, uy1 = boxes["upper"]
    lx0, ly0, lx1, ly1 = boxes["lower"]
    # upper spans shoulders→hips, lower hips→knees
    assert uy0 < 0.30 and uy1 > 0.55 and ly0 < 0.55 and ly1 > 0.80
    # widened sideways: a garment is wider than the skeleton it hangs on
    assert ux0 < 0.40 and ux1 > 0.60
    assert 0.0 <= ux0 and ux1 <= 1.0 and 0.0 <= ly0 and ly1 <= 1.0


def test_knees_missing_falls_back_to_ankles():
    kp = _kp(**{k: v for k, v in STANDING.items() if not k.startswith("L_KN")
                and not k.startswith("R_KN")},
             L_AN=(0.57, 0.95), R_AN=(0.43, 0.95))
    boxes = regions.body_boxes(kp, None, THRESH)
    assert boxes["lower"][3] > 0.90


def test_no_joints_falls_back_to_splitting_the_person_box():
    """A rough torso crop still beats no clothing signal — but only when there
    is a box to split."""
    boxes = regions.body_boxes(_kp(), [0.2, 0.0, 0.8, 1.0], THRESH)
    assert set(boxes) == {"upper", "lower"}
    assert boxes["upper"][1] > 0.0          # head is not clothing
    assert boxes["lower"][3] == pytest.approx(1.0)

    assert regions.body_boxes(_kp(), None, THRESH) == {}


def test_the_fallback_takes_its_width_from_the_box_height():
    """The person box is a *detection*: it contains the limbs. Splitting it
    across its full width makes an outstretched arm's background into the
    garment — and nothing downstream would ever notice."""
    boxes = regions.body_boxes(_kp(), [0.2, 0.0, 0.8, 1.0], THRESH)

    width = boxes["upper"][2] - boxes["upper"][0]
    assert width == pytest.approx(regions.FALLBACK_TORSO_WIDTH, abs=0.01)
    assert (boxes["upper"][0] + boxes["upper"][2]) / 2 == pytest.approx(0.5)
    assert boxes["lower"][:1] == boxes["upper"][:1]     # one body, one width


def test_the_fallback_never_widens_past_the_box_itself():
    """A head-and-shoulders box is narrower than 0.38 of its height; guessing a
    torso wider than the detection would crop in the neighbours."""
    boxes = regions.body_boxes(_kp(), [0.45, 0.0, 0.55, 1.0], THRESH)

    assert boxes["upper"][0] == pytest.approx(0.45)
    assert boxes["upper"][2] == pytest.approx(0.55)


def test_a_box_too_wide_to_be_one_standing_person_gets_no_fallback():
    """Arms out, seated behind a desk, or two people in one box: no vertical
    split of that rectangle means anything; omit rather than guess wrongly."""
    assert regions.body_boxes(_kp(), [0.05, 0.0, 0.95, 1.0], THRESH) == {}


def test_the_width_test_is_made_in_pixels_not_in_normalized_units():
    """On a 16:9 frame a *square* box measures 0.28 x 0.50; comparing those two
    numbers directly would call it narrow and split it anyway."""
    square_on_wide = [0.36, 0.0, 0.64, 0.5]        # 0.28 x 0.50 → square in px

    assert regions.body_boxes(_kp(), square_on_wide, THRESH, aspect=16 / 9) == {}
    assert regions.body_boxes(_kp(), square_on_wide, THRESH, aspect=1.0) != {}


def test_low_confidence_joints_are_ignored():
    kp = _kp(**STANDING)
    kp[:, 2] = THRESH - 0.01
    assert regions.body_boxes(kp, None, THRESH) == {}


def test_a_tiny_crop_is_refused():
    """A distant bystander carries no garment detail; embedding the smear
    would teach 'similar clothing' to match noise."""
    rgb = PILImage.new("RGB", (100, 100), (10, 20, 30))
    assert regions.crop_box(rgb, (0.0, 0.0, 0.1, 0.9)) is None      # 10px wide
    assert regions.crop_box(rgb, (0.0, 0.0, 0.5, 0.5)) is not None


def test_crop_box_is_clamped_to_the_image():
    rgb = PILImage.new("RGB", (100, 100), (10, 20, 30))
    crop = regions.crop_box(rgb, (-0.5, -0.5, 1.5, 1.5))
    assert crop.size == (100, 100)


# ---------- colour ----------


def test_garment_box_prefers_covered_boxes_over_the_skeleton():
    kept = [{"label": "FEMALE_BREAST_COVERED", "score": .9, "box": [.3, .2, .7, .4]},
            {"label": "BELLY_COVERED", "score": .8, "box": [.35, .4, .65, .5]}]
    skeleton = {"upper": [0.0, 0.0, 1.0, 1.0], "lower": [0.0, .5, 1.0, 1.0]}
    out = garment.garment_boxes(kept, skeleton)
    assert out["upper"]["source"] == "covered"
    # The union of both covered boxes, padded outward by GARMENT_PAD.
    assert out["upper"]["box"][0] < 0.3 and out["upper"]["box"][3] > 0.5
    assert out["lower"]["source"] == "skeleton"      # nothing said about the hips


def test_an_exposed_part_means_no_garment_not_a_skeleton_crop():
    kept = [{"label": "FEMALE_BREAST_EXPOSED", "score": .9, "box": [.3, .2, .7, .4]}]
    out = garment.garment_boxes(kept, {"upper": [0.0, 0.0, 1.0, 1.0]})
    assert out["upper"] == {"box": None, "source": "exposed", "labels": ["FEMALE_BREAST_EXPOSED"]}


def test_masked_colour_ignores_skin_around_the_garment():
    pixels = np.full((40, 40, 3), (210, 150, 120), dtype=np.uint8)
    pixels[10:30, 10:30] = (10, 10, 120)
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    mixed = regions.color_histogram(PILImage.fromarray(pixels))
    masked = regions.color_histogram(PILImage.fromarray(pixels), mask)
    navy = regions.color_histogram(PILImage.new("RGB", (20, 20), (10, 10, 120)))
    assert float(masked @ navy) > float(mixed @ navy)


def test_garment_palette_uses_only_mask_pixels():
    pixels = np.full((20, 20, 3), (220, 160, 125), dtype=np.uint8)
    pixels[5:15, 5:15] = (12, 20, 130)
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True
    palette = regions.garment_palette(PILImage.fromarray(pixels), mask)
    assert palette and palette[0]["hex"] == "#0c1482"
    assert palette[0]["share"] == 1.0


def test_a_nudenet_reindex_requeues_the_axes_that_read_its_boxes(app_db):
    """Clothing and exposure crops come from NudeNet boxes, so re-running
    NudeNet must requeue the image — otherwise rule changes leave coverage at
    100% with stale crops."""
    db = app_db
    image_id = _cloth_image(db, "requeue.jpg")
    _person(db, image_id, _kp(**STANDING))
    stamp = db.now()
    db.execute("UPDATE images SET cloth_indexed_at=?, cover_indexed_at=?, scene_indexed_at=? "
               "WHERE id=?", (stamp, stamp, stamp, image_id))
    assert regions.pending_image_rows(regions.AXIS_CLOTHING) == []
    assert regions.axis_done_count(regions.AXIS_CLOTHING) == 1
    assert regions.image_axis_done(regions.AXIS_EXPOSURE, image_id) is True

    db.execute("UPDATE images SET nudenet_indexed_at=? WHERE id=?", (db.now(), image_id))
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING)] == [image_id]
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_EXPOSURE)] == [image_id]
    assert regions.axis_done_count(regions.AXIS_CLOTHING) == 0
    assert regions.image_axis_done(regions.AXIS_EXPOSURE, image_id) is False
    # The scene axis does not read NudeNet, so it is unaffected.
    assert regions.pending_image_rows(regions.AXIS_SCENE) == []


def test_the_clothing_axis_needs_no_segmentation_checkpoint():
    """Dropped 2026-09-22: the crop comes from NudeNet's boxes, so the axis
    costs one 105MB download less and DINO never sees a skin mask again."""
    import importlib
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("app.clothing_parser")


def test_black_and_navy_are_far_apart_in_the_colour_histogram():
    """The whole reason the colour family exists: DINO and CLIP routinely call
    these the same garment."""
    black = regions.color_histogram(PILImage.new("RGB", (64, 64), (10, 10, 10)))
    navy = regions.color_histogram(PILImage.new("RGB", (64, 64), (10, 10, 120)))
    navy2 = regions.color_histogram(PILImage.new("RGB", (64, 64), (12, 14, 118)))
    assert float(black @ navy) < float(navy @ navy2)
    assert float(navy @ navy2) > 0.9


def test_colour_histogram_is_unit_length_and_fixed_width():
    hist = regions.color_histogram(PILImage.new("RGB", (30, 90), (200, 40, 40)))
    assert hist.shape == (sum(regions.COLOR_BINS),)
    assert float(np.linalg.norm(hist)) == pytest.approx(1.0, abs=1e-5)


def test_low_coverage_reduces_only_the_colour_route_weight():
    weights = search._clothing_family_weights({"upper": .10, "lower": .10})
    assert weights["dino"] == regions.CLOTH_FAMILY_WEIGHTS["dino"]
    assert weights["clip"] == regions.CLOTH_FAMILY_WEIGHTS["clip"]
    assert 0 < weights["color"] < regions.CLOTH_FAMILY_WEIGHTS["color"]
    assert search._cloth_color_reliability(.10, .10) < 1.0
    assert search._cloth_color_reliability(None, .10) == 1.0


def test_sam2_clothing_prefers_sam2_coverage_with_box_fallback(app_db):
    image_id = _cloth_image(app_db, "coverage.jpg")
    instance_id = _person(app_db, image_id, _kp(**STANDING))
    box = np.array([.9, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    sam2 = np.array([.2, .8, 1, 1], dtype=np.float32)
    regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                  regions.COVER_SPACE, regions.COVER_MODEL, box)
    regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                  regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2, sam2)
    search.invalidate_region_cache()

    old = search._coverage_by_instance(regions.SCOPE_POSE_INSTANCE,
                                       regions.RECIPE_BOX)
    new = search._coverage_by_instance(regions.SCOPE_POSE_INSTANCE,
                                       regions.RECIPE_SAM2)
    assert search._instance_confidence(old, instance_id, "upper") == pytest.approx(.9)
    assert search._instance_confidence(new, instance_id, "upper") == pytest.approx(.2)
    assert search._instance_confidence(new, instance_id, "lower") == pytest.approx(.8)


# ---------- indexing ----------

def test_index_clothing_stores_three_families_per_part(app_db, monkeypatch, tmp_path):
    db = app_db
    path = tmp_path / "person.jpg"
    PILImage.new("RGB", (400, 600), (40, 80, 160)).save(path)
    image_id = _cloth_image(db, str(path))
    instance_id = _person(db, image_id, _kp(**STANDING))

    seen = {}

    def fake_dino(images, key=None):
        seen["dino"] = len(images)
        return np.stack([unit_vec(DIM, i) for i in range(len(images))])

    def fake_clip(model, images):
        seen["clip"] = (model, len(images))
        return np.stack([unit_vec(64, i) for i in range(len(images))])

    monkeypatch.setattr(visual_model, "embed_images", fake_dino)
    monkeypatch.setattr(models, "embed_images", fake_clip)

    stored, missing, errors = regions.index_clothing_batch(
        [{"id": image_id, "path": str(path)}], VKEY, PRIMARY_MODEL)
    assert (stored, missing, errors) == (1, 0, [])
    assert seen["dino"] == 2 and seen["clip"] == (PRIMARY_MODEL, 2)   # upper + lower

    for part in regions.CLOTH_PARTS:
        assert regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                                  regions.cloth_space(part, "dino"), VKEY) is not None
        assert regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                                  regions.cloth_space(part, "clip"), PRIMARY_MODEL) is not None
        assert regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                                  regions.cloth_space(part, "color"),
                                  regions.COLOR_MODEL) is not None
    # the axis is done with this image even though it is a single person
    assert regions.pending_image_rows(regions.AXIS_CLOTHING) == []


def test_an_image_with_no_people_is_marked_done_not_retried(app_db, monkeypatch):
    db = app_db
    image_id = _cloth_image(db, "landscape.jpg")
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda *a, **k: pytest.fail("should not embed anything"))

    stored, missing, errors = regions.index_clothing_batch(
        [{"id": image_id, "path": "landscape.jpg"}], VKEY, PRIMARY_MODEL)
    assert (stored, missing, errors) == (0, 1, [])
    assert regions.pending_image_rows(regions.AXIS_CLOTHING) == []
    assert regions.axis_done_count(regions.AXIS_CLOTHING) == 1


def test_both_encoders_failing_leaves_the_image_pending(app_db, monkeypatch, tmp_path):
    """A technical failure is not an answer: colour alone would rank on hue and
    nothing else, so nothing is stored and the image comes back next run."""
    db = app_db
    path = tmp_path / "person.jpg"
    PILImage.new("RGB", (400, 600), (40, 80, 160)).save(path)
    image_id = _cloth_image(db, str(path))
    _person(db, image_id, _kp(**STANDING))

    def boom(*a, **k):
        raise RuntimeError("no model here")

    monkeypatch.setattr(visual_model, "embed_images", boom)
    monkeypatch.setattr(models, "embed_images", boom)

    stored, skipped, errors = regions.index_clothing_batch(
        [{"id": image_id, "path": str(path)}], VKEY, PRIMARY_MODEL)
    assert stored == 0 and len(errors) == 2
    # …and it is not reported as "skipped" either: the backfill job treats
    # stored + skipped == 0 as "this run achieved nothing", and a failure that
    # counts as progress would hide a completely broken encoder.
    assert skipped == 0
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING)] == [image_id]


def test_an_unreadable_file_is_an_error_not_a_completion(app_db, monkeypatch):
    db = app_db
    image_id = _cloth_image(db, "gone.jpg")
    _person(db, image_id, _kp(**STANDING))
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda *a, **k: np.zeros((0, DIM), dtype=np.float32))

    stored, _, errors = regions.index_clothing_batch(
        [{"id": image_id, "path": "gone.jpg"}], VKEY, PRIMARY_MODEL)
    assert stored == 0 and len(errors) == 1
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING)] == [image_id]


def test_clothing_crosses_the_photo_frame_boundary_without_mixing_instance_ids(
        app_db, monkeypatch):
    """Photo and video instance sequences both start at 1 and must not merge."""
    db = app_db
    db.set_setting("videos_enabled", "1")
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    photo = _cloth_image(db, "photo.jpg")
    photo_person = _person(db, photo, _kp(**STANDING))
    _store_person(photo_person, upper=unit_vec(DIM, 0))

    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 4.0, unit_vec(512, 0))
    frame_person = _video_person(db, video_id, 4.0)
    assert frame_person == photo_person       # independent sequences collide on purpose
    _store_person(frame_person, upper=unit_vec(DIM, 0),
                  scope=regions.SCOPE_VIDEO_POSE_INSTANCE)

    _finished(db)
    search.invalidate_embedding_cache()
    search.invalidate_region_cache()
    search.invalidate_video_cache()

    from_photo, warning, _ = search.clothing_scores(
        photo, include_images=False, include_frames=True)
    assert warning is None
    assert set(from_photo) == {("video", video_id, 4.0)}

    from_frame, warning, _ = search.clothing_scores(
        None, include_images=True, include_frames=False, frame=(video_id, 4.0))
    assert warning is None
    assert set(from_frame) == {("image", photo)}


def test_video_only_neighborhood_reaches_clothing_frames(app_db, monkeypatch):
    """`media=video` used to short-circuit clothing before calling its scorer."""
    db = app_db
    db.set_setting("videos_enabled", "1")
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    query = _cloth_image(db, "query.jpg")
    query_person = _person(db, query, _kp(**STANDING))
    _store_person(query_person, upper=unit_vec(DIM, 0))
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 8.0, unit_vec(512, 0))
    frame_person = _video_person(db, video_id, 8.0)
    _store_person(frame_person, upper=unit_vec(DIM, 0),
                  scope=regions.SCOPE_VIDEO_POSE_INSTANCE)
    # A successful real indexing pass always writes colour beside either encoder;
    # frame_capable_axes uses it as the completion sentinel.
    _store_person(frame_person, upper=unit_vec(sum(regions.COLOR_BINS), 0),
                  family="color", model=regions.COLOR_MODEL,
                  scope=regions.SCOPE_VIDEO_POSE_INSTANCE)

    _finished(db)
    search.invalidate_embedding_cache()
    search.invalidate_region_cache()
    search.invalidate_video_cache()

    out = search.neighborhood(query, {"clothing": 1.0}, media="video")

    assert [(item["type"], item["video_id"], item["rep_ts"])
            for item in out["items"]] == [("video", video_id, 8.0)]
    assert out["axes"]["clothing"]["frames"] is True

# ---------- ranking ----------

def test_clothing_scores_collapse_people_to_images_with_max(app_db, monkeypatch):
    """Any one person wearing something like this makes the photo a match —
    the same rule pose similarity already uses."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    qid = _cloth_image(db, "q.jpg")
    q = _person(db, qid, _kp(**STANDING))
    _store_person(q, upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 0))

    crowd = _cloth_image(db, "crowd.jpg")
    near = _person(db, crowd, _kp(**STANDING), person_idx=0)
    far = _person(db, crowd, _kp(**STANDING), person_idx=1)
    _store_person(near, upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 0))
    _store_person(far, upper=unit_vec(DIM, 7), lower=unit_vec(DIM, 7))

    other = _cloth_image(db, "other.jpg")
    o = _person(db, other, _kp(**STANDING))
    _store_person(o, upper=unit_vec(DIM, 3), lower=unit_vec(DIM, 3))

    _finished(db)
    search.invalidate_embedding_cache()
    scores, warning, meta = _images(search.clothing_scores(qid))
    assert warning is None and meta["families"] == ["dino"]
    assert qid not in scores
    # the crowd photo scores on its *best* person, not its average
    assert scores[crowd] > scores[other]


def test_missing_lower_body_still_matches_on_the_top(app_db, monkeypatch):
    """A photo cropped at the waist has no lower vector; the parts are averaged
    over what both sides actually have rather than penalised for absence."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    qid = _cloth_image(db, "q.jpg")
    q = _person(db, qid, _kp(**STANDING))
    _store_person(q, upper=unit_vec(DIM, 0))                    # no lower

    same_top = _cloth_image(db, "same_top.jpg")
    _store_person(_person(db, same_top, _kp(**STANDING)),
                  upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 5))
    other = _cloth_image(db, "other.jpg")
    _store_person(_person(db, other, _kp(**STANDING)),
                  upper=unit_vec(DIM, 4), lower=unit_vec(DIM, 5))

    _finished(db)
    search.invalidate_embedding_cache()
    scores, warning, _ = _images(search.clothing_scores(qid))
    assert warning is None
    assert scores[same_top] > scores[other]


def test_colour_breaks_the_tie_between_two_lookalike_garments(app_db, monkeypatch):
    """DINO calls both candidates identical; the colour family is what makes
    the same-coloured one win."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    black = regions.color_histogram(PILImage.new("RGB", (64, 64), (10, 10, 10)))
    navy = regions.color_histogram(PILImage.new("RGB", (64, 64), (10, 10, 120)))

    qid = _cloth_image(db, "q.jpg")
    q = _person(db, qid, _kp(**STANDING))
    _store_person(q, upper=unit_vec(DIM, 0))
    _store_person(q, upper=black, family="color", model=regions.COLOR_MODEL)

    same_colour = _cloth_image(db, "black.jpg")
    a = _person(db, same_colour, _kp(**STANDING))
    _store_person(a, upper=unit_vec(DIM, 0))
    _store_person(a, upper=black, family="color", model=regions.COLOR_MODEL)

    other_colour = _cloth_image(db, "navy.jpg")
    b = _person(db, other_colour, _kp(**STANDING))
    _store_person(b, upper=unit_vec(DIM, 0))            # DINO: indistinguishable
    _store_person(b, upper=navy, family="color", model=regions.COLOR_MODEL)

    search.invalidate_embedding_cache()
    scores, _, meta = _images(search.clothing_scores(qid))
    assert set(meta["families"]) == {"dino", "color"}
    assert scores[same_colour] > scores[other_colour]


def test_clothing_explains_why_it_cannot_answer(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    scores, warning, _ = _images(search.clothing_scores(1))
    assert not scores and "關閉" in warning

    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    empty = _cloth_image(db, "landscape.jpg")
    scores, warning, _ = _images(search.clothing_scores(empty))
    assert not scores and "沒有偵測到人" in warning

    unindexed = _cloth_image(db, "person.jpg")
    _person(db, unindexed, _kp(**STANDING))
    search.invalidate_embedding_cache()
    scores, warning, _ = _images(search.clothing_scores(unindexed))
    assert not scores and "衣著索引" in warning


def test_similar_clothing_endpoint_shape(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    qid = _cloth_image(db, "q.jpg")
    _store_person(_person(db, qid, _kp(**STANDING)), upper=unit_vec(DIM, 0))
    match = _cloth_image(db, "match.jpg")
    _store_person(_person(db, match, _kp(**STANDING)), upper=unit_vec(DIM, 0))
    search.invalidate_embedding_cache()

    r = api_client.get(f"/api/similar/{qid}?space=clothing")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [it["id"] for it in body["items"]] == [match]
    item = body["items"][0]
    assert item["type"] == "image" and item["explain"]["space"] == "clothing"
    assert item["explain"]["families"] == ["dino"]


def test_clothing_debug_endpoint_shows_the_crop_and_where_it_came_from(
        api_client, app_db, tmp_path):
    """Without a NudeNet row every part falls back to the skeleton crop, and
    the page has to say so — that is the whole point of the `source` field."""
    path = tmp_path / "debug-person.jpg"
    PILImage.new("RGB", (400, 600), (40, 80, 160)).save(path)
    image_id = _cloth_image(app_db, str(path))
    _person(app_db, image_id, _kp(**STANDING))
    response = api_client.get(f"/api/clothing/debug/{image_id}")
    assert response.status_code == 200
    person = response.json()["people"][0]
    assert person["roi"].startswith("data:image/png;base64,")
    assert {part["part"] for part in person["parts"]} == {"upper", "lower"}
    assert all(part["source"] == "skeleton" and part["labels"] == []
               for part in person["parts"])
    assert all(part["overlay"].startswith("data:image/png;base64,")
               and part["palette"] for part in person["parts"])


def test_clothing_is_a_neighborhood_axis(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    qid = _cloth_image(db, "q.jpg")
    _store_person(_person(db, qid, _kp(**STANDING)), upper=unit_vec(DIM, 0))
    match = _cloth_image(db, "match.jpg")
    _store_person(_person(db, match, _kp(**STANDING)), upper=unit_vec(DIM, 0))
    _cloth_image(db, "stranger.jpg")
    search.invalidate_embedding_cache()

    assert "clothing" in search.NEIGHBORHOOD_AXES
    r = api_client.get(f"/api/neighborhood/{qid}?w_clothing=1")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [it["id"] for it in body["items"]] == [match]
    assert "clothing" in body["axes"]


# ---------- backfill ----------

def test_backfill_covers_every_axis(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    _cloth_image(db, "pending.jpg")

    job_id = indexer.start_regions_backfill()
    payload = json.loads(db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]["payload"])
    assert payload["axes"] == list(regions.DEFAULT_AXES)

    status = regions.status()
    # scene_sam2 is reported but is NOT in the default backfill set: it needs a
    # download of its own, so it has to be asked for by name.
    assert set(status["spaces"]) == set(regions.REQUESTABLE_AXES)
    assert regions.AXIS_SCENE_SAM2 not in payload["axes"]
    assert status["spaces"][regions.AXIS_SCENE_SAM2]["optional"] is True
    for axis in regions.REQUESTABLE_AXES:
        assert status["spaces"][axis]["pending"] == 1
        assert status["spaces"][axis]["eligible"] == 1
        assert status["spaces"][axis]["indexed"] == 0
        assert status["spaces"][axis]["vectors"] == 0


# ---------- cleanup ----------

def test_reindexing_a_changed_file_drops_its_region_vectors(app_db, monkeypatch):
    """region_embeddings.ref_id is polymorphic, so no foreign key cleans it up.
    A file edited in place would otherwise keep ranking on vectors that
    describe the old pixels — the matrices filter on images.missing, not on
    indexed_at."""
    from app import artifacts

    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    image_id = _cloth_image(db, "edited.jpg")
    instance_id = _person(db, image_id, _kp(**STANDING))
    _store_person(instance_id, upper=unit_vec(DIM, 0))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                  unit_vec(DIM, 0))
    for axis in regions.ALL_AXES:
        regions.mark_indexed(axis, [image_id])

    artifacts.invalidate_image(image_id, "new-fingerprint")

    assert db.query("SELECT COUNT(*) c FROM region_embeddings")[0]["c"] == 0
    for axis in regions.ALL_AXES:
        column = regions.AXIS_MARK_COLUMN[axis]
        assert db.query(f"SELECT {column} m FROM images WHERE id=?",
                        (image_id,))[0]["m"] is None


def test_forgetting_instances_leaves_other_images_alone(app_db):
    db = app_db
    keep = _cloth_image(db, "keep.jpg")
    drop = _cloth_image(db, "drop.jpg")
    _store_person(_person(db, keep, _kp(**STANDING)), upper=unit_vec(DIM, 0))
    _store_person(_person(db, drop, _kp(**STANDING)), upper=unit_vec(DIM, 1))

    regions.forget_instances(drop)

    rows = db.query("SELECT ref_id FROM region_embeddings WHERE scope=?",
                    (regions.SCOPE_POSE_INSTANCE,))
    assert len(rows) == 1
    assert db.query("SELECT image_id FROM pose_instances WHERE id=?",
                    (rows[0]["ref_id"],))[0]["image_id"] == keep


def test_the_instance_map_is_cached_but_not_frozen(app_db):
    """Collapsing person scores onto photos needs the whole pose_instances
    table, so it is cached — but a pose re-index reissues those ids, and
    pose.invalidate_cache() is what has to make the cached map let go."""
    db = app_db
    image_id = _cloth_image(db, "mapped.jpg")
    first = _person(db, image_id, _kp(**STANDING))
    assert search._instance_image_map() == {first: image_id}

    db.execute("DELETE FROM pose_instances WHERE id=?", (first,))
    second = _person(db, image_id, _kp(**STANDING))
    assert search._instance_image_map() == {first: image_id}      # still the old map

    pose.invalidate_cache()
    assert search._instance_image_map() == {second: image_id}


def test_the_old_full_width_fallback_vectors_are_dropped_for_rebuilding(app_db):
    """The crops the fallback used to make are already in the table, and
    `cloth_indexed_at` says those images are finished — no re-run would ever
    look at them again. Migration 15 is what unsticks them."""
    db = app_db
    jointed = _cloth_image(db, "joints.jpg")
    blind = _cloth_image(db, "no-joints.jpg")
    good = _person(db, jointed, _kp(**STANDING), bbox=(0.3, 0.0, 0.7, 1.0))
    bad = _person(db, blind, _kp(), bbox=(0.2, 0.0, 0.8, 1.0))
    for instance in (good, bad):
        _store_person(instance, upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 1))
    _finished(db)

    instances, images = regions.forget_fallback_clothing()

    assert (instances, images) == (1, 1)
    left = {r["ref_id"] for r in db.query(
        "SELECT ref_id FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_POSE_INSTANCE,))}
    assert left == {good}
    marks = {r["id"]: r["cloth_indexed_at"] for r in db.query(
        "SELECT id, cloth_indexed_at FROM images")}
    assert marks[jointed] is not None and marks[blind] is None


def test_a_half_blind_instance_only_loses_the_part_that_fell_back(app_db):
    """Hips and shoulders visible but no knees: upper came from the joints and
    is fine, lower is the one that took the box."""
    db = app_db
    image_id = _cloth_image(db, "half.jpg")
    torso_only = {k: v for k, v in STANDING.items() if not k.endswith("_KN")}
    instance = _person(db, image_id, _kp(**torso_only), bbox=(0.3, 0.0, 0.7, 1.0))
    _store_person(instance, upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 1))
    _finished(db)

    regions.forget_fallback_clothing()

    spaces = {r["space"] for r in db.query(
        "SELECT space FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_POSE_INSTANCE, instance))}
    assert spaces == {regions.cloth_space("upper", "dino")}


def test_clothing_diagnostic_rejects_changed_source_before_and_during_analysis(
        api_client, app_db, tmp_path, monkeypatch):
    path = write_image_file(tmp_path / "parser-source.png")
    image_id = add_image_row(app_db, path)
    add_pose_row(app_db, image_id)
    signature = util.file_source_signature(path)
    called = []

    def fake_parser(*args):
        called.append(True)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
        return []

    monkeypatch.setattr(regions, "clothing_debug", fake_parser)
    stale = api_client.get(f"/api/clothing/debug/{image_id}", params={"source_signature": "stale"})
    assert stale.status_code == 409
    assert not called
    changed = api_client.get(f"/api/clothing/debug/{image_id}", params={"source_signature": signature})
    assert changed.status_code == 409
    assert called == [True]
