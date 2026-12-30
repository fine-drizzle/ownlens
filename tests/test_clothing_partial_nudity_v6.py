"""Tests for the clothing axis v6 optimizations and partial-nudity + partial-dress matching.

Covers:
1. DINOv2 aspect-preserving square letterboxing (tall silhouettes & wide tops keep
   their extremities inside the 224x224 centre crop) and soft-weight patch pooling.
2. Chromaticity-weighted HSV colour histograms (near-neutral black/white garments
   no longer scatter JPEG hue noise into arbitrary hue bins).
3. SAM2 recipe v6 (`silhouette_people`): head/face removal guarded by the neck
   plane, headshot refusal (`head_only`) with stale-vector cleanup, soft
   suppression of NudeNet EXPOSED bare skin while keeping garments/accessories
   anywhere on the body, and pure-nude refusal (`garment_exposed`).
4. Video-frame box clothing reading `video_pose_instance` NudeNet rows rather
   than colliding with photo `pose_instance` IDs.
5. Search ranking: no cross-person top/bottom stitching on multi-person queries,
   coverage mismatch demotion (fixing single-part `w / w` cancellation), and
   position-invariant partial-nudity + partial-clothing co-ranking (topless +
   stockings, open shirt, cross-region partial dress, cropped frames, and honest
   all-exposed messages).
"""
import json

import numpy as np
import pytest
from PIL import Image

from app import composition, garment, models, nudenet_index, person_masks, pose, regions, sam2_seg, search, visual_model
from tests.conftest import PRIMARY_MODEL, insert_pose_instance, make_image, make_video, make_video_frame, unit_vec

VKEY = visual_model.DEFAULT_VISUAL_MODEL
THRESH = float(pose.config()["visibility_threshold"])
DIM = 64

# Real DINOv2 processor geometry (shortest_edge=256 -> center_crop=224 -> 16x16 grid).
DINO_GEOM = {
    "patch": 14, "grid": (16, 16), "do_resize": True, "shortest_edge": 256,
    "resize_hw": (None, None), "do_center_crop": True, "crop_hw": (224, 224),
    "pixel_hw": (224, 224),
}
_REAL_EMBED_MASKED = visual_model.embed_masked_images


def _kp(**overrides) -> np.ndarray:
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    for joint, (x, y) in overrides.items():
        kp[getattr(pose, joint)] = (x, y, 0.92)
    return kp


FULL_BODY = dict(
    HEAD=(0.50, 0.06), NOSE=(0.50, 0.12), L_EYE=(0.53, 0.11), R_EYE=(0.47, 0.11),
    L_EAR=(0.56, 0.12), R_EAR=(0.44, 0.12), NECK=(0.50, 0.20),
    L_SH=(0.60, 0.24), R_SH=(0.40, 0.24),
    L_EL=(0.66, 0.38), R_EL=(0.34, 0.38),
    L_WR=(0.70, 0.52), R_WR=(0.30, 0.52),
    HIP_C=(0.50, 0.52), L_HIP=(0.58, 0.52), R_HIP=(0.42, 0.52),
    L_KN=(0.57, 0.74), R_KN=(0.43, 0.74),
    L_AN=(0.56, 0.94), R_AN=(0.44, 0.94),
)


def _photo(db, path: str) -> int:
    image_id = make_image(db, path, unit_vec(512, 0))
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _person(db, image_id: int, kp: np.ndarray | None = None,
            bbox=(0.25, 0.04, 0.75, 0.98), person_idx: int = 0) -> int:
    kp_arr = _kp(**FULL_BODY) if kp is None else kp
    iid = insert_pose_instance(db, image_id, person_idx=person_idx)
    db.execute("UPDATE pose_instances SET kp2d=?, bbox=? WHERE id=?",
               (kp_arr.tobytes(), json.dumps(list(bbox)), iid))
    return iid


def _cover_8d(upper, arms, lower, legs, present=(1, 1, 1, 1)) -> np.ndarray:
    return np.array([upper, arms, lower, legs, *present], dtype=np.float32)


# ---------- 1. DINOv2 letterboxing & soft-weight pooling ----------

def test_dino_letterbox_keeps_stockings_at_bottom_of_tall_silhouette(monkeypatch):
    """Without letterboxing, a 100x300 standing silhouette resized to shortest_edge=256
    becomes 256x768 and center_crop(224) discards the bottom 272 px (all calves/stockings).
    With letterboxing, the bottom stocking region stays inside the 16x16 patch grid."""
    tokens = np.zeros((1, 16, 16, 4), dtype=np.float32)
    tokens[0, :11, :, 0] = 1.0      # upper/mid rows
    tokens[0, 11:, :, 1] = 1.0      # lower rows (calves / stockings)

    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (np.zeros((len(images), 4), np.float32), tokens, DINO_GEOM))

    # Only the bottom 20% of a 100x300 crop carries garment weight (e.g. stockings),
    # while the upper torso is bare exposed skin at CLOTH_SAM2_EXPOSED_WEIGHT (0.08).
    mask = np.full((300, 100), regions.CLOTH_SAM2_EXPOSED_WEIGHT, dtype=np.float32)
    mask[240:300, 20:80] = 1.0
    vec = _REAL_EMBED_MASKED([Image.new("RGB", (100, 300))], [mask], key=VKEY)[0]

    assert vec is not None
    # Stocking rows dominate completely; down-weighted bare torso patches (0.08 < 0.20) are dropped.
    assert float(vec[1]) > 0.95
    assert float(vec[0]) < 0.05


def test_thin_straps_survive_patch_threshold_while_exposed_skin_does_not():
    # Thin garment strap covering ~14% of a patch (> GARMENT_THIN_PATCH_FLOOR=0.10, < 0.20).
    strap = np.zeros((224, 224), dtype=np.float32)
    strap[100:114, 100:102] = 1.0   # 2/14 ≈ 0.143 of one 14x14 cell
    geom = {**DINO_GEOM, "do_resize": False, "do_center_crop": False, "shortest_edge": None}
    w_strap = visual_model._mask_patch_weights(strap, geom)
    assert float(w_strap.sum()) > 0.0

    # Pure exposed skin at 0.08 stays strictly below GARMENT_THIN_PATCH_FLOOR (0.10) -> all zero.
    bare = np.full((224, 224), regions.CLOTH_SAM2_EXPOSED_WEIGHT, dtype=np.float32)
    w_bare = visual_model._mask_patch_weights(bare, geom)
    assert float(w_bare.sum()) == 0.0


# ---------- 2. Achromatic HSV colour histogram ----------

def test_near_neutral_blacks_with_opposite_jpeg_tints_match_each_other():
    warm_black = regions.color_histogram(Image.new("RGB", (64, 64), (14, 10, 10)))
    cool_black = regions.color_histogram(Image.new("RGB", (64, 64), (10, 10, 14)))
    navy = regions.color_histogram(Image.new("RGB", (64, 64), (10, 12, 125)))

    assert float(warm_black @ cool_black) > 0.98
    assert float(cool_black @ navy) < 0.25


# ---------- 3. SAM2 recipe v6: head removal & exposed-skin suppression ----------

def test_sam2_v6_excludes_head_keeps_neck_and_downweights_exposed_chest(app_db, tmp_path):
    db = app_db
    path = tmp_path / "topless_stockings.png"
    # Red face at top, peach bare chest in middle, black stockings below.
    arr = np.zeros((600, 400, 3), dtype=np.uint8)
    arr[:120, :] = (240, 30, 30)        # head/hair color that must NOT enter palette
    arr[120:320, :] = (225, 175, 145)   # bare chest
    arr[320:, :] = (15, 15, 20)         # black stockings
    rgb = Image.fromarray(arr, "RGB")
    rgb.save(path)

    image_id = _photo(db, str(path))
    iid = _person(db, image_id)
    crop_meta = {"bbox": [0.25, 0.04, 0.75, 0.98], "crop_box": [0.0, 0.0, 1.0, 1.0], "size": [400, 600]}
    nudenet_index.store_person(
        nudenet_index.SCOPE_IMAGE, iid, image_id, None, crop_meta,
        [{"label": "FACE_FEMALE", "score": 0.92, "box": [0.38, 0.04, 0.62, 0.18]},
         {"label": "FEMALE_BREAST_EXPOSED", "score": 0.91, "box": [0.32, 0.22, 0.68, 0.50]}],
        None, nudenet_index.NudeNetSettings())

    owned = np.zeros((600, 400), dtype=bool)
    owned[30:120, 160:240] = True       # head silhouette above neck
    owned[120:580, 120:280] = True      # neck, shoulders, torso, and legs
    pm = person_masks.PersonMask(
        index=0, instance_id=iid, box_px=(100, 24, 300, 588),
        status=person_masks.STATUS_READY, mask=owned, owned=owned)
    seg = {"people": [pm], "union": owned, "union_sources": ["mask"],
           "contested": np.zeros_like(owned), "status": person_masks.STATUS_READY,
           "version": sam2_seg.MODEL_VERSION}

    inst_rows = db.query("SELECT id, bbox, kp2d FROM pose_instances WHERE id=?", (iid,))
    nn_rows = garment.rows_for(regions.SCOPE_POSE_INSTANCE, [iid])
    accepted, decisions = regions.silhouette_people(
        rgb, inst_rows, seg, threshold=THRESH, nudenet_rows=nn_rows)

    assert len(accepted) == 1
    verdict = decisions[0]["parts"][0]
    assert verdict["state"] == "ready"
    assert verdict["head_excluded_pixels"] > 0
    assert verdict["exposed_pixels"] > 0

    _iid, _part, crop, dino_mask = accepted[0]
    # Top of crop starts below the excluded face crown (y > 30), while neck (y=120) stays in.
    assert verdict["crop_px"][1] > 80 and verdict["crop_px"][1] <= 125
    # DINO mask carries soft exposed weight (0.08) on the bare chest and 1.0 on stockings.
    assert dino_mask.dtype == np.float32
    assert np.isclose(dino_mask.max(), 1.0)
    assert np.any(np.isclose(dino_mask, regions.CLOTH_SAM2_EXPOSED_WEIGHT))

    # Colour weights zero out the bare chest completely, so black stockings dominate.
    c_weights = regions.person_color_weights(accepted)[0]
    hist = regions.color_histogram(crop, c_weights)
    pure_black = regions.color_histogram(Image.new("RGB", (64, 64), (15, 15, 20)))
    assert float(hist @ pure_black) > 0.95


def test_sam2_v6_refuses_headshot_only_and_cleans_stale_v5_vector(app_db, tmp_path, monkeypatch):
    db = app_db
    path = tmp_path / "headshot.png"
    Image.new("RGB", (400, 400), (100, 120, 140)).save(path)
    image_id = _photo(db, str(path))
    # Only head keypoints visible, silhouette covers only the head.
    kp = _kp(HEAD=(0.50, 0.25), NOSE=(0.50, 0.45), L_EYE=(0.58, 0.40),
             R_EYE=(0.42, 0.40), NECK=(0.50, 0.72))
    iid = _person(db, image_id, kp=kp, bbox=(0.2, 0.1, 0.8, 0.8))

    # Seed an old v5 vector that must be removed when v6 settles as head_only.
    regions.store(regions.SCOPE_POSE_INSTANCE, iid,
                  regions.cloth_space(regions.CLOTH_PERSON_PART, "dino", regions.RECIPE_SAM2),
                  VKEY, unit_vec(DIM, 0))

    owned = np.zeros((400, 400), dtype=bool)
    owned[95:205, 150:250] = True   # strictly inside the head disc above NECK
    pm = person_masks.PersonMask(
        index=0, instance_id=iid, box_px=(80, 40, 320, 320),
        status=person_masks.STATUS_READY, mask=owned, owned=owned)
    seg = {"people": [pm], "union": owned, "union_sources": ["mask"],
           "contested": np.zeros_like(owned), "status": person_masks.STATUS_READY,
           "version": sam2_seg.MODEL_VERSION}
    monkeypatch.setattr(person_masks, "segment_people", lambda *a, **k: seg)

    counts = regions.index_clothing_sam2_batch(
        [{"id": image_id, "path": str(path)}], VKEY, PRIMARY_MODEL)

    assert counts["stored"] == 0
    assert counts["reasons"].get("head_only") == 1
    assert regions.get_vector(
        regions.SCOPE_POSE_INSTANCE, iid,
        regions.cloth_space(regions.CLOTH_PERSON_PART, "dino", regions.RECIPE_SAM2),
        VKEY) is None


# ---------- 4. Video frame clothing scope isolation ----------

def test_video_frame_box_clothing_uses_video_nudenet_scope_not_photo_scope(
        app_db, tmp_path, monkeypatch):
    """Regression: `_index_frame_clothing` used to call `_parsed_garments`
    with default `scope='pose_instance'`, so a photo person sharing the same
    integer ID could suppress a clothed video frame person's garment crops."""
    db = app_db
    photo_id = _photo(db, "photo.jpg")
    photo_person = _person(db, photo_id)

    video_id = make_video(db, str(tmp_path / "v.mp4"))
    make_video_frame(db, video_id, 1.0, unit_vec(512, 0))
    kp = _kp(**FULL_BODY)
    desc = np.zeros(pose.N_BONES * 2, dtype=np.float32)
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    frame_person = db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, bbox, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, 1.0, 0, json.dumps([0.25, 0.04, 0.75, 0.98]), kp.tobytes(),
         desc.tobytes(), desc.tobytes(), conf.tobytes(), 0.9,
         pose.ORIENTATION_UNKNOWN, 0.0, pose.FACING_UNKNOWN, 0.0))
    assert frame_person == photo_person

    # Photo person #1 is completely exposed -> no garment crops if misread!
    crop_meta = {"bbox": [0.25, 0.04, 0.75, 0.98], "crop_box": [0.0, 0.0, 1.0, 1.0], "size": [400, 600]}
    nudenet_index.store_person(
        nudenet_index.SCOPE_IMAGE, photo_person, photo_id, None, crop_meta,
        [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.95, "box": [0.35, 0.25, 0.65, 0.45]},
         {"label": "FEMALE_GENITALIA_EXPOSED", "score": 0.95, "box": [0.42, 0.52, 0.58, 0.62]}],
        None, nudenet_index.NudeNetSettings())

    monkeypatch.setattr(visual_model, "embed_masked_images",
                        lambda images, masks, key=None: [unit_vec(DIM, 0) for _ in images])
    monkeypatch.setattr(models, "embed_images",
                        lambda model, images: np.stack([unit_vec(DIM, 0) for _ in images]))

    stored = regions._index_frame_clothing(
        video_id, 1.0, Image.new("RGB", (400, 600), (40, 80, 150)),
        db.query("SELECT id, kp2d, bbox FROM video_pose_instances WHERE id=?", (frame_person,)),
        VKEY)
    assert stored == 1
    assert regions.get_vector(regions.SCOPE_VIDEO_POSE_INSTANCE, frame_person,
                              regions.cloth_space("upper", "dino"), VKEY) is not None


# ---------- 5. Search ranking: multi-person coherence & partial-nudity co-ranking ----------

def _store_cloth(iid, *, upper=None, lower=None, person=None, cover=None,
                 recipe=regions.RECIPE_BOX):
    if recipe == regions.RECIPE_SAM2 and person is not None:
        regions.store(regions.SCOPE_POSE_INSTANCE, iid,
                      regions.cloth_space(regions.CLOTH_PERSON_PART, "dino", regions.RECIPE_SAM2),
                      VKEY, person)
    for part, vec in (("upper", upper), ("lower", lower)):
        if vec is not None:
            regions.store(regions.SCOPE_POSE_INSTANCE, iid,
                          regions.cloth_space(part, "dino"), VKEY, vec)
    if cover is not None:
        regions.store(regions.SCOPE_POSE_INSTANCE, iid,
                      regions.COVER_SPACE, regions.COVER_MODEL, cover)


def _mark_ready(db):
    ids = [int(r["id"]) for r in db.query("SELECT id FROM images")]
    for axis in (regions.AXIS_CLOTHING, regions.AXIS_CLOTHING_SAM2, regions.AXIS_EXPOSURE):
        regions.mark_indexed(axis, ids)
    search.invalidate_embedding_cache()
    search.invalidate_region_cache()


def test_multi_person_query_does_not_stitch_person_a_top_with_person_b_bottom(
        app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    # Query has Person A (top 0, bottom 1) and Person B (top 2, bottom 3).
    qid = _photo(db, "query.jpg")
    qa = _person(db, qid, person_idx=0)
    qb = _person(db, qid, person_idx=1)
    _store_cloth(qa, upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 1))
    _store_cloth(qb, upper=unit_vec(DIM, 2), lower=unit_vec(DIM, 3))

    # Coherent match wears Person A's top (0) and slightly similar bottom (cos=0.6 with 1).
    coherent_id = _photo(db, "coherent.jpg")
    b_near = 0.6 * unit_vec(DIM, 1) + 0.8 * unit_vec(DIM, 10)
    _store_cloth(_person(db, coherent_id), upper=unit_vec(DIM, 0), lower=b_near)

    # Frankenstein candidate wears Person A's top (0) + Person B's bottom (3)!
    # Old per-part max() scored Frankenstein 1.0 + 1.0 = 1.0, beating coherent (0.8)!
    chimera_id = _photo(db, "chimera.jpg")
    _store_cloth(_person(db, chimera_id), upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 3))

    _mark_ready(db)
    scores, warning, _ = search.clothing_scores(qid)
    assert warning is None
    assert scores[("image", coherent_id)] > scores[("image", chimera_id)]


def test_clothed_query_demotes_single_part_bare_skeleton_candidate(app_db, monkeypatch):
    """Fixes the `w / w` cancellation bug: a bare torso (cov=0.05) with only one
    stored part must not keep its raw cosine unpenalised against a jacket (cov=0.95)."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    top_match = 0.80 * unit_vec(DIM, 0) + 0.60 * unit_vec(DIM, 1)
    bare_accidental = 0.76 * unit_vec(DIM, 0) + float(np.sqrt(1 - 0.76**2)) * unit_vec(DIM, 2)
    different_pants = 0.50 * unit_vec(DIM, 3) + float(np.sqrt(1 - 0.50**2)) * unit_vec(DIM, 4)

    qid = _photo(db, "jacket_query.jpg")
    _store_cloth(_person(db, qid), upper=unit_vec(DIM, 0), lower=unit_vec(DIM, 3),
                 cover=_cover_8d(0.95, 0.90, 0.95, 0.90))

    # Candidate A: wears a 0.80-similar jacket and 0.50-similar pants (unweighted mean 0.65).
    clothed_id = _photo(db, "clothed.jpg")
    _store_cloth(_person(db, clothed_id), upper=top_match, lower=different_pants,
                 cover=_cover_8d(0.95, 0.90, 0.95, 0.90))

    # Candidate B: bare torso (cov=0.05) with NO lower vector at all, raw upper sim 0.76 (> 0.65!).
    bare_id = _photo(db, "bare_single_part.jpg")
    _store_cloth(_person(db, bare_id), upper=bare_accidental, lower=None,
                 cover=_cover_8d(0.05, 0.05, 0.02, 0.05))

    _mark_ready(db)
    scores, _, _ = search.clothing_scores(qid)
    assert scores[("image", clothed_id)] > scores[("image", bare_id)]


def test_topless_plus_stockings_prefers_other_topless_stockings_over_sweater_or_full_nude(
        app_db, monkeypatch):
    """User scenario: bare upper body + stockings on legs. Even when three
    candidates have identical garment appearance scores, co-ranking with the 4-part
    exposure profile puts topless+stockings ahead of sweater+stockings and full nude."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)
    db.set_setting("region_recipe_clothing", "sam2")

    stocking_vec = unit_vec(DIM, 0)
    slightly_closer_sweater = stock = stocking_vec

    qid = _photo(db, "q_topless_stockings.jpg")
    _store_cloth(_person(db, qid), person=stock,
                 cover=_cover_8d(0.05, 0.05, 0.10, 0.92), recipe=regions.RECIPE_SAM2)

    match_id = _photo(db, "cand_topless_stockings.jpg")
    _store_cloth(_person(db, match_id), person=stock,
                 cover=_cover_8d(0.05, 0.08, 0.12, 0.90), recipe=regions.RECIPE_SAM2)

    sweater_id = _photo(db, "cand_sweater_stockings.jpg")
    _store_cloth(_person(db, sweater_id), person=slightly_closer_sweater,
                 cover=_cover_8d(0.95, 0.92, 0.88, 0.90), recipe=regions.RECIPE_SAM2)

    nude_id = _photo(db, "cand_full_nude.jpg")
    _store_cloth(_person(db, nude_id), person=stock,
                 cover=_cover_8d(0.04, 0.05, 0.03, 0.05), recipe=regions.RECIPE_SAM2)

    _mark_ready(db)
    scores, warning, meta = search.clothing_scores(qid)
    assert warning is None and meta["recipe"] == "sam2"
    assert scores[("image", match_id)] > scores[("image", sweater_id)]
    assert scores[("image", match_id)] > scores[("image", nude_id)]


def test_cross_region_partial_nudity_outranks_fully_buttoned_and_full_nude(
        app_db, monkeypatch):
    """General partial-nudity + partial-dress invariance: an open white shirt with
    bare chest + skirt ranks (1) open shirt + bare chest first, (2) white shirt +
    bare bottom second, ahead of (3) fully buttoned white shirt + trousers and
    (4) full nude."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)
    db.set_setting("region_recipe_clothing", "sam2")

    white_shirt = unit_vec(DIM, 0)
    qid = _photo(db, "q_open_shirt.jpg")
    _store_cloth(_person(db, qid), person=white_shirt,
                 cover=_cover_8d(0.25, 0.85, 0.85, 0.20), recipe=regions.RECIPE_SAM2)

    same_layout = _photo(db, "open_shirt_2.jpg")
    _store_cloth(_person(db, same_layout), person=white_shirt,
                 cover=_cover_8d(0.28, 0.82, 0.85, 0.20), recipe=regions.RECIPE_SAM2)

    swapped_partial = _photo(db, "shirt_bare_bottom.jpg")
    _store_cloth(_person(db, swapped_partial), person=white_shirt,
                 cover=_cover_8d(0.85, 0.82, 0.20, 0.15), recipe=regions.RECIPE_SAM2)

    fully_dressed = _photo(db, "office_shirt.jpg")
    _store_cloth(_person(db, fully_dressed), person=white_shirt,
                 cover=_cover_8d(0.96, 0.92, 0.96, 0.95), recipe=regions.RECIPE_SAM2)

    full_nude = _photo(db, "nude.jpg")
    _store_cloth(_person(db, full_nude), person=white_shirt,
                 cover=_cover_8d(0.05, 0.05, 0.05, 0.05), recipe=regions.RECIPE_SAM2)

    _mark_ready(db)
    scores, _, _ = search.clothing_scores(qid)
    assert scores[("image", same_layout)] > scores[("image", swapped_partial)]
    assert scores[("image", swapped_partial)] > scores[("image", fully_dressed)]
    assert scores[("image", swapped_partial)] > scores[("image", full_nude)]


def test_waist_down_clothed_crop_does_not_penalise_candidate_with_bare_unseen_top(
        app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    # Query shows ONLY lower body (present = (0, 0, 1, 1)), wearing jeans (0.90).
    qid = _photo(db, "jeans_crop.jpg")
    qp = _person(db, qid)
    _store_cloth(qp, lower=unit_vec(DIM, 0),
                 cover=_cover_8d(0.0, 0.0, 0.90, 0.90, present=(0, 0, 1, 1)))

    topless_jeans = _photo(db, "topless_jeans.jpg")
    tp = _person(db, topless_jeans)
    _store_cloth(tp, lower=unit_vec(DIM, 0),
                 cover=_cover_8d(0.05, 0.05, 0.90, 0.90, present=(1, 1, 1, 1)))

    dressed_jeans = _photo(db, "dressed_jeans.jpg")
    dp = _person(db, dressed_jeans)
    _store_cloth(dp, lower=unit_vec(DIM, 0),
                 cover=_cover_8d(0.95, 0.90, 0.90, 0.90, present=(1, 1, 1, 1)))

    _mark_ready(db)
    sides = search._clothing_sides(True, False, regions.RECIPE_BOX)
    qconf = search._clothing_query_coverage(
        regions.SCOPE_POSE_INSTANCE, [qp], {}, frame=False, recipe=regions.RECIPE_BOX)
    by_fam = search._clothing_family_instance_scores(
        regions.SCOPE_POSE_INSTANCE, ("image", qid), [qp], qconf, sides, regions.RECIPE_BOX)
    dino_scores = by_fam["dino"]
    assert dino_scores[(regions.SCOPE_POSE_INSTANCE, tp)][0] == pytest.approx(
        dino_scores[(regions.SCOPE_POSE_INSTANCE, dp)][0])


def test_all_exposed_person_gets_an_honest_explanation_instead_of_back_view_or_too_small(
        app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)

    nude_id = _photo(db, "nude.jpg")
    iid = _person(db, nude_id)
    other_id = _photo(db, "dressed.jpg")
    _store_cloth(_person(db, other_id), upper=unit_vec(DIM, 0))

    crop_meta = {"bbox": [0.25, 0.04, 0.75, 0.98], "crop_box": [0.0, 0.0, 1.0, 1.0], "size": [400, 600]}
    nudenet_index.store_person(
        nudenet_index.SCOPE_IMAGE, iid, nude_id, None, crop_meta,
        [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.92, "box": [0.35, 0.25, 0.65, 0.45]},
         {"label": "FEMALE_GENITALIA_EXPOSED", "score": 0.90, "box": [0.42, 0.52, 0.58, 0.62]}],
        None, nudenet_index.NudeNetSettings())
    _mark_ready(db)

    scores, warning, _ = search.clothing_scores(nude_id)
    assert scores == {}
    assert "衣著裁切" in warning and "裸露" in warning and "穿著程度" in warning

    resolved = composition.resolve({"kind": "image", "image_id": nude_id})
    assert "裸露" in resolved["axes"]["clothing"]["reason"]
