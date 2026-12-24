"""穿著程度 (exposure): how much of the body is covered
(legacy/docs/WORK-2026-09-NEIGHBORHOOD-EXPLORATION.md B, PLAN-VISUAL-NEIGHBORHOOD §6a).

The clothing axis answers "wearing something like this" with DINO and CLIP over
garment crops, and it fails hardest exactly where it matters: when someone
wears very little, those crops are mostly skin and body shape, so "same
clothes" degenerates into "same amount of bare skin". This axis measures the
smaller thing honestly and loads no model at all.

What the tests pin is the measurement's contract, not its constants: a bare
limb reads as uncovered even though the frame around it is not skin, a garment
raises only the region it covers, a region nobody can see is *absent* rather
than bare, the skin reference comes from this person's own face (a fixed skin
box would systematically misread anyone outside it), and the ranking only
compares regions both photos actually have.
"""
import numpy as np
import pytest
from PIL import Image as PILImage, ImageDraw

from app import indexer, regions, pose, search, visual_model
from tests.conftest import make_image, unit_vec
from tests.test_clothing_axis import _person, _kp

SIZE = 600
THRESH = float(pose.config()["visibility_threshold"])
VKEY = visual_model.DEFAULT_VISUAL_MODEL

SKIN = (222, 164, 132)          # Cb 102, Cr 159 — inside the generic gate
ODD_SKIN = (210, 150, 175)      # Cb 130, Cr 156 — *outside* it, still skin
GARMENT = (30, 60, 140)         # Cb 173, Cr 106
BACKGROUND = (20, 90, 40)       # Cb 114, Cr  97 — not skin either

# A standing figure. Coordinates are normalized, as kp2d stores them.
FIGURE = dict(NOSE=(0.50, 0.18), L_EYE=(0.53, 0.16), R_EYE=(0.47, 0.16),
              L_SH=(0.60, 0.30), R_SH=(0.40, 0.30),
              L_EL=(0.67, 0.43), R_EL=(0.33, 0.43),
              L_WR=(0.70, 0.57), R_WR=(0.30, 0.57),
              L_HIP=(0.58, 0.55), R_HIP=(0.42, 0.55),
              L_KN=(0.57, 0.78), R_KN=(0.43, 0.78),
              L_AN=(0.56, 0.95), R_AN=(0.44, 0.95))
# Cropped at the hips: the torso and arms are measurable, the two lower
# regions have no bone to walk. (The torso itself needs the hips as its lower
# end — with no hips at all there is no way to know where it stops.)
UPPER_BODY_ONLY = {k: v for k, v in FIGURE.items()
                   if k not in ("L_KN", "R_KN", "L_AN", "R_AN")}



def _images(out):
    """`clothing_scores` 回的是候選鍵(("image", id) / ("video", video_id, ts))。
    這個檔案問的是照片之間的名次,所以攤回 image_id 再斷言。"""
    scores, warning, meta = out
    return {c[1]: v for c, v in scores.items() if c[0] == "image"}, warning, meta

def _px(joint: str) -> tuple[float, float]:
    x, y = FIGURE[joint]
    return x * SIZE, y * SIZE


def _figure_image(torso=SKIN, arms=SKIN, thighs=SKIN, calves=SKIN,
                  skin=SKIN, face=True) -> PILImage.Image:
    """A crude painted person: limbs are thick strokes along the bones.

    The background is deliberately not skin-coloured, so any measurement that
    reads a whole-part bounding box instead of walking the bones would show up
    immediately as "fully dressed".
    """
    img = PILImage.new("RGB", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(img)
    if face:
        cx, cy = _px("NOSE")[0], _px("L_EYE")[1] + 6
        draw.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], fill=skin)
    draw.rectangle([0.36 * SIZE, 0.28 * SIZE, 0.64 * SIZE, 0.58 * SIZE], fill=torso)
    for chain, colour, width in (
            (("L_SH", "L_EL", "L_WR"), arms, 46), (("R_SH", "R_EL", "R_WR"), arms, 46),
            (("L_HIP", "L_KN"), thighs, 60), (("R_HIP", "R_KN"), thighs, 60),
            (("L_KN", "L_AN"), calves, 50), (("R_KN", "R_AN"), calves, 50)):
        points = [_px(j) for j in chain]
        for a, b in zip(points, points[1:]):
            draw.line([a, b], fill=colour, width=width)
    return img


def _ycc(img: PILImage.Image) -> np.ndarray:
    return np.asarray(img.convert("YCbCr"), dtype=np.uint8)


def _measure(image: PILImage.Image, **joints) -> np.ndarray | None:
    return regions.coverage_vector(_ycc(image), _kp(**(joints or FIGURE)), THRESH)


def _parts(vector: np.ndarray) -> dict[str, float]:
    return {part: float(vector[i]) for i, part in enumerate(regions.COVER_PARTS)}


def _present(vector: np.ndarray) -> dict[str, float]:
    n = len(regions.COVER_PARTS)
    return {part: float(vector[n + i]) for i, part in enumerate(regions.COVER_PARTS)}


# ---------- the measurement ----------

def test_a_bare_body_reads_as_uncovered_despite_the_background(app_db):
    """Every sampled patch sits on a limb, so the non-skin frame around this
    thin figure never reaches the ratio."""
    vector = _measure(_figure_image())
    assert vector is not None and vector.shape == (regions.COVER_DIM,)
    assert all(v == 1.0 for v in _present(vector).values())
    assert all(ratio < 0.15 for ratio in _parts(vector).values()), _parts(vector)


def test_a_garment_raises_only_the_region_it_covers(app_db):
    vector = _measure(_figure_image(torso=GARMENT, thighs=GARMENT))
    ratios = _parts(vector)
    assert ratios["upper"] > 0.85 and ratios["lower"] > 0.85
    assert ratios["arms"] < 0.15 and ratios["legs"] < 0.15


def test_an_unseen_region_is_absent_not_bare(app_db):
    """"No legs in this photo" and "bare legs" must never be the same number.
    A ratio alone cannot say which, so the flags carry it."""
    vector = _measure(_figure_image(), **UPPER_BODY_ONLY)
    present = _present(vector)
    assert present["upper"] == 1.0 and present["arms"] == 1.0
    assert present["lower"] == 0.0 and present["legs"] == 0.0


def test_nothing_measurable_produces_no_vector(app_db):
    assert _measure(_figure_image(), NOSE=(0.5, 0.5)) is None


def test_a_person_too_small_to_measure_is_skipped(app_db):
    tiny = {joint: (0.5 + (x - 0.5) * 0.02, 0.5 + (y - 0.5) * 0.02)
            for joint, (x, y) in FIGURE.items()}
    assert _measure(_figure_image(), **tiny) is None


def test_the_skin_reference_comes_from_this_persons_own_face(app_db):
    """The whole reason the face is sampled at all.

    This figure's skin sits outside the textbook YCbCr box. Measured against
    their own face it is bare; measured against the fixed gate — which is what
    happens when no face is visible — the same body reads as fully dressed.
    That difference is the bias this axis would otherwise have, so it is worth
    a test that fails loudly if the personal reference ever stops being used.
    """
    image = _figure_image(torso=ODD_SKIN, arms=ODD_SKIN, thighs=ODD_SKIN,
                          calves=ODD_SKIN, skin=ODD_SKIN)
    with_face = _parts(_measure(image))
    assert all(ratio < 0.15 for ratio in with_face.values()), with_face

    faceless = {k: v for k, v in FIGURE.items()
                if k not in ("NOSE", "L_EYE", "R_EYE")}
    without_face = _parts(_measure(_figure_image(
        torso=ODD_SKIN, arms=ODD_SKIN, thighs=ODD_SKIN, calves=ODD_SKIN,
        skin=ODD_SKIN, face=False), **faceless))
    assert all(ratio > 0.85 for ratio in without_face.values()), without_face


def test_a_face_that_is_not_skin_falls_back_to_the_generic_gate(app_db):
    """A sampled patch that cannot plausibly be skin (a mask, a fringe, deep
    shade) is refused rather than trusted: a bad reference would mislabel the
    whole body, and the generic gate at least fails in a known direction."""
    ycc = _ycc(_figure_image(skin=GARMENT))
    assert regions.skin_reference(ycc, _kp(**FIGURE), THRESH) is None
    reference = regions.skin_reference(_ycc(_figure_image()), _kp(**FIGURE), THRESH)
    assert reference is not None
    assert regions.GENERIC_SKIN_CB[0] <= reference[0] <= regions.GENERIC_SKIN_CB[1]


# ---------- the indexing pass ----------

def _image(db, path, pose_indexed=True) -> int:
    image_id = make_image(db, path, unit_vec(512, 0))
    if pose_indexed:
        db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   (db.now(), image_id))
    return image_id


def test_index_exposure_batch_needs_no_model(app_db, monkeypatch, tmp_path):
    db = app_db
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda *a, **k: pytest.fail("the exposure axis loads no model"))
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    path = tmp_path / "person.png"
    _figure_image(torso=GARMENT).save(path)
    image_id = _image(db, str(path))
    instance_id = _person(db, image_id, _kp(**FIGURE))

    stored, missing, errors = regions.index_exposure_batch(
        [{"id": image_id, "path": str(path)}])
    assert (stored, missing, errors) == (1, 0, [])
    vector = regions.get_vector(regions.SCOPE_POSE_INSTANCE, instance_id,
                                regions.COVER_SPACE, regions.COVER_MODEL)
    assert vector is not None and _parts(vector)["upper"] > 0.85
    assert regions.pending_image_rows(regions.AXIS_EXPOSURE) == []
    assert regions.cover_image_reach() == 1


def test_an_image_with_no_people_is_marked_done(app_db):
    db = app_db
    image_id = _image(db, "landscape.jpg")
    stored, missing, errors = regions.index_exposure_batch(
        [{"id": image_id, "path": "landscape.jpg"}])
    assert (stored, missing, errors) == (0, 1, [])
    assert regions.axis_done_count(regions.AXIS_EXPOSURE) == 1


def test_a_re_pose_reopens_the_axis(app_db, tmp_path):
    """The mark is compared against pose_indexed_at, so re-detecting poses
    invalidates a measurement taken from the old skeletons."""
    db = app_db
    path = tmp_path / "person.png"
    _figure_image().save(path)
    image_id = _image(db, str(path))
    _person(db, image_id, _kp(**FIGURE))
    regions.index_exposure_batch([{"id": image_id, "path": str(path)}])
    assert regions.pending_image_rows(regions.AXIS_EXPOSURE) == []

    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", ("2099-01-01", image_id))
    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_EXPOSURE)] == [image_id]


# ---------- ranking ----------

def _cover(ratios, present=(1.0, 1.0, 1.0, 1.0)) -> np.ndarray:
    return np.asarray(list(ratios) + list(present), dtype=np.float32)


def _stored_person(db, path, ratios, present=(1.0, 1.0, 1.0, 1.0)) -> int:
    image_id = _image(db, path)
    instance_id = _person(db, image_id, _kp(**FIGURE))
    regions.store(regions.SCOPE_POSE_INSTANCE, instance_id, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover(ratios, present))
    return image_id


def _finished(db):
    ids = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE pose_indexed_at IS NOT NULL")]
    regions.mark_indexed(regions.AXIS_EXPOSURE, ids)
    search.invalidate_region_cache()


def test_ranking_prefers_a_similar_amount_of_covering(app_db):
    db = app_db
    query = _stored_person(db, "q.png", (0.9, 0.9, 0.9, 0.9))
    close = _stored_person(db, "close.png", (0.85, 0.9, 0.95, 0.9))
    far = _stored_person(db, "far.png", (0.1, 0.0, 0.1, 0.0))
    _finished(db)

    scores, warning, meta = search.exposure_scores(query)
    assert warning is None
    assert scores[("image", close)] > scores[("image", far)]
    assert meta["space"] == regions.COVER_SPACE and meta["reach"] != "unbuilt"
    assert ("image", query) not in scores


def test_only_the_regions_both_photos_have_are_compared(app_db):
    """A photo cropped at the waist still matches on its torso, and is not
    punished for legs nobody can see."""
    db = app_db
    query = _stored_person(db, "q.png", (0.9, 0.9, 0.0, 0.0), (1, 1, 1, 1))
    waist_up = _stored_person(db, "waist.png", (0.9, 0.9, 0.0, 0.0), (1, 1, 0, 0))
    _finished(db)

    scores, _, _ = search.exposure_scores(query)
    assert scores[("image", waist_up)] == pytest.approx(1.0, abs=1e-6)


def test_no_shared_region_means_absent_not_zero(app_db):
    """"We cannot compare these" is not "these are completely different", and
    only one of the two belongs in a ranking."""
    db = app_db
    query = _stored_person(db, "q.png", (0.9, 0.9, 0.0, 0.0), (1, 1, 0, 0))
    legs_only = _stored_person(db, "legs.png", (0.0, 0.0, 0.2, 0.2), (0, 0, 1, 1))
    _finished(db)

    scores, _, _ = search.exposure_scores(query)
    assert ("image", legs_only) not in scores


def test_a_photo_with_no_people_says_so(app_db):
    db = app_db
    empty = _image(db, "landscape.png")
    _stored_person(db, "person.png", (0.5, 0.5, 0.5, 0.5))
    _finished(db)

    scores, warning, _ = search.exposure_scores(empty)
    assert scores == {} and "沒有偵測到人" in warning


def test_the_single_axis_entry_ranks_and_carries_its_reach(api_client, app_db,
                                                           monkeypatch):
    """GET /api/similar?space=exposure — the direct "dressed about like this"
    entry, with the same reach/note contract as the other axes."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    query = _stored_person(db, "q.png", (0.9, 0.9, 0.9, 0.9))
    close = _stored_person(db, "close.png", (0.88, 0.9, 0.92, 0.9))
    far = _stored_person(db, "far.png", (0.0, 0.0, 0.0, 0.0))
    _finished(db)

    body = api_client.get(f"/api/similar/{query}?space=exposure").json()
    assert [it["id"] for it in body["items"]] == [close, far]
    assert body["reach"] in ("ready", "narrow", "empty")
    assert body["items"][0]["explain"]["space"] == "exposure"
    assert body["items"][0]["explain"]["parts"] == list(regions.COVER_PARTS)


def test_the_axis_is_reachable_from_the_neighborhood(app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    query = _stored_person(db, "q.png", (0.9, 0.9, 0.9, 0.9))
    close = _stored_person(db, "close.png", (0.88, 0.9, 0.92, 0.9))
    far = _stored_person(db, "far.png", (0.0, 0.0, 0.0, 0.0))
    _finished(db)

    out = search.neighborhood(query, {"exposure": 1.0})
    assert [it["id"] for it in out["items"]] == [close, far]
    assert out["axes"]["exposure"]["available"] is True
    assert out["items"][0]["explain"]["exposure_rank"] == 1


def test_api_exposes_the_weight_and_the_mode(api_client, app_db, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    query = _stored_person(db, "q.png", (0.9, 0.9, 0.9, 0.9))
    dressed = _stored_person(db, "dressed.png", (0.88, 0.9, 0.92, 0.9))
    bare = _stored_person(db, "bare.png", (0.0, 0.0, 0.0, 0.0))
    _finished(db)

    r = api_client.get(f"/api/neighborhood/{query}?w_exposure=1")
    assert r.status_code == 200, r.text
    assert [it["id"] for it in r.json()["items"]] == [dressed, bare]

    # …and as a constraint: "keep roughly this much covered".
    r = api_client.get(f"/api/neighborhood/{query}"
                       "?w_overall=1&w_exposure=1&mode_exposure=lock")
    assert r.status_code == 200, r.text
    assert [it["id"] for it in r.json()["items"]] == [dressed]


# ---------- it works with the visual model off ----------

def test_backfill_runs_the_model_free_axis_without_dinov2(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    _image(app_db, "person.png")
    job_id = indexer.start_regions_backfill()
    assert job_id is not None
    payload = app_db.query("SELECT payload FROM jobs WHERE id=?", (job_id,))[0]["payload"]
    assert regions.AXIS_EXPOSURE in payload
    assert regions.AXIS_SCENE not in payload


def test_backfill_still_refuses_the_axes_that_need_the_model(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    assert indexer.start_regions_backfill([regions.AXIS_SCENE]) is None


def test_status_reports_the_axis_when_dinov2_is_off(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    state = regions.status()
    # Both exposure versions: the SAM2 one needs SAM2, not DINOv2.
    assert list(state["spaces"]) == [regions.AXIS_EXPOSURE, regions.AXIS_EXPOSURE_SAM2]
    assert "穿著程度軸不需要" in state["message"]


# ---------- what the measurement is for: weighting the clothing axis ----------

CLOTH_DIM = 384


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def _vec(*axes: int) -> np.ndarray:
    """A unit garment vector; two axes give a partial match (cos ≈ 0.71)."""
    v = np.zeros(CLOTH_DIM, dtype=np.float32)
    for axis in axes:
        v[axis] = 1.0
    return (v / np.linalg.norm(v)).astype(np.float32)


def _dressed_person(db, path, *, upper, lower, cover=None) -> int:
    """One photo, one person, with a garment vector per part and (optionally)
    a coverage measurement."""
    image_id = _image(db, path)
    instance_id = _person(db, image_id, _kp(**FIGURE))
    for part, vector in (("upper", upper), ("lower", lower)):
        regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                      regions.cloth_space(part, "dino"), VKEY, vector)
    if cover is not None:
        regions.store(regions.SCOPE_POSE_INSTANCE, instance_id,
                      regions.COVER_SPACE, regions.COVER_MODEL,
                      _cover((cover[0], 0.0, cover[1], 0.0), (1, 0, 1, 0)))
    return image_id


def _finished_both(db):
    ids = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE pose_indexed_at IS NOT NULL")]
    regions.mark_indexed(regions.AXIS_CLOTHING, ids)
    regions.mark_indexed(regions.AXIS_EXPOSURE, ids)
    search.invalidate_region_cache()


def _split_library(db, cover=None):
    """A query wearing something on top and nothing below, against two
    candidates: one matching only the top, one matching the bottom exactly and
    the top partially.

    Unweighted, the second wins on the average (1.0 + 0.71 beats 1.0 + 0.0).
    Weighted by garment coverage, the bare bottom halves stop voting and the
    top — the only real garment in the frame — decides.
    """
    covers = cover or (None, None, None)
    query = _dressed_person(db, "q.png", upper=_vec(0), lower=_vec(1),
                            cover=covers[0])
    same_top = _dressed_person(db, "top.png", upper=_vec(0), lower=_vec(5),
                               cover=covers[1])
    same_bottom = _dressed_person(db, "bottom.png", upper=_vec(0, 7),
                                  lower=_vec(1), cover=covers[2])
    _finished_both(db)
    return query, same_top, same_bottom


def test_the_covered_part_outvotes_the_bare_one(app_db, dino_on):
    """The point of the whole exposure axis, in one comparison: matching the
    jacket is worth more than matching two bare legs."""
    db = app_db
    dressed = (0.9, 0.0)
    query, same_top, same_bottom = _split_library(db, (dressed, dressed, dressed))

    scores, warning, meta = _images(search.clothing_scores(query))
    assert warning is None
    assert scores[same_top] > scores[same_bottom]
    assert meta["query_coverage"] == {"upper": 0.9, "lower": 0.0}
    assert meta["low_confidence"] is False


def test_without_the_exposure_axis_the_two_parts_weigh_the_same(app_db, dino_on):
    """The compatibility half: the identical library with no coverage measured
    ranks the other way round — the old unweighted average — and `meta` makes
    no claim that anything was weighted."""
    db = app_db
    query, same_top, same_bottom = _split_library(db)

    scores, _, meta = _images(search.clothing_scores(query))
    assert scores[same_bottom] > scores[same_top]
    assert "query_coverage" not in meta and "low_confidence" not in meta


def test_a_query_wearing_almost_nothing_says_the_comparison_is_thin(app_db, dino_on):
    """The user's own observation: with this little cloth in the crop, the
    encoders are describing skin and body shape. The axis still answers — it
    just stops pretending the answer is about clothes."""
    db = app_db
    bare = (0.05, 0.02)
    query = _dressed_person(db, "q.png", upper=_vec(0), lower=_vec(1), cover=bare)
    other = _dressed_person(db, "other.png", upper=_vec(0), lower=_vec(5), cover=bare)
    _finished_both(db)

    scores, warning, meta = _images(search.clothing_scores(query))
    assert warning is None and other in scores        # still ranks
    assert meta["low_confidence"] is True
    assert any("布料很少" in note for note in meta["notes"])

    out = search.neighborhood(query, {"clothing": 1.0})
    assert any("布料很少" in note for note in out["notes"])
    assert not out["warnings"]                        # a fact, not a problem to fix
