"""Composition search (app/composition.py): multiple references, weakest-link
first, with weaker matches ranked lower.

No encoders are loaded: per-axis similarity is driven by synthetic vectors
(`graded`: cosine to the reference falls monotonically with t). These tests pin
the ranking contract: well-rounded C outranks one-sided D while D remains;
weakest-link ties break on primary RRF; unknown is separated from low score;
same-person vs any-person binding; conservative face-to-body linking; video
frames are never stitched across timestamps; references are excluded.
"""
import json

import numpy as np
import pytest

from app import composition, face, pose, regions, search, visual_model
from app.composition import CompositionError
from tests.conftest import (
    add_face_row, bone_directions, make_image, make_video, make_video_frame,
    seed_composition_person, unit_vec,
)

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL
CLOTH = regions.cloth_space("upper", "dino")
CLOTH_COLOR = regions.cloth_space("upper", "color")


def graded(dim: int, near: int, far: int, t: float) -> np.ndarray:
    """Cosine to basis `near` decreases strictly as t grows, giving each axis a strict ranking."""
    v = np.zeros(dim, dtype=np.float32)
    v[near] = 1.0 - t
    v[far] = t
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


@pytest.fixture
def faces_on(monkeypatch):
    monkeypatch.setattr(face, "is_enabled", lambda: True)


@pytest.fixture
def videos_on(app_db):
    app_db.set_setting("videos_enabled", "1")


NO_POSE = np.zeros(pose.N_BONES, dtype=np.float32)   # no comparable bones -> incomparable


def _img(db, path) -> int:
    image_id = make_image(db, path, unit_vec(DIM, 0))
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return image_id


def _scene(image_id, t):
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                  graded(VDIM, 0, 1, t))


def _person(db, image_id, *, cloth=None, pose_dir=None, bbox=None, person_idx=0,
            quality=0.8) -> int:
    desc = bone_directions(pose_dir) if pose_dir is not None else None
    conf = NO_POSE if pose_dir is None else None
    instance_id = seed_composition_person(
        db, image_id, desc=desc, conf=conf, bbox=bbox, person_idx=person_idx,
        quality=quality)
    if cloth is not None:
        _dress(regions.SCOPE_POSE_INSTANCE, instance_id, cloth)
    return instance_id


def _dress(scope, instance_id, t):
    """Give DINO and color the same t so rankings agree and fusion preserves t order.
    Color must be stored because `frame_capable_axes()` checks the color family
    to determine whether clothing can see video frames."""
    regions.store(scope, instance_id, CLOTH, VKEY, graded(VDIM, 2, 3, t))
    regions.store(scope, instance_id, CLOTH_COLOR, regions.COLOR_MODEL, graded(16, 2, 3, t))


def _frame_person(db, video_id, ts, *, cloth=None, pose_dir=None, person_idx=0) -> int:
    desc = (bone_directions(pose_dir) if pose_dir is not None
            else np.zeros((pose.N_BONES, 2), dtype=np.float32))
    conf = np.ones(pose.N_BONES, dtype=np.float32) if pose_dir is not None else NO_POSE
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    instance_id = db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), 0.8, pose.ORIENTATION_UNKNOWN, 0.0, pose.FACING_UNKNOWN, 0.0))
    if cloth is not None:
        _dress(regions.SCOPE_VIDEO_POSE_INSTANCE, instance_id, cloth)
    return instance_id


def _frame(db, video_id, ts, *, scene=None):
    make_video_frame(db, video_id, ts, unit_vec(DIM, 1))
    if scene is not None:
        regions.store_frame(video_id, ts, regions.SCENE_SPACE, VKEY, graded(VDIM, 0, 1, scene))


def _face(db, image_id, t, idx=0, bbox=(0.1, 0.1, 0.3, 0.3)) -> int:
    return add_face_row(db, image_id, graded(8, 0, 1, t), idx=idx, bbox=bbox)


def _finished(db):
    ids = [r["id"] for r in db.query("SELECT id FROM images")]
    regions.mark_indexed(regions.AXIS_SCENE, ids)
    regions.mark_indexed(regions.AXIS_CLOTHING, ids)
    search.invalidate_region_cache()
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    pose.invalidate_cache()
    face.invalidate_similarity_cache()


def _cond(axis, ref, priority="primary", **extra):
    return {"axis": axis, "reference": {**ref, **extra}, "priority": priority}


def _ids(result):
    return [it["id"] if it["type"] == "image" else ("video", it["video_id"])
            for it in result["items"]]


def _two_axis_library(db):
    """Scene ref A, clothing ref B, four candidates:
      scene rank     D(1) C(2) E(3) F(4)
      clothing rank  C(1) E(2) F(3) D(4)
    Weakest link: C .75, E .5, F .25, D .25; D vs F tie breaks on primary RRF (D wins)."""
    a, b = _img(db, "A.jpg"), _img(db, "B.jpg")
    _scene(a, 0.0)
    _person(db, b, cloth=0.0)
    cands = {}
    for name, scene_t, cloth_t in (("C", 0.2, 0.1), ("D", 0.05, 0.9),
                                   ("E", 0.4, 0.3), ("F", 0.6, 0.5)):
        image_id = _img(db, f"{name}.jpg")
        _scene(image_id, scene_t)
        _person(db, image_id, cloth=cloth_t)
        cands[name] = image_id
    _finished(db)
    return a, b, cands


# ---------- ranking ----------

def test_all_round_c_beats_one_sided_d_and_d_is_still_there(app_db, dino_on):
    db = app_db
    a, b, c = _two_axis_library(db)
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b}),
    ])
    assert result["status"] == "ok"
    assert _ids(result) == [c["C"], c["E"], c["D"], c["F"]]
    top = result["items"][0]
    assert top["weakest"]["axis"] == "scene" and top["weakest"]["percentile"] == 0.75
    assert top["axes"]["clothing"]["percentile"] == 1.0
    assert top["axes"]["clothing"]["subject_id"] is not None
    # References are excluded; evaluated/unevaluated counts match (6 images: 2 refs, 4 candidates).
    assert a not in _ids(result) and b not in _ids(result)
    assert result["evaluated"] == {"images": 4, "frames": 0, "videos": 0}
    assert result["unevaluated"] == {"images": 0, "frames": 0}
    assert [c_["axis"] for c_ in result["conditions"]] == ["scene", "clothing"]
    assert result["conditions"][1]["subject_id"] is not None


def test_weakest_tie_is_broken_by_primary_rrf_and_secondary_never_crosses_it(app_db, dino_on):
    db = app_db
    a, b, c = _two_axis_library(db)
    # D (scene 1, clothing 4) and F (scene 4, clothing 3) tie on weakest=0.25; D has higher RRF.
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b}),
    ])
    d, f = [it for it in result["items"] if it["id"] in (c["D"], c["F"])]
    assert d["sort"]["min_primary"] == f["sort"]["min_primary"] == 0.25
    assert d["sort"]["rrf_primary"] > f["sort"]["rrf_primary"]

    # Demoting clothing to secondary leaves only scene as primary (order D, C, E, F);
    # clothing only breaks primary ties, and there are none here.
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b}, priority="secondary"),
    ])
    assert _ids(result) == [c["D"], c["C"], c["E"], c["F"]]
    assert result["items"][0]["sort"]["rrf_secondary"] < result["items"][1]["sort"]["rrf_secondary"]


def test_all_secondary_ranks_by_equal_weight_rrf(app_db, dino_on):
    db = app_db
    a, b, c = _two_axis_library(db)
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}, priority="secondary"),
        _cond("clothing", {"kind": "image", "image_id": b}, priority="secondary"),
    ])
    # Equal-weight RRF: C(2,1) > D(1,4): 1/62+1/61 = .03252 vs 1/61+1/64 = .03202 -> C, D, E, F
    assert _ids(result) == [c["C"], c["D"], c["E"], c["F"]]
    assert result["items"][0]["weakest"] is None
    assert result["items"][0]["sort"]["min_primary"] is None


def test_single_condition_is_plain_ranking_without_truncation(app_db, dino_on):
    db = app_db
    a, b, c = _two_axis_library(db)
    result = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})])
    assert _ids(result) == [c["D"], c["C"], c["E"], c["F"]]
    assert [it["axes"]["scene"]["percentile"] for it in result["items"]] == [1.0, 0.75, 0.5, 0.25]
    assert b in _ids(result) or result["items"][-1]["axes"]["scene"]["percentile"] > 0
    # Limit only trims the tail without altering the head order.
    short = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})],
                                           limit=2)
    assert _ids(short) == _ids(result)[:2] and short["total"] == result["total"]


def test_unknown_is_not_a_low_score(app_db, dino_on):
    """Candidates with clothing evidence (even poor matches) outrank those without,
    and the two states remain distinct on the card."""
    db = app_db
    a, b = _img(db, "A.jpg"), _img(db, "B.jpg")
    _scene(a, 0.0)
    _person(db, b, cloth=0.0)
    both = _img(db, "both.jpg");  _scene(both, 0.1); _person(db, both, cloth=0.2)
    far = _img(db, "far.jpg");    _scene(far, 0.2);  _person(db, far, cloth=0.95)
    no_cloth = _img(db, "none.jpg"); _scene(no_cloth, 0.05); _person(db, no_cloth)
    _finished(db)
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b}),
    ])
    assert _ids(result) == [both, far, no_cloth]
    far_card, none_card = result["items"][1], result["items"][2]
    assert far_card["axes"]["clothing"]["state"] == "ok"
    assert 0.0 < far_card["axes"]["clothing"]["percentile"] < 1.0
    assert none_card["axes"]["clothing"] == {
        "state": "unknown", "reason": composition.UNKNOWN_NO_EVIDENCE,
        "percentile": 0.0, "score": None, "rank": None, "subject_id": None}
    assert none_card["weakest"] == {"axis": "clothing", "percentile": 0.0, "state": "unknown"}
    # no_cloth ranks 1st on scene yet stays in the results at the end: unknown demotes, never drops.
    assert none_card["axes"]["scene"]["percentile"] == 1.0


def test_tied_scores_share_a_mid_rank_percentile(app_db, dino_on):
    db = app_db
    a = _img(db, "A.jpg"); _scene(a, 0.0)
    twins = [_img(db, f"t{i}.jpg") for i in range(2)]
    for image_id in twins:
        _scene(image_id, 0.3)
    last = _img(db, "last.jpg"); _scene(last, 0.6)
    _finished(db)
    result = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})])
    pcts = {it["id"]: it["axes"]["scene"] for it in result["items"]}
    # N=3, two tied at ranks 1,2 -> mid-rank 1.5 -> (3 - 1.5 + 1)/3 = 0.8333
    assert pcts[twins[0]]["percentile"] == pcts[twins[1]]["percentile"] == pytest.approx(2.5 / 3)
    assert pcts[twins[0]]["rank"] == 1.5
    assert pcts[last]["percentile"] == pytest.approx(1 / 3)
    assert _ids(result) == [*sorted(twins), last]               # ties break by stable ID


def test_far_pose_is_kept_and_the_old_pose_search_is_untouched(app_db):
    db = app_db
    ref = _img(db, "ref.jpg")
    ref_inst = _person(db, ref, pose_dir=[1, 0])
    near = _img(db, "near.jpg"); _person(db, near, pose_dir=[1, 0.05])
    far = _img(db, "far.jpg");   _person(db, far, pose_dir=[0, 1])
    _finished(db)
    result = composition.search_composition([
        _cond("pose", {"kind": "image", "image_id": ref, "subject_id": ref_inst})])
    assert _ids(result) == [near, far]
    assert result["items"][1]["axes"]["pose"]["state"] == "ok"
    assert far not in pose.similarity_scores(ref, strictness="寬")


# ---------- people & media ----------

def test_same_person_binding_refuses_to_stitch_two_people(app_db, dino_on):
    """Group photo: person A matches clothing, person B matches pose; solo photo C is middling on both.
    Same-person binding: nobody in the group photo has both -> weakest 0, loses to C.
    Any-person binding: each axis picks its best person -> both rank 1st, wins over C."""
    db = app_db
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0)
    d = _img(db, "D.jpg"); d_inst = _person(db, d, pose_dir=[1, 0])
    group = _img(db, "group.jpg")
    _person(db, group, cloth=0.1, person_idx=0)                 # A: matches clothing, no pose
    _person(db, group, pose_dir=[1, 0.05], person_idx=1)        # B: matches pose, no clothing
    solo = _img(db, "solo.jpg")
    solo_inst = _person(db, solo, cloth=0.4, pose_dir=[1, 0.3])
    _finished(db)
    conds = [_cond("clothing", {"kind": "image", "image_id": b, "subject_id": b_inst}),
             _cond("pose", {"kind": "image", "image_id": d, "subject_id": d_inst})]

    same = composition.search_composition(conds, person_binding="same")
    assert _ids(same) == [solo, group]
    assert same["items"][0]["matched"]["subject_id"] == solo_inst
    assert same["items"][1]["sort"]["min_primary"] == 0.0
    assert same["items"][1]["weakest"]["state"] == "unknown"

    any_ = composition.search_composition(conds, person_binding="any")
    assert _ids(any_) == [group, solo]
    top = any_["items"][0]
    assert top["axes"]["clothing"]["subject_id"] != top["axes"]["pose"]["subject_id"]
    assert top["sort"]["min_primary"] == 1.0


def test_face_links_to_the_body_only_when_the_match_is_unambiguous(app_db, dino_on, faces_on):
    """Under same-person binding, face preference links to a person only when its
    center falls inside a unique person box. If two boxes contain the face, do not
    guess: keep the face evidence, leave the other condition unknown, and rank lower."""
    db = app_db
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0, bbox=(0, 0, 1, 1))
    p = _img(db, "P.jpg"); p_face = _face(db, p, 0.0, bbox=(0.1, 0.1, 0.3, 0.3))
    clean = _img(db, "clean.jpg")
    clean_inst = _person(db, clean, cloth=0.2, bbox=(0.0, 0.0, 0.5, 1.0))
    clean_face = _face(db, clean, 0.2, bbox=(0.1, 0.1, 0.3, 0.3))
    messy = _img(db, "messy.jpg")
    _person(db, messy, cloth=0.1, bbox=(0.0, 0.0, 0.6, 1.0), person_idx=0)
    _person(db, messy, cloth=0.9, bbox=(0.1, 0.0, 1.0, 1.0), person_idx=1)
    messy_face = _face(db, messy, 0.1, bbox=(0.15, 0.1, 0.35, 0.3))   # center (0.25, 0.2) is inside both boxes
    _finished(db)
    conds = [_cond("clothing", {"kind": "image", "image_id": b, "subject_id": b_inst}),
             _cond("person", {"kind": "image", "image_id": p, "face_id": p_face})]

    result = composition.search_composition(conds, person_binding="same")
    assert _ids(result) == [clean, messy]
    first, second = result["items"]
    assert first["matched"] == {"subject_id": clean_inst, "face_id": clean_face}
    assert first["axes"]["person"]["state"] == first["axes"]["clothing"]["state"] == "ok"
    # messy: face cannot link to a body -> best person has only one axis; face evidence is preserved.
    assert second["sort"]["min_primary"] == 0.0
    assert second["matched"]["face_id"] in (messy_face, None)
    states = {second["axes"]["clothing"]["state"], second["axes"]["person"]["state"]}
    assert states == {"ok", "unknown"}

    # Any-person binding: messy beats clean on both clothing (0.1 vs 0.2) and face.
    loose = composition.search_composition(conds, person_binding="any")
    assert _ids(loose) == [messy, clean]
    assert loose["items"][0]["axes"]["person"]["face_id"] == messy_face


def test_frames_of_one_video_are_scored_separately_and_never_stitched(app_db, dino_on, videos_on):
    """Video V matches scene at 1s and clothing at 2s; photo P is middling on both.
    V must not stitch 1s scene with 2s clothing -> best frame still has one unknown -> loses to P."""
    db = app_db
    a = _img(db, "A.jpg"); _scene(a, 0.0)
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0)
    p = _img(db, "P.jpg"); _scene(p, 0.3); _person(db, p, cloth=0.3)
    v = make_video(db, "v.mp4")
    _frame(db, v, 1.0, scene=0.05); _frame_person(db, v, 1.0)              # scene match, no clothing
    _frame(db, v, 2.0);             _frame_person(db, v, 2.0, cloth=0.05)   # clothing match, no scene
    _finished(db)
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b, "subject_id": b_inst}),
    ], media="all")
    assert _ids(result) == [p, ("video", v)]
    card = result["items"][1]
    assert card["type"] == "video" and card["frames"] == 2 and card["segments"]
    assert card["rep_ts"] in (1.0, 2.0)
    assert card["sort"]["min_primary"] == 0.0
    assert {card["axes"]["scene"]["state"], card["axes"]["clothing"]["state"]} == {"ok", "unknown"}
    assert result["evaluated"] == {"images": 1, "frames": 2, "videos": 1}
    assert all(c["frames"] for c in result["conditions"])

    photos_only = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a})], media="photo")
    assert _ids(photos_only) == [p]
    assert photos_only["unevaluated"] == {"images": 1, "frames": 0}   # B has no scene vector


def test_a_frame_can_be_the_reference_and_its_other_frames_still_compete(app_db, dino_on, videos_on):
    db = app_db
    v = make_video(db, "v.mp4")
    _frame(db, v, 1.0, scene=0.0)                # reference frame
    _frame(db, v, 5.0, scene=0.2)                # another frame of the same video still competes
    p = _img(db, "P.jpg"); _scene(p, 0.1)
    _finished(db)
    result = composition.search_composition([
        _cond("scene", {"kind": "frame", "video_id": v, "ts": 1.0})], media="all")
    assert _ids(result) == [p, ("video", v)]
    assert result["items"][1]["rep_ts"] == 5.0
    assert result["conditions"][0]["reference"] == {"kind": "frame", "video_id": v, "ts": 1.0}


def test_a_frame_person_can_be_the_clothing_reference(app_db, dino_on, videos_on):
    db = app_db
    v = make_video(db, "v.mp4")
    _frame(db, v, 1.0)
    ref_inst = _frame_person(db, v, 1.0, cloth=0.0)
    near = _img(db, "near.jpg"); _person(db, near, cloth=0.1)
    far = _img(db, "far.jpg"); _person(db, far, cloth=0.5)
    _finished(db)
    result = composition.search_composition([
        _cond("clothing", {"kind": "frame", "video_id": v, "ts": 1.0, "subject_id": ref_inst})])
    assert _ids(result) == [near, far]


def test_frames_are_unknown_not_unlike_when_the_axis_has_no_frame_vectors(app_db, dino_on, videos_on):
    """When clothing has no video frame vectors yet, videos are unindexed on
    clothing (frames_unindexed) and still appear in results."""
    db = app_db
    a = _img(db, "A.jpg"); _scene(a, 0.0)
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0)
    v = make_video(db, "v.mp4")
    _frame(db, v, 1.0, scene=0.1)
    _finished(db)
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b, "subject_id": b_inst}),
    ], media="all")
    card = result["items"][0]
    assert card["type"] == "video"
    assert card["axes"]["clothing"]["reason"] == composition.UNKNOWN_FRAMES
    cloth_cond = next(c for c in result["conditions"] if c["axis"] == "clothing")
    assert cloth_cond["frames"] is False
    assert any("衣著軸還沒有影片幀" in n for n in result["notes"])


# ---------- reference resolution & validation ----------

def test_resolve_lists_subjects_faces_axes_and_a_version(app_db, dino_on, faces_on):
    db = app_db
    ref = _img(db, "ref.jpg"); _scene(ref, 0.0)
    a = _person(db, ref, cloth=0.0, pose_dir=[1, 0], bbox=(0.0, 0.0, 0.5, 1.0), person_idx=0)
    b = _person(db, ref, bbox=(0.5, 0.0, 1.0, 1.0), person_idx=1, quality=0.01)
    fa = _face(db, ref, 0.0, idx=0, bbox=(0.1, 0.1, 0.3, 0.3))
    _finished(db)

    out = composition.resolve({"kind": "image", "image_id": ref})
    assert out["kind"] == "image" and out["image_id"] == ref and out["name"] == "ref.jpg"
    assert [s["subject_id"] for s in out["subjects"]] == [a, b]
    assert out["subjects"][0]["axes"] == {"clothing": True, "pose": True, "exposure": False}
    assert out["subjects"][0]["face_id"] == fa
    assert out["subjects"][1]["axes"] == {"clothing": False, "pose": False, "exposure": False}
    assert out["faces"][0]["subject_id"] == a
    assert out["axes"]["scene"]["available"] and out["axes"]["clothing"]["subjects"] == [a]
    assert out["axes"]["exposure"]["available"] is False
    assert out["axes"]["person"]["faces"] == [fa]
    assert out["default_subject_id"] == a and out["default_face_id"] == fa
    assert isinstance(out["version"], str) and len(out["version"]) == 12

    # Version tracks the person list: re-detecting an extra person invalidates the old version.
    _person(db, ref, person_idx=2)
    assert composition.resolve({"kind": "image", "image_id": ref})["version"] != out["version"]


def test_search_rejects_a_stale_reference_instead_of_pointing_it_elsewhere(app_db, dino_on):
    db = app_db
    ref = _img(db, "ref.jpg"); inst = _person(db, ref, cloth=0.0)
    _person(db, _img(db, "c.jpg"), cloth=0.2)
    _finished(db)
    version = composition.resolve({"kind": "image", "image_id": ref})["version"]
    ok = composition.search_composition([_cond(
        "clothing", {"kind": "image", "image_id": ref, "subject_id": inst, "version": version})])
    assert ok["status"] == "ok"
    _person(db, ref, person_idx=1)                      # persons rebuilt
    with pytest.raises(CompositionError) as exc:
        composition.search_composition([_cond(
            "clothing", {"kind": "image", "image_id": ref, "subject_id": inst,
                         "version": version})])
    assert exc.value.code == "reference_stale" and exc.value.axis == "clothing"
    assert exc.value.detail()["axis"] == "clothing"


def test_search_validates_ownership_axis_features_and_ambiguity(app_db, dino_on):
    db = app_db
    ref = _img(db, "ref.jpg")
    one = _person(db, ref, cloth=0.0, person_idx=0)
    two = _person(db, ref, cloth=0.1, person_idx=1)
    other = _img(db, "other.jpg"); stranger = _person(db, other, cloth=0.5)
    bare = _img(db, "bare.jpg"); bare_inst = _person(db, bare)
    _finished(db)

    def code(conds, **kw):
        with pytest.raises(CompositionError) as exc:
            composition.search_composition(conds, **kw)
        return exc.value.code

    assert code([_cond("clothing", {"kind": "image", "image_id": ref})]) == "subject_required"
    assert code([_cond("clothing", {"kind": "image", "image_id": ref,
                                    "subject_id": stranger})]) == "subject_mismatch"
    assert code([_cond("clothing", {"kind": "image", "image_id": bare,
                                    "subject_id": bare_inst})]) == "reference_unusable"
    assert code([_cond("clothing", {"kind": "image", "image_id": bare})]) == "reference_unusable"
    assert code([_cond("scene", {"kind": "image", "image_id": 999_999})]) == "reference_missing"
    assert code([_cond("scene", {"kind": "frame", "video_id": 1, "ts": 3.0})]) == "reference_missing"
    assert code([_cond("scene", {"kind": "image", "image_id": ref})]) == "reference_unusable"
    assert code([]) == "conditions_empty"
    assert code([_cond("clothing", {"kind": "image", "image_id": ref, "subject_id": one}),
                 _cond("clothing", {"kind": "image", "image_id": ref, "subject_id": two})]
                ) == "axis_duplicate"
    assert code([_cond("smell", {"kind": "image", "image_id": ref})]) == "axis_invalid"
    assert code([_cond("clothing", {"kind": "image", "image_id": ref, "subject_id": one})],
                person_binding="both") == "binding_invalid"
    assert code([_cond("clothing", {"kind": "image", "image_id": ref, "subject_id": one})],
                media="gif") == "media_invalid"
    # Auto-select when only one usable person exists.
    solo = _img(db, "solo.jpg"); solo_inst = _person(db, solo, cloth=0.0)
    _finished(db)
    result = composition.search_composition([_cond("clothing", {"kind": "image", "image_id": solo})])
    assert result["conditions"][0]["subject_id"] == solo_inst


def test_model_off_makes_the_reference_unusable_out_loud(app_db, monkeypatch):
    db = app_db
    ref = _img(db, "ref.jpg"); _scene(ref, 0.0)
    _finished(db)
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    with pytest.raises(CompositionError) as exc:
        composition.search_composition([_cond("scene", {"kind": "image", "image_id": ref})])
    assert exc.value.code == "reference_unusable" and "DINOv2" in str(exc.value)
    out = composition.resolve({"kind": "image", "image_id": ref})
    assert out["axes"]["scene"]["available"] is False
    assert out["axes"]["person"]["available"] is False       # face recognition off by default


def test_no_candidates_is_a_status_not_an_error(app_db, dino_on):
    db = app_db
    ref = _img(db, "ref.jpg"); _scene(ref, 0.0)
    lonely = _img(db, "lonely.jpg")                     # no scene vector
    _finished(db)
    result = composition.search_composition([_cond("scene", {"kind": "image", "image_id": ref})])
    assert result["status"] == "no_candidates" and result["items"] == []
    assert result["unevaluated"] == {"images": 1, "frames": 0}


def test_exposure_filter_cuts_the_pool_after_scoring_and_keeps_percentiles(app_db, dino_on):
    """NudeNet exposure filter: score first, then drop non-matching media from
    the pool while preserving the percentiles of survivors; invalid filters raise
    `filters_invalid` rather than blaming a slot."""
    import app.nudenet_index as ni
    db = app_db
    a, b, c = _two_axis_library(db)
    crop = {"bbox": [0.25, 0.2, 0.75, 0.98], "crop_box": [0.2, 0.12, 0.8, 1.0], "size": [800, 1200]}
    verdicts = {"C": [{"label": "FEMALE_BREAST_EXPOSED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]}],   # high
                "D": [{"label": "FEMALE_BREAST_COVERED", "score": 0.9, "box": [0.4, 0.3, 0.6, 0.45]}],   # low
                "E": [{"label": "FACE_FEMALE", "score": 0.9, "box": [0.45, 0.05, 0.55, 0.15]}]}          # none; F stays unknown
    for name, boxes in verdicts.items():
        pid = db.query("SELECT id FROM pose_instances WHERE image_id=?", (c[name],))[0]["id"]
        ni.store_person(ni.SCOPE_IMAGE, pid, c[name], None, crop, boxes, None, ni.NudeNetSettings())
    plain = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})])
    pct = {it["id"]: it["axes"]["scene"]["percentile"] for it in plain["items"]}
    filtered = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})],
                                              filters={"exposure": ["low", "high"]})
    assert _ids(filtered) == [c["D"], c["C"]] and filtered["total"] == 2
    assert [it["axes"]["scene"]["percentile"] for it in filtered["items"]] == [pct[c["D"]], pct[c["C"]]]
    assert filtered["filters"] == {"exposure": ["low", "high"], "breast": [], "genitalia": [], "buttocks": [], "nudity": []}
    unknown = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})],
                                             filters={"exposure": ["unknown"]})
    assert _ids(unknown) == [c["F"]]
    nothing = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})],
                                             filters={"breast": ["exposed"], "exposure": ["none"]})
    assert nothing["status"] == "no_candidates" and nothing["items"] == []
    with pytest.raises(composition.CompositionError) as err:
        composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})],
                                       filters={"exposure": ["naked"]})
    assert err.value.code == "filters_invalid" and err.value.detail()["axis"] is None
