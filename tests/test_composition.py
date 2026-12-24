"""組合搜尋(app/composition.py):多參考、先比最弱項、較不符合的往後排。

編碼器一個都不載:每根軸的相似度用合成向量控制(graded:離參考的餘弦隨 t
單調下降),釘的是規格 §2/§3 的排序契約 —— 各項都接近的 C 排在單項極像、另一項
很弱的 D 前面而 D 仍在;最弱項同分由主要 RRF 決定;未知與低分分開;同人與不限
同人的差別;臉與身體的保守連結;影片幀不能拼接;參考自己不在結果裡。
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
    """離 basis `near` 越遠(t 越大)餘弦越低,給每根軸一個**嚴格**的名次。"""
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


NO_POSE = np.zeros(pose.N_BONES, dtype=np.float32)   # 沒有一根骨骼可比 → 不可比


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
    """DINO 與顏色兩個 family 給同一個 t:名次一致,融合後的順序就是 t 的順序。
    顏色一定要寫 —— `frame_capable_axes()` 是問顏色 family 來判斷衣著軸看不看得見
    影片幀的。"""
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
    """場景參考 A、衣著參考 B,四個候選:
      場景名次  D(1) C(2) E(3) F(4)
      衣著名次  C(1) E(2) F(3) D(4)
    最弱項:C .75、E .5、F .25、D .25;D 與 F 同分時由主要 RRF 決定(D 贏)。"""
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


# ---------- 排序 ----------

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
    # 參考自己不在結果裡;可評分/未評估的數字對得上(6 張圖:2 張參考、4 個候選)。
    assert a not in _ids(result) and b not in _ids(result)
    assert result["evaluated"] == {"images": 4, "frames": 0, "videos": 0}
    assert result["unevaluated"] == {"images": 0, "frames": 0}
    assert [c_["axis"] for c_ in result["conditions"]] == ["scene", "clothing"]
    assert result["conditions"][1]["subject_id"] is not None


def test_weakest_tie_is_broken_by_primary_rrf_and_secondary_never_crosses_it(app_db, dino_on):
    db = app_db
    a, b, c = _two_axis_library(db)
    # D(場景 1、衣著 4)與 F(場景 4、衣著 3)最弱項同為 .25;D 的 RRF 較高。
    result = composition.search_composition([
        _cond("scene", {"kind": "image", "image_id": a}),
        _cond("clothing", {"kind": "image", "image_id": b}),
    ])
    d, f = [it for it in result["items"] if it["id"] in (c["D"], c["F"])]
    assert d["sort"]["min_primary"] == f["sort"]["min_primary"] == 0.25
    assert d["sort"]["rrf_primary"] > f["sort"]["rrf_primary"]

    # 把衣著改成次要偏好:主要只剩場景,順序完全由場景決定(D C E F),
    # 衣著只在場景同分時才說話 —— 這裡沒有同分,所以它一票都投不進去。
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
    # 等權 RRF:C(2,1) > D(1,4)? 1/62+1/61 = .03252 vs 1/61+1/64 = .03202 → C, D, E, F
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
    # 限制張數只裁尾巴,不改前段順序。
    short = composition.search_composition([_cond("scene", {"kind": "image", "image_id": a})],
                                           limit=2)
    assert _ids(short) == _ids(result)[:2] and short["total"] == result["total"]


def test_unknown_is_not_a_low_score(app_db, dino_on):
    """有衣著證據但很不像的候選,排在「沒有衣著證據」的候選前面;而且兩者的狀態
    在卡片上分得開。"""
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
    # 場景第一的 no_cloth 仍然在,只是排最後:未知降序,不淘汰。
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
    # N=3,兩張同分佔名次 1、2 → 中位 1.5 → (3 − 1.5 + 1)/3 = 0.8333
    assert pcts[twins[0]]["percentile"] == pcts[twins[1]]["percentile"] == pytest.approx(2.5 / 3)
    assert pcts[twins[0]]["rank"] == 1.5
    assert pcts[last]["percentile"] == pytest.approx(1 / 3)
    assert _ids(result) == [*sorted(twins), last]               # 同分依穩定 ID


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


# ---------- 人物與媒體 ----------

def test_same_person_binding_refuses_to_stitch_two_people(app_db, dino_on):
    """合照裡甲的衣著像、乙的姿勢像;獨照裡丙兩項都中等。
    同人模式:合照沒有任何一個人兩項都有 → 最弱項 0,輸給丙。
    不限模式:合照每項各挑最好的人 → 兩項都是第一,贏丙。"""
    db = app_db
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0)
    d = _img(db, "D.jpg"); d_inst = _person(db, d, pose_dir=[1, 0])
    group = _img(db, "group.jpg")
    _person(db, group, cloth=0.1, person_idx=0)                 # 甲:衣著像,沒姿勢
    _person(db, group, pose_dir=[1, 0.05], person_idx=1)        # 乙:姿勢像,沒衣著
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
    """同人模式下人臉偏好要掛在人物身上。臉中心落在唯一一個人物框內 → 連上,兩項
    都有;兩個框都包住那張臉 → 不冒認,臉的證據保留、其他條件未知,排在後面。"""
    db = app_db
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0, bbox=(0, 0, 1, 1))
    p = _img(db, "P.jpg"); p_face = _face(db, p, 0.0, bbox=(0.1, 0.1, 0.3, 0.3))
    clean = _img(db, "clean.jpg")
    clean_inst = _person(db, clean, cloth=0.2, bbox=(0.0, 0.0, 0.5, 1.0))
    clean_face = _face(db, clean, 0.2, bbox=(0.1, 0.1, 0.3, 0.3))
    messy = _img(db, "messy.jpg")
    _person(db, messy, cloth=0.1, bbox=(0.0, 0.0, 0.6, 1.0), person_idx=0)
    _person(db, messy, cloth=0.9, bbox=(0.1, 0.0, 1.0, 1.0), person_idx=1)
    messy_face = _face(db, messy, 0.1, bbox=(0.15, 0.1, 0.35, 0.3))   # 中心 (0.25, 0.2) 在兩框內
    _finished(db)
    conds = [_cond("clothing", {"kind": "image", "image_id": b, "subject_id": b_inst}),
             _cond("person", {"kind": "image", "image_id": p, "face_id": p_face})]

    result = composition.search_composition(conds, person_binding="same")
    assert _ids(result) == [clean, messy]
    first, second = result["items"]
    assert first["matched"] == {"subject_id": clean_inst, "face_id": clean_face}
    assert first["axes"]["person"]["state"] == first["axes"]["clothing"]["state"] == "ok"
    # messy:臉連不到人 → 最好的人物也只有一項;臉的證據沒丟。
    assert second["sort"]["min_primary"] == 0.0
    assert second["matched"]["face_id"] in (messy_face, None)
    states = {second["axes"]["clothing"]["state"], second["axes"]["person"]["state"]}
    assert states == {"ok", "unknown"}

    # 不限同人:messy 的衣著(0.1)比 clean(0.2)像,臉也比較像 → 反過來贏。
    loose = composition.search_composition(conds, person_binding="any")
    assert _ids(loose) == [messy, clean]
    assert loose["items"][0]["axes"]["person"]["face_id"] == messy_face


def test_frames_of_one_video_are_scored_separately_and_never_stitched(app_db, dino_on, videos_on):
    """影片 V 的第 1 秒場景像、第 2 秒衣著像;照片 P 兩項都中等。
    V 不能拿第 1 秒的場景配第 2 秒的衣著 → 最佳幀仍有一項未知 → 排在 P 後面。"""
    db = app_db
    a = _img(db, "A.jpg"); _scene(a, 0.0)
    b = _img(db, "B.jpg"); b_inst = _person(db, b, cloth=0.0)
    p = _img(db, "P.jpg"); _scene(p, 0.3); _person(db, p, cloth=0.3)
    v = make_video(db, "v.mp4")
    _frame(db, v, 1.0, scene=0.05); _frame_person(db, v, 1.0)              # 場景像、沒衣著
    _frame(db, v, 2.0);             _frame_person(db, v, 2.0, cloth=0.05)   # 衣著像、沒場景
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
    assert photos_only["unevaluated"] == {"images": 1, "frames": 0}   # B 沒有場景向量


def test_a_frame_can_be_the_reference_and_its_other_frames_still_compete(app_db, dino_on, videos_on):
    db = app_db
    v = make_video(db, "v.mp4")
    _frame(db, v, 1.0, scene=0.0)                # 參考幀
    _frame(db, v, 5.0, scene=0.2)                # 同支影片的另一幀:仍可參與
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
    """衣著軸還沒有任何影片幀向量時,影片在衣著上是「尚未索引」:狀態
    frames_unindexed,卡片仍然在。"""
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


# ---------- 參考解析與驗證 ----------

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

    # 版本跟著人物清單走:重新偵測多了一個人,舊版本就過期。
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
    _person(db, ref, person_idx=1)                      # 人物重建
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
    # 只有一個可用人物時自動選取。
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
    assert out["axes"]["person"]["available"] is False       # 人臉辨識預設關閉


def test_no_candidates_is_a_status_not_an_error(app_db, dino_on):
    db = app_db
    ref = _img(db, "ref.jpg"); _scene(ref, 0.0)
    lonely = _img(db, "lonely.jpg")                     # 沒有場景向量
    _finished(db)
    result = composition.search_composition([_cond("scene", {"kind": "image", "image_id": ref})])
    assert result["status"] == "no_candidates" and result["items"] == []
    assert result["unevaluated"] == {"images": 1, "frames": 0}


def test_exposure_filter_cuts_the_pool_after_scoring_and_keeps_percentiles(app_db, dino_on):
    """NudeNet 裸露篩選(legacy/docs/WORK-2026-09-NUDENET.md):先評分、再從候選池拿掉不符合的
    媒體,留下來的百分位和沒篩選時一模一樣;篩選壞了是 filters_invalid,不是某一槽壞了。"""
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
