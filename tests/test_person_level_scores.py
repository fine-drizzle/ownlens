"""人物層級的證據入口(組合搜尋的第 1 步)。

組合搜尋要把「衣著像 B」「姿勢像 D」「穿這麼多」綁在**同一個人**身上才算一個
匹配,而既有的四根人物軸(姿勢、衣著、穿著程度、人臉)都在自己內部就把人收成
媒體了 —— 姿勢還先依 max_distance 把太遠的整個丟掉。這個檔案釘的是新入口的
四件事:留在人物層、不截斷、不混人、以及**既有入口一個位元都沒變**。
"""
import json

import numpy as np
import pytest

from app import face, pose, regions, search, visual_model
from tests.conftest import (
    add_face_row as _add_face,
    add_video_face_row as _add_video_face,
    bone_directions, insert_pose_instance, make_image, make_video, make_video_frame,
    seed_composition_person, unit_vec,
)

DIM = 512
VKEY = visual_model.DEFAULT_VISUAL_MODEL
CLOTH_DIM = 8
COVER = regions.COVER_SPACE, regions.COVER_MODEL


def _img(db, path):
    return make_image(db, path, unit_vec(DIM, 0))


def _video_person(db, video_id, ts, desc, quality=0.8, person_idx=0) -> int:
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    return db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), quality, pose.ORIENTATION_UNKNOWN, 0.0,
         pose.FACING_UNKNOWN, 0.0))


# ---------- 姿勢:不套 max_distance ----------

def test_pose_instance_entry_keeps_the_far_candidate_the_old_entry_drops(app_db):
    """同一個查詢、同一級嚴格度:舊入口把正交的姿勢(距離 0.5 > 寬 0.18)整個
    丟掉,新入口留著、分數比像的那個低。"""
    db = app_db
    q = _img(db, "q.jpg")
    near_img, far_img = _img(db, "near.jpg"), _img(db, "far.jpg")
    q_inst = insert_pose_instance(db, q, desc=bone_directions([1, 0]))
    near = insert_pose_instance(db, near_img, desc=bone_directions([1, 0]))
    far = insert_pose_instance(db, far_img, desc=bone_directions([0, 1]))
    pose.invalidate_cache()

    old = pose.similarity_scores(q, strictness="寬")
    assert near_img in old and far_img not in old          # 舊行為不變

    scores, message = pose.instance_similarity_scores(q_inst, strictness="寬")
    assert message is None
    key_near, key_far = ("pose_instance", near), ("pose_instance", far)
    assert key_near in scores and key_far in scores
    assert scores[key_near] > scores[key_far] > 0.0
    assert ("pose_instance", q_inst) not in scores          # 自己不是自己的鄰居


def test_pose_instance_entry_still_refuses_what_is_not_comparable(app_db):
    """品質低於門檻的候選是「無法比較」,不是「很不像」:不在 dict 裡。
    參考自己品質太低時要說出來,呼叫端才能要求換一個參考。"""
    db = app_db
    q = _img(db, "q.jpg")
    q_inst = insert_pose_instance(db, q, desc=bone_directions([1, 0]))
    bad = insert_pose_instance(db, _img(db, "bad.jpg"),
                               desc=bone_directions([1, 0]), quality=0.01)
    weak = insert_pose_instance(db, _img(db, "weak.jpg"),
                                desc=bone_directions([1, 0]), quality=0.01)
    pose.invalidate_cache()

    scores, message = pose.instance_similarity_scores(q_inst, strictness="寬")
    assert message is None
    assert ("pose_instance", bad) not in scores

    scores, message = pose.instance_similarity_scores(weak, strictness="寬")
    assert scores == {} and "信心太低" in message

    scores, message = pose.instance_similarity_scores(999_999, strictness="寬")
    assert scores == {} and "找不到" in message


def test_pose_instance_entry_keys_frames_by_their_own_scope(app_db):
    """照片人物 id 與幀人物 id 是兩條序號:5 號照片人與 5 號幀人不可以撞在
    同一個鍵上。"""
    db = app_db
    q = _img(db, "q.jpg")
    q_inst = insert_pose_instance(db, q, desc=bone_directions([1, 0]))
    photo = insert_pose_instance(db, _img(db, "p.jpg"), desc=bone_directions([1, 0]))
    video_id = make_video(db, "v.mp4")
    make_video_frame(db, video_id, 1.0, unit_vec(DIM, 1))
    frame_inst = _video_person(db, video_id, 1.0, bone_directions([0, 1]))
    pose.invalidate_cache()

    scores, _ = pose.instance_similarity_scores(q_inst, include_frames=True)
    assert ("pose_instance", photo) in scores
    assert ("video_pose_instance", frame_inst) in scores
    assert scores[("pose_instance", photo)] > scores[("video_pose_instance", frame_inst)]

    # 反過來:幀人物當參考,照片與幀都排得出來,而且自己不在裡面。
    scores, message = pose.instance_similarity_scores(
        frame_inst, scope="video_pose_instance", include_frames=True)
    assert message is None
    assert ("video_pose_instance", frame_inst) not in scores
    assert ("pose_instance", q_inst) in scores


# ---------- 衣著:三個 family 先在同一個人身上融合 ----------

@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def _cloth_vec(*axes: int) -> np.ndarray:
    v = np.zeros(CLOTH_DIM, dtype=np.float32)
    for axis in axes:
        v[axis] = 1.0
    return (v / np.linalg.norm(v)).astype(np.float32)


def _dress(instance_id, *, dino, color, scope=regions.SCOPE_POSE_INSTANCE):
    regions.store(scope, instance_id, regions.cloth_space("upper", "dino"), VKEY, dino)
    regions.store(scope, instance_id, regions.cloth_space("upper", "color"),
                  regions.COLOR_MODEL, color)


def _cloth_person(db, image_id, person_idx=0) -> int:
    instance_id = seed_composition_person(db, image_id, person_idx=person_idx)
    db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?", (db.now(), image_id))
    return instance_id


def _finished_clothing(db):
    ids = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE pose_indexed_at IS NOT NULL")]
    regions.mark_indexed(regions.AXIS_CLOTHING, ids)
    search.invalidate_region_cache()


def test_clothing_fusion_does_not_mix_two_people_in_one_photo(app_db, dino_on):
    """合照裡甲的 DINO 最像、乙的顏色最像;另一張照片的丙兩項都是第二名。

    媒體層(既有 neighborhood 的衣著軸):合照在兩個 family 都拿第一 → 滿分 1.0,
    贏丙 —— 那是「一張圖任一人像就算像」的規則,對 neighborhood 是對的。
    人物層(組合搜尋):沒有任何一個人在兩個 family 都是第一,所以沒有人拿到
    1.0;而丙(2, 2)要贏乙(3, 1)。甲對丙的勝負由 family 權重決定(DINO 0.60
    比顏色 0.25 重),這裡不釘它。
    """
    db = app_db
    q_img = _img(db, "q.jpg")
    q_inst = _cloth_person(db, q_img)
    _dress(q_inst, dino=_cloth_vec(0), color=_cloth_vec(1))

    group = _img(db, "group.jpg")
    a = _cloth_person(db, group, person_idx=0)
    b = _cloth_person(db, group, person_idx=1)
    _dress(a, dino=_cloth_vec(0), color=_cloth_vec(5))          # 甲:DINO 第一
    _dress(b, dino=_cloth_vec(6), color=_cloth_vec(1))          # 乙:顏色第一
    solo = _img(db, "solo.jpg")
    c = _cloth_person(db, solo)
    _dress(c, dino=_cloth_vec(0, 2), color=_cloth_vec(1, 3))    # 丙:兩項第二
    _finished_clothing(db)

    media, warning, meta = search.clothing_scores(q_img)
    assert warning is None and meta["families"] == ["color", "dino"]
    assert media[("image", group)] == pytest.approx(1.0)      # 甲的 DINO + 乙的顏色
    assert media[("image", group)] > media[("image", solo)]

    per_person, warning, meta = search.clothing_instance_scores("pose_instance", q_inst)
    assert warning is None and meta["families"] == ["color", "dino"]
    key = lambda inst: ("pose_instance", inst)
    assert key(q_inst) not in per_person
    assert set(per_person) == {key(a), key(b), key(c)}
    assert max(per_person.values()) < 1.0                     # 沒有人兩項都第一
    assert per_person[key(c)] > per_person[key(b)]


def test_clothing_instance_entry_uses_the_named_person_not_the_best_one(app_db, dino_on):
    """參考裡有兩個人:使用者指定的是穿 (0) 的那位,不是「參考裡最像候選的
    任何一個人」。"""
    db = app_db
    ref = _img(db, "ref.jpg")
    wanted = _cloth_person(db, ref, person_idx=0)
    other = _cloth_person(db, ref, person_idx=1)
    _dress(wanted, dino=_cloth_vec(0), color=_cloth_vec(1))
    _dress(other, dino=_cloth_vec(4), color=_cloth_vec(5))
    like_wanted = _cloth_person(db, _img(db, "w.jpg"))
    like_other = _cloth_person(db, _img(db, "o.jpg"))
    _dress(like_wanted, dino=_cloth_vec(0), color=_cloth_vec(1))
    _dress(like_other, dino=_cloth_vec(4), color=_cloth_vec(5))
    _finished_clothing(db)

    scores, _, _ = search.clothing_instance_scores("pose_instance", wanted)
    assert scores[("pose_instance", like_wanted)] > scores[("pose_instance", like_other)]
    # 同一張參考照片裡的另一個人不是候選(參考媒體整張排除)。
    assert ("pose_instance", other) not in scores

    scores, _, _ = search.clothing_instance_scores("pose_instance", other)
    assert scores[("pose_instance", like_other)] > scores[("pose_instance", like_wanted)]


def test_clothing_instance_entry_says_why_the_reference_is_unusable(app_db, dino_on):
    db = app_db
    ref = _img(db, "ref.jpg")
    bare = _cloth_person(db, ref)                    # 有人,但沒有衣著裁切
    dressed = _cloth_person(db, _img(db, "d.jpg"))
    _dress(dressed, dino=_cloth_vec(0), color=_cloth_vec(1))
    _finished_clothing(db)

    scores, warning, _ = search.clothing_instance_scores("pose_instance", bare)
    assert scores == {} and "衣著裁切" in warning
    scores, warning, _ = search.clothing_instance_scores("pose_instance", 999_999)
    assert scores == {} and "找不到" in warning
    with pytest.raises(ValueError):
        search.clothing_instance_scores("image", dressed)


# ---------- 穿著程度:人物層 ----------

def _cover(ratios, present=(1.0, 1.0, 1.0, 1.0)) -> np.ndarray:
    return np.asarray(list(ratios) + list(present), dtype=np.float32)


def _covered_person(db, path, ratios, present=(1.0, 1.0, 1.0, 1.0)) -> int:
    instance_id = _cloth_person(db, _img(db, path))
    regions.store(regions.SCOPE_POSE_INSTANCE, instance_id, *COVER,
                  _cover(ratios, present))
    return instance_id


def _finished_exposure(db):
    ids = [r["id"] for r in db.query(
        "SELECT id FROM images WHERE pose_indexed_at IS NOT NULL")]
    regions.mark_indexed(regions.AXIS_EXPOSURE, ids)
    search.invalidate_region_cache()


def test_exposure_instance_entry_ranks_people_and_keeps_unknown_absent(app_db):
    db = app_db
    q = _covered_person(db, "q.png", (0.9, 0.9, 0.9, 0.9))
    close = _covered_person(db, "close.png", (0.85, 0.9, 0.95, 0.9))
    far = _covered_person(db, "far.png", (0.1, 0.0, 0.1, 0.0))
    # 只量到腿、而查詢只量到上半身 → 沒有共同區域 → 不可比,不是 0 分。
    legs_only = _covered_person(db, "legs.png", (0.0, 0.0, 0.0, 0.2), (0, 0, 0, 1))
    upper_only = _covered_person(db, "upper.png", (0.9, 0.0, 0.0, 0.0), (1, 0, 0, 0))
    _finished_exposure(db)

    scores, warning, meta = search.exposure_instance_scores("pose_instance", q)
    assert warning is None and meta["space"] == regions.COVER_SPACE
    key = lambda inst: ("pose_instance", inst)
    assert scores[key(close)] > scores[key(far)] > 0.0
    assert key(q) not in scores
    assert key(legs_only) in scores                   # 查詢四區都有,比得到腿

    scores, warning, _ = search.exposure_instance_scores("pose_instance", upper_only)
    assert warning is None
    assert key(legs_only) not in scores               # 沒有共同區域 → unknown
    assert key(close) in scores

    # 既有的媒體層入口一如往常(照片鍵、max 收斂)。
    media, warning, _ = search.exposure_scores(
        db.query("SELECT image_id FROM pose_instances WHERE id=?", (q,))[0]["image_id"])
    assert warning is None and len(media) == 4


def test_exposure_instance_entry_says_why_the_reference_is_unusable(app_db):
    db = app_db
    nothing = _cloth_person(db, _img(db, "n.jpg"))   # 有人,沒量到任何區域
    _covered_person(db, "c.png", (0.5, 0.5, 0.5, 0.5))
    _finished_exposure(db)
    scores, warning, _ = search.exposure_instance_scores("pose_instance", nothing)
    assert scores == {} and "量不到" in warning


# ---------- 人臉:臉層 ----------


def test_face_level_scores_keep_each_face_and_the_old_entry_still_collapses(app_db):
    db = app_db
    q_img = _img(db, "q.jpg")
    q_face = _add_face(db, q_img, unit_vec(4, 0))
    group = _img(db, "group.jpg")
    same = _add_face(db, group, unit_vec(4, 0), idx=0)
    other = _add_face(db, group, unit_vec(4, 1), idx=1)
    face.invalidate_similarity_cache()

    query = [face.face_vector(q_face, "image")]
    assert query[0] is not None
    per_face = face.face_scores(query, "image", exclude_face_id=q_face)
    assert q_face not in per_face
    assert per_face[same] == pytest.approx(1.0)
    assert per_face[other] == pytest.approx(0.0)

    media = face.similarity_scores(q_img)             # 既有:合照取最像的那張臉
    assert media == {group: pytest.approx(1.0)}


def test_face_level_scores_for_frames_and_missing_faces(app_db):
    db = app_db
    q_img = _img(db, "q.jpg")
    q_face = _add_face(db, q_img, unit_vec(4, 0))
    video_id = make_video(db, "v.mp4")
    make_video_frame(db, video_id, 2.0, unit_vec(DIM, 1))
    frame_face = _add_video_face(db, video_id, 2.0, unit_vec(4, 0))
    face.invalidate_similarity_cache()

    per_face = face.face_scores([face.face_vector(q_face, "image")], "frame")
    assert per_face == {frame_face: pytest.approx(1.0)}
    assert face.face_vector(999_999, "image") is None
    assert face.frame_similarity_scores(q_img) == {(video_id, 2.0): pytest.approx(1.0)}
