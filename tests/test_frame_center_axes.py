"""以一張抽樣幀為中心時,場景與穿著程度要真的答得出來。

這兩根軸的幀向量從 2026-09-09 起是存在的(索引端見 `test_video_frame_axes.py`、
`test_video_axes_backfill.py`),但查詢端一度還把它們送去 `_axis_frame_unindexed`
—— 於是同一次查詢裡會有兩句互相矛盾的話:`frame_capable_axes()` 說這根軸看得見
影片,而軸自己說「影片幀還沒有場景向量」。使用者那一側看到的是:設定頁寫著場景
100% 建好了,點一張幀當中心往場景走,卻被告知還沒索引。

所以這裡釘的是三件事:

1. 有向量就要真的排名(而且中心自己不算自己的鄰居)。
2. 沒有向量時,「還沒補跑」與「補跑過了但這一幀量不出來」是**兩句**話 ——
   只有前者按得動設定頁那顆按鈕。
3. 沒有任何一根軸可以同時「看得見幀」又回答「還沒索引」。
"""
import json

import numpy as np
import pytest

from app import pose, regions, search, visual_model
from tests.conftest import PRIMARY_MODEL, make_image, make_video, make_video_frame, unit_vec

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


@pytest.fixture
def videos_on(app_db):
    app_db.set_setting("videos_enabled", "1")
    return app_db


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def _frame(db, video_id, ts, axis=0):
    make_video_frame(db, video_id, ts, unit_vec(DIM, axis))


def _photo_scene(db, path, clip_axis, scene_axis):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                  unit_vec(VDIM, scene_axis))
    return image_id


def _video_instance(db, video_id, ts, person_idx=0):
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32).tobytes()
    desc = np.zeros(pose.N_BONES * 2, dtype=np.float32).tobytes()
    return db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, bbox, kp2d, "
        "desc2d, desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, json.dumps([0.1, 0.1, 0.9, 0.9]), kp, desc, desc,
         np.ones(pose.N_BONES, dtype=np.float32).tobytes(), 0.9))


def _cover(ratios):
    """covered-fraction + present flags,和 regions.coverage_vector 同一個佈局。"""
    return np.array([*ratios, *([1.0] * len(ratios))], dtype=np.float32)


def _keys(out):
    """結果卡的身分:照片是 id,影片是 video_id(一支影片一張卡)。"""
    return [(it["type"], it.get("id", it.get("video_id"))) for it in out["items"]]


def _said(out, axis):
    return [w for w in out["warnings"] if w.startswith(f"{axis}:")]


# ---------- 場景 ----------

def test_scene_ranks_from_a_frame_centre(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _frame(videos_on, vid, 9.0)
    regions.store_frame(vid, 1.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    regions.store_frame(vid, 9.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    near = _photo_scene(videos_on, "C:/p/near.jpg", 1, 0)
    far = _photo_scene(videos_on, "C:/p/far.jpg", 2, 5)

    out = search.neighborhood_from_frame(vid, 1.0, {"scene": 1.0})

    assert out["axes"]["scene"]["available"] is True
    # 覆蓋率那種「圖庫還很小」的提醒可以有;「還沒索引」不行。
    assert not [w for w in _said(out, "scene") if "還沒" in w or "補跑" in w]
    kinds = _keys(out)
    assert ("image", near) in kinds and ("image", far) in kinds
    # 同一支影片的另一幀也是候選,收成一張卡;中心自己不在裡面。
    assert ("video", vid) in kinds
    assert out["axes"]["scene"]["frame_candidates"] == 2


def test_a_frame_the_backfill_has_not_reached_offers_the_button(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _photo_scene(videos_on, "C:/p/a.jpg", 1, 0)

    out = search.neighborhood_from_frame(vid, 1.0, {"scene": 1.0, "overall": 1.0})

    warning = _said(out, "scene")
    assert warning and "補跑" in warning[0]


def test_a_frame_the_backfill_looked_at_says_the_other_thing(videos_on, dino_on):
    """人物填滿畫面就沒有場景。那是最終答案,不是「還沒建」—— 講成後者會讓
    使用者一直去按一顆按不出東西的按鈕。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    regions.mark_video_frame(vid, 1.0, regions.AXIS_SCENE)
    _photo_scene(videos_on, "C:/p/a.jpg", 1, 0)

    out = search.neighborhood_from_frame(vid, 1.0, {"scene": 1.0, "overall": 1.0})

    warning = _said(out, "scene")[0]
    assert "補跑" not in warning
    assert "量不出來" in warning


# ---------- 穿著程度 ----------

def test_exposure_ranks_from_a_frame_centre(videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (vid, 9.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)
    centre = _video_instance(videos_on, vid, 1.0)
    same = _video_instance(videos_on, other, 2.0)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, centre, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover([0.9, 0.9, 0.9, 0.9]))
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, same, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover([0.9, 0.9, 0.9, 0.9]))

    out = search.neighborhood_from_frame(vid, 1.0, {"exposure": 1.0})

    assert out["axes"]["exposure"]["available"] is True
    ids = _keys(out)
    assert ("video", other) in ids
    # 中心那一幀被排掉了 —— 它是唯一有向量的 vid 幀,所以 vid 整支不該出現。
    assert ("video", vid) not in ids


def test_exposure_without_vectors_still_distinguishes_the_two_reasons(videos_on,
                                                                     dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _video_instance(videos_on, vid, 1.0)

    before = search.neighborhood_from_frame(vid, 1.0,
                                            {"exposure": 1.0, "overall": 1.0})
    regions.mark_video_frame(vid, 1.0, regions.AXIS_EXPOSURE)
    after = search.neighborhood_from_frame(vid, 1.0,
                                           {"exposure": 1.0, "overall": 1.0})

    said_before = _said(before, "exposure")[0]
    said_after = _said(after, "exposure")[0]
    assert "補跑" in said_before
    assert "補跑" not in said_after and "身體區域" in said_after


# ---------- 兩句話不能互相矛盾 ----------

def test_no_axis_is_both_frame_capable_and_answered_as_unindexed(videos_on, dino_on):
    """這就是那個 bug 的形狀:一邊說看得見,一邊說還沒索引。任何一根軸都不行。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    regions.store_frame(vid, 1.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    inst = _video_instance(videos_on, vid, 1.0)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, inst, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover([0.5, 0.5, 0.5, 0.5]))
    search.invalidate_region_cache()

    capable = search.frame_capable_axes()
    assert "scene" in capable and "exposure" in capable

    for axis in capable:
        _, _, meta = search._frame_center_axis(vid, 1.0, axis, None, True, True)
        assert meta.get("reason") != search.REASON_FRAMES, axis


def test_the_axis_that_really_has_no_frame_vectors_still_says_so(videos_on, dino_on):
    """互動軸要的是「畫面裡兩個夠近的人」的聯集框,幀上還沒有。它要照實說,而且
    不能被算進 frame_capable_axes() —— 兩件事必須一起成立。

    衣著**不再**在這裡:階段 B 之後它的幀向量會存在,所以它的「有沒有」和場景、
    穿著程度一樣是逐幀的資料問題,由 `clothing_scores` 自己回答。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)

    capable = search.frame_capable_axes()
    assert "interaction" not in capable
    _, warning, meta = search._frame_center_axis(vid, 1.0, "interaction", None,
                                                 True, True)
    assert meta.get("reason") == search.REASON_FRAMES
    assert "還沒" in warning


def test_clothing_from_a_frame_centre_answers_per_frame(videos_on, dino_on):
    """沒有人的幀說「沒有偵測到人」,不是「這根軸看不見影片」—— 後者從階段 B
    之後就是假的,而且它會讓使用者以為那個方向永遠走不通。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)

    _, warning, meta = search._frame_center_axis(vid, 1.0, "clothing", None,
                                                 True, True)

    assert meta.get("reason") != search.REASON_FRAMES
    assert "沒有偵測到人" in warning


# ---------- 整體軸:兩種中心必須用同一把尺 ----------
#
# D-7 的規則沒有分中心是照片還是幀:**參與這次查詢的幀全部都有 DINO 才走 visual,
# 否則整根軸(連照片候選都算在內)退回 CLIP**。幀中心一度硬走 CLIP,還附一句
# 「影片幀沒有 DINO 向量」—— 補跑跑完之後那句話是假的。
#
# 這件事比「少一根軸」更貴:地圖的核心互動是「點一張,它就變成新的中心」,中心從
# 一張照片挪到旁邊那張幀時如果尺換了,整串結果會重排一次。使用者以為自己走了一步,
# 其實是整張地圖換了座標系。

def _dino_frame(db, video_id, ts, axis=0):
    """同一個瞬間的第二列。整體軸的 DINO 向量住在 video_frames(model 是 DINO 的
    key),不是 region 那幾張表 —— 所以這裡給的是 model,不是 space。"""
    make_video_frame(db, video_id, ts, unit_vec(VDIM, axis), model=VKEY)


def test_the_overall_axis_uses_dino_from_a_frame_centre_when_every_frame_has_it(
        videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)
        _dino_frame(videos_on, video_id, ts)
    make_image(videos_on, "C:/p/a.jpg", unit_vec(VDIM, 1), model=VKEY)

    out = search.neighborhood_from_frame(vid, 1.0, {"overall": 1.0})
    axis = out["axes"]["overall"]

    assert (axis["space"], axis["model"]) == ("visual", VKEY)
    assert not any("DINO" in n for n in axis.get("notes", []))
    assert ("video", other) in _keys(out)


def test_one_frame_without_dino_sends_the_whole_overall_axis_back_to_clip(
        videos_on, dino_on):
    """全有全無(D-7)。少數幀沒有向量時它們不是排在後面,而是整個從這根軸消失,
    於是使用者看到的是「這支影片在整體軸上沒有名次」—— 一句關於索引進度的話,
    被講成了一句關於像不像的話。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)
    _dino_frame(videos_on, vid, 1.0)        # 中心有了,另一支還沒補跑

    axis = search.neighborhood_from_frame(
        vid, 1.0, {"overall": 1.0})["axes"]["overall"]

    assert (axis["space"], axis["model"]) == ("semantic", PRIMARY_MODEL)
    assert any("還有 1 張抽樣幀" in n for n in axis["notes"])


def test_a_centre_frame_without_dino_says_which_button_to_press(videos_on, dino_on):
    """中心自己沒有 DINO 向量就沒有查詢向量可用,那時退回 CLIP 是對的 —— 但話要
    指向補跑那顆按鈕,而不是說「影片幀沒有 DINO 向量」:那句話從 2026-09-09 起
    是假的,而且它把一件按得動的事講成了做不到的事。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    make_image(videos_on, "C:/p/a.jpg", unit_vec(DIM, 0))

    axis = search.neighborhood_from_frame(
        vid, 1.0, {"overall": 1.0}, media="photo")["axes"]["overall"]

    assert (axis["space"], axis["model"]) == ("semantic", PRIMARY_MODEL)
    assert any("這一幀還沒有 DINO 向量" in n for n in axis["notes"])


def test_both_centres_pick_the_same_ruler(videos_on, dino_on):
    """同一個圖庫狀態下,照片中心與幀中心必須落在同一個空間。這是地圖座標系的
    最低要求,也是這根軸唯一不能兩邊各寫一次的原因。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    _dino_frame(videos_on, vid, 1.0)
    image_id = make_image(videos_on, "C:/p/a.jpg", unit_vec(VDIM, 1), model=VKEY)

    photo = search.neighborhood(image_id, {"overall": 1.0})["axes"]["overall"]
    frame = search.neighborhood_from_frame(vid, 1.0,
                                           {"overall": 1.0})["axes"]["overall"]

    assert (photo["space"], photo["model"]) == (frame["space"], frame["model"])


# ---------- HTTP 入口(A-14「後端還欠的兩件」第 1 件) ----------

def test_the_route_puts_a_frame_at_the_centre(api_client, videos_on, dino_on):
    vid = make_video(videos_on, "C:/v/a.mp4")
    other = make_video(videos_on, "C:/v/b.mp4")
    for video_id, ts in ((vid, 1.0), (other, 2.0)):
        _frame(videos_on, video_id, ts)

    r = api_client.get(f"/api/neighborhood/video/{vid}",
                       params={"ts": 1.0, "w_overall": 1.0})

    assert r.status_code == 200
    body = r.json()
    assert (body["source"]["kind"], body["source"]["video_id"],
            body["source"]["ts"]) == ("video", vid, 1.0)
    assert ("video", other) in _keys(body)


def test_a_second_with_no_sampled_frame_is_a_404_not_an_empty_result(
        api_client, videos_on, dino_on):
    """「這個時間點沒有取樣幀」和「這一幀沒有鄰居」是兩件事:前者是走錯地方
    (rep_ts 過期了、影片重抽過樣),後者是走到底了。都回 200 會讓前者長得像
    後者,而地圖要給這兩種情況不同的出口。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)

    missing_ts = api_client.get(f"/api/neighborhood/video/{vid}",
                                params={"ts": 7.5, "w_overall": 1.0})
    missing_video = api_client.get("/api/neighborhood/video/9999",
                                   params={"ts": 1.0, "w_overall": 1.0})

    assert missing_ts.status_code == 404 and missing_video.status_code == 404
    assert "取樣幀" in missing_ts.json()["detail"]


def test_the_route_takes_the_same_weights_and_modes_as_the_photo_one(
        api_client, videos_on, dino_on):
    """同一組查詢參數,同一種回答 —— 地圖上「點一張,它就變成新的中心」不該因為
    點到的是幀而變成另一套契約。這裡用「全部都是約束、沒有方向」當樣本:兩條
    路由都該回同一個狀態碼與同一句話(A-9),而不是一邊 200 一邊 400。"""
    vid = make_video(videos_on, "C:/v/a.mp4")
    _frame(videos_on, vid, 1.0)
    image_id = make_image(videos_on, "C:/p/a.jpg", unit_vec(DIM, 0))
    params = {"w_pose": 1.0, "mode_pose": "lock"}

    photo = api_client.get(f"/api/neighborhood/{image_id}", params=params)
    frame = api_client.get(f"/api/neighborhood/video/{vid}",
                           params={**params, "ts": 1.0})

    assert photo.status_code == frame.status_code == 200
    assert photo.json()["message"] == frame.json()["message"]
    # 兩邊的空回應都不帶 source(既有行為,兩種中心一致),所以這裡只比對
    # 「同一組參數得到同一句話」—— 那正是這條路由存在的意義。
    assert photo.json()["axes"].keys() == frame.json()["axes"].keys()
