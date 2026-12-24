"""影片幀參與 visual neighborhood,以及「照片/影片/全部」三選一。

守三件事:

1. **候選單位是幀,不是影片。** 收成「一支影片一張卡」是最後一步;融合前先收
   會讓一支影片拿第 10 幀的姿勢配第 900 幀的場景,而那個畫面不存在。
2. **看不見影片的軸不能懲罰影片。** 互動目前只算在照片上;衣著階段 B 已完成,
   場景與穿著程度從 2026-09-09 起也算在抽樣幀上,但補跑可以跑到一半,所以
   「看不看得見」是問資料(search.frame_capable_axes())。看不見是「還沒索引」
   不是「不像」:它既不該把影片壓到照片底下,也不該靠「我沒看到」把影片鎖掉。
3. **media 的三個值與一般瀏覽同義** —— 同一組字、同一個 videos_enabled 開關。
"""
import json

import numpy as np
import pytest

from app import pose, regions, search, visual_model
from tests.conftest import (bone_directions, insert_pose_instance, make_image,
                            make_video, make_video_frame, unit_vec)

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


@pytest.fixture
def videos_on(app_db):
    """影片功能開著 —— 和 search()/search_by_image() 讀的是同一個設定。"""
    app_db.set_setting("videos_enabled", "1")
    return app_db


@pytest.fixture
def dino_off(monkeypatch):
    """DINOv2 關掉:整體軸走 primary CLIP,照片與影片幀本來就都有那個向量。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: None)


@pytest.fixture
def dino_on(monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)


def _photo(db, path, clip_axis, scene_axis=None):
    image_id = make_image(db, path, unit_vec(DIM, clip_axis))
    if scene_axis is not None:
        regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY,
                      unit_vec(VDIM, scene_axis))
    return image_id


def _video_pose(db, video_id, ts, desc, quality=0.8, person_idx=0):
    conf = np.ones(pose.N_BONES, dtype=np.float32)
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    return db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d, orientation, orientation_confidence, "
        "head_facing, head_facing_confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, kp.tobytes(), desc.tobytes(), desc.tobytes(),
         conf.tobytes(), quality, pose.ORIENTATION_UNKNOWN, 0.0,
         pose.FACING_UNKNOWN, 0.0))


def _face(db, image_id, vector, idx=0):
    return db.execute(
        """INSERT INTO faces
           (image_id, face_idx, bbox, landmarks, embedding, det_score, person_id)
           VALUES (?,?,?,?,?,?,NULL)""",
        (image_id, idx, json.dumps([0.1, 0.1, 0.5, 0.5]), None,
         np.asarray(vector, dtype=np.float32).tobytes(), 0.99))


def _video_face(db, video_id, ts, vector, idx=0):
    return db.execute(
        """INSERT INTO video_faces
           (video_id, ts, face_idx, bbox, landmarks, embedding, det_score, person_id)
           VALUES (?,?,?,?,?,?,?,NULL)""",
        (video_id, ts, idx, json.dumps([0.1, 0.1, 0.5, 0.5]), None,
         np.asarray(vector, dtype=np.float32).tobytes(), 0.99))


def _fresh():
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()


def test_a_video_frame_can_win_the_overall_axis(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    _photo(db, "far.jpg", 7)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 12.0, unit_vec(DIM, 0))     # 和查詢同方向
    _fresh()

    out = search.neighborhood(q, {"overall": 1.0})

    top = out["items"][0]
    assert top["type"] == "video" and top["video_id"] == video_id
    assert top["rep_ts"] == 12.0
    assert top["explain"]["frame_ts"] == 12.0
    assert top["explain"]["overall_rank"] == 1


def test_one_card_per_video_and_the_best_frame_represents_it(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 5.0, unit_vec(DIM, 3))
    make_video_frame(db, video_id, 41.0, unit_vec(DIM, 0))     # 比較像的那一幀
    _fresh()

    out = search.neighborhood(q, {"overall": 1.0})

    videos = [it for it in out["items"] if it["type"] == "video"]
    assert len(videos) == 1                       # 兩幀,但只有一張卡
    assert videos[0]["rep_ts"] == 41.0
    assert videos[0]["explain"]["frames"] == 2
    assert videos[0]["segments"]                  # 命中片段和文字搜尋同一套


def test_media_picks_which_kinds_can_appear(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    _photo(db, "other.jpg", 1)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 3.0, unit_vec(DIM, 2))
    _fresh()

    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0}, media="photo")["items"]} == {"image"}
    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0}, media="video")["items"]} == {"video"}
    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0}, media="all")["items"]} == {"image", "video"}
    # 不給 media 時的預設就是「全部」,和一般瀏覽一樣。
    assert {it["type"] for it in
            search.neighborhood(q, {"overall": 1.0})["items"]} == {"image", "video"}


def test_an_unknown_media_value_is_refused(videos_on, dino_off):
    q = _photo(videos_on, "q.jpg", 0)
    _fresh()
    with pytest.raises(ValueError):
        search.neighborhood(q, {"overall": 1.0}, media="gif")


def test_videos_stay_out_while_the_video_feature_is_off(app_db, dino_off):
    """videos_enabled 沒開時,`media=all` 不該偷偷把影片放進來 —— 和 search()
    的規則一致,否則同一個開關在兩個畫面上意思不同。"""
    db = app_db
    q = _photo(db, "q.jpg", 0)
    other = _photo(db, "other.jpg", 1)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 1.0, unit_vec(DIM, 0))   # 比 other 更像
    _fresh()

    out = search.neighborhood(q, {"overall": 1.0}, media="all")

    assert [(it["type"], it["id"]) for it in out["items"]] == [("image", other)]


def test_including_videos_falls_back_to_the_shared_clip_space(videos_on, dino_on):
    """影片幀只有 CLIP 向量。與其把 DINO 餘弦和 CLIP 餘弦硬湊成一個排序,整根
    軸退回兩邊都有的空間 —— 而且要說出來。"""
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
               (q, VKEY, unit_vec(VDIM, 0).tobytes()))
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 4.0, unit_vec(DIM, 0))
    _fresh()

    photo_only = search.neighborhood(q, {"overall": 1.0}, media="photo")
    with_videos = search.neighborhood(q, {"overall": 1.0}, media="all")

    assert photo_only["axes"]["overall"]["space"] == "visual"
    assert with_videos["axes"]["overall"]["space"] == "semantic"
    assert any("CLIP" in note for note in with_videos["notes"])


def test_an_axis_that_cannot_see_frames_does_not_push_videos_down(videos_on, dino_on):
    """決定性的一題。rival 在兩根軸上都有名次(場景第 1、整體第 2),影片只在
    整體上有名次 —— 因為場景軸根本還沒看過影片幀。如果照片的分母也套在影片身上,
    影片就永遠贏不了,「包含影片」會變成一句空話。"""
    db = videos_on
    q = _photo(db, "q.jpg", 0, scene_axis=0)
    rival = _photo(db, "rival.jpg", 1, scene_axis=0)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 9.0, unit_vec(DIM, 0))       # 整體第 1
    _fresh()
    search.invalidate_region_cache()

    out = search.neighborhood(q, {"overall": 0.5, "scene": 0.5})

    top = out["items"][0]
    assert top["type"] == "video" and top["video_id"] == video_id
    assert [it["id"] for it in out["items"] if it["type"] == "image"] == [rival]
    # 而且要照實說明影片是用哪幾根軸排的。
    assert any("場景" in note for note in out["notes"])
    assert top["explain"]["axes_without_frames"] == ["scene"]


def test_the_scene_axis_ranks_a_video_once_its_frames_have_vectors(videos_on,
                                                                   dino_on):
    """補跑跑過之後,場景就不再是「看不見影片」的那一類。

    上一題的反面,而兩題必須同時成立:一根軸看不看得見影片是**資料**的狀態,
    不是寫死的清單。寫死的話,補跑跑完了影片還是進不了場景軸的名次,而使用者
    看到的仍然是那句「這根軸還沒看過影片」——一句已經不再為真的話。
    """
    db = videos_on
    q = _photo(db, "q.jpg", 0, scene_axis=0)
    _photo(db, "elsewhere.jpg", 1, scene_axis=5)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 9.0, unit_vec(DIM, 3))       # 整體上不像
    regions.store_frame(video_id, 9.0, regions.SCENE_SPACE, VKEY, unit_vec(VDIM, 0))
    _fresh()
    search.invalidate_region_cache()

    out = search.neighborhood(q, {"scene": 1.0}, media="all")

    top = out["items"][0]
    assert top["type"] == "video" and top["video_id"] == video_id
    assert top["explain"]["axes_without_frames"] == []


def test_a_lock_on_a_photo_only_axis_only_applies_to_photos(videos_on, dino_on):
    """鎖定看不見的東西 = 用「我沒看到」把整批影片判出局。這與既有的「沒有資料
    的軸不套用約束」是同一條規則,只是這次缺的是影片那一半。"""
    db = videos_on
    q = _photo(db, "q.jpg", 0, scene_axis=0)
    _photo(db, "elsewhere.jpg", 1, scene_axis=5)
    video_id = make_video(db, "movie.mp4")
    make_video_frame(db, video_id, 6.0, unit_vec(DIM, 0))
    _fresh()
    search.invalidate_region_cache()

    out = search.neighborhood(q, {"overall": 1.0, "scene": 1.0},
                              modes={"scene": "lock"})

    assert any(it["type"] == "video" and it["video_id"] == video_id
               for it in out["items"])
    assert any("只套用在照片上" in warning for warning in out["warnings"])


def test_the_pose_axis_ranks_video_frames(videos_on, dino_off):
    db = videos_on
    q = _photo(db, "q.jpg", 0)
    insert_pose_instance(db, q, desc=bone_directions([1, 0]))
    video_id = make_video(db, "movie.mp4")
    _video_pose(db, video_id, 8.0, bone_directions([1, 0]))     # 同一個姿勢
    _video_pose(db, video_id, 30.0, bone_directions([0, 1]))    # 正交
    pose.invalidate_cache()
    _fresh()

    out = search.neighborhood(q, {"pose": 1.0})

    assert [(it["type"], it["video_id"]) for it in out["items"]] == [("video", video_id)]
    assert out["items"][0]["rep_ts"] == 8.0          # 像的那一幀當代表


def test_the_person_axis_ranks_video_faces(videos_on):
    db = videos_on
    db.set_setting("face_enabled", "true")
    q = _photo(db, "q.jpg", 0)
    _face(db, q, [1.0, 0.0, 0.0, 0.0])
    video_id = make_video(db, "movie.mp4")
    _video_face(db, video_id, 3.0, [0.99, 0.01, 0.0, 0.0])
    _fresh()

    out = search.neighborhood(q, {"person": 1.0})

    assert [(it["type"], it["video_id"]) for it in out["items"]] == [("video", video_id)]
    assert out["items"][0]["rep_ts"] == 3.0


def test_the_endpoint_takes_media(api_client, app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    app_db.set_setting("videos_enabled", "1")
    q = _photo(app_db, "q.jpg", 0)
    _photo(app_db, "other.jpg", 1)
    video_id = make_video(app_db, "movie.mp4")
    make_video_frame(app_db, video_id, 2.0, unit_vec(DIM, 2))
    _fresh()

    body = api_client.get(f"/api/neighborhood/{q}?w_overall=1&media=video").json()
    assert [it["video_id"] for it in body["items"]] == [video_id]
    assert body["source"]["media"] == "video"

    assert api_client.get(f"/api/neighborhood/{q}?w_overall=1&media=gif").status_code == 400
