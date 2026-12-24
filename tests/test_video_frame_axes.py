"""影片抽樣幀跑 DINO:場景/穿著程度/整體三個軸怎麼在抽樣當下被算出來,
以及幀消失時它們怎麼被忘掉(legacy/docs/WORK-2026-09-NEIGHBORHOOD-EXPLORATION.md 待做第 1 項)。

這裡不載任何模型。真正容易靜靜壞掉的是三件事:

1. 幀的身分是 `(video_id, ts)`。同一個瞬間在 CLIP 與 DINO 底下是**兩列**,
   所以任何「數 video_frames 有幾列」的地方都會突然翻倍,其中一處還會對使用者
   說謊(「已有 N 個取樣幀,但屬於其他模型」)。
2. `region_embeddings.ref_id` 沒有外鍵。`video_pose_instances` 每次重掃都會
   砍掉重發 id,忘記清就是每重掃一次多一批永遠取不回來的殘骸。
3. 沒有產生向量是**合法結果**(人物填滿畫面就沒有場景)。用「有沒有向量」當
   進度,那些幀會每次 backfill 都被重算一次。
"""
import json
import pathlib

import numpy as np
import pytest
from PIL import Image

from app import db as db_mod
from app import models as app_models
from app import pose, regions, video, visual_model
from tests.conftest import unit_vec
from tests.test_clothing_axis import _kp
from tests.test_exposure_axis import FIGURE, _figure_image
from tests.test_scene_axis import GEOM

DIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL
BBOX = [0.30, 0.10, 0.70, 0.98]      # 那個畫出來的人大概佔的位置


def _dino(monkeypatch, patches=None):
    """A DINOv2 that answers without existing. `patches` all-ones means every
    surviving cell pools to the same direction, so the scene vector's *content*
    is not what these tests are about — its presence and its space are."""
    grid = GEOM["grid"]
    if patches is None:
        patches = np.ones((1, grid[0], grid[1], DIM), dtype=np.float32)
    monkeypatch.setattr(visual_model, "load_with_progress", lambda *a, **k: None)
    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (
            np.tile(unit_vec(DIM, 3), (len(images), 1)), patches, GEOM))
    # 衣著(階段 B)的兩個編碼器。兩個都失敗時這根軸**不蓋掃描記號**(技術失敗
    # 不是「這一幀沒有衣服可比」),所以不 stub 的話每個幀都會永遠留在待補清單裡。
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda images, key=None: np.tile(unit_vec(DIM, 1),
                                                         (len(images), 1)))
    monkeypatch.setattr(app_models, "embed_images",
                        lambda model, images: np.tile(unit_vec(DIM, 2),
                                                      (len(images), 1)))


def _fake_pose_pass(monkeypatch, bbox=BBOX, kp=None):
    """Stand in for the pose detector: one person, at a known box, with the
    painted figure's joints — so 穿著程度 has something real to measure."""
    keypoints = _kp(**FIGURE) if kp is None else kp

    def index_video_frame(video_id, ts, rgb, progress_cb=None):
        _insert_instance(video_id, ts, keypoints, bbox)
        return 1
    monkeypatch.setattr(pose, "index_video_frame", index_video_frame)


def _insert_instance(video_id, ts, kp, bbox, person_idx=0) -> int:
    empty = np.zeros(pose.N_BONES * 2, dtype=np.float32).tobytes()
    return db_mod.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, bbox, kp2d, "
        "desc2d, desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, json.dumps(list(bbox)),
         np.asarray(kp, dtype=np.float32).tobytes(), empty, empty,
         np.zeros(pose.N_BONES, dtype=np.float32).tobytes(), 0.9))


def _make_video(app_db, tmp_path, name="clip.mp4") -> int:
    media = tmp_path / name
    media.write_bytes(b"placeholder")
    return app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))


def _run_job(app_db, monkeypatch, video_id, frames, preset="中"):
    monkeypatch.setattr(video, "extract_segment", lambda *a, **k: frames)
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: np.vstack(
        [unit_vec(4, i % 4) for i, _ in enumerate(images)]))
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})
    progress: list[dict] = []
    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": preset, "model": "SigLIP2-B16"}, lambda p: progress.append(dict(p))))
    return progress[-1] if progress else {}


# ---------- the sampler's own pass ----------

def test_the_axes_run_on_the_frame_the_sampler_just_decoded(app_db, tmp_path,
                                                            monkeypatch):
    """One decode, every cheap axis. The frame is in memory anyway; the
    alternative is re-reading a thumbnail later at a different resolution."""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)

    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE,
                                    VKEY) is not None
    instance = app_db.query(
        "SELECT id FROM video_pose_instances WHERE video_id=?", (video_id,))[0]["id"]
    assert regions.get_vector(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                              regions.COVER_SPACE, regions.COVER_MODEL) is not None
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=? AND ts=1.0", (video_id,))}
    assert scanned == {regions.AXIS_SCENE, regions.AXIS_EXPOSURE,
                       regions.AXIS_CLOTHING}
    assert regions.get_vector(
        regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
        regions.cloth_space("upper", "color"), regions.COLOR_MODEL) is not None


def test_the_overall_axis_gets_the_same_instant_as_a_second_row(app_db, tmp_path,
                                                                monkeypatch):
    """整體軸不需要新管線:`video_frame_matrix` 早就以 model 當 key,所以 DINO
    的 CLS 就是同一幀的第二列。thumb 與 sharpness 描述的是那個瞬間而不是模型,
    要跟著複製過去,否則排名會以為那一幀沒有縮圖、沒有銳利度。"""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)

    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    rows = {r["model"]: r for r in app_db.query(
        "SELECT model, thumb, sharpness, vector FROM video_frames "
        "WHERE video_id=? AND ts=1.0", (video_id,))}
    assert set(rows) == {"SigLIP2-B16", VKEY}
    assert rows[VKEY]["thumb"] == 1
    assert rows[VKEY]["sharpness"] == pytest.approx(rows["SigLIP2-B16"]["sharpness"])
    assert len(np.frombuffer(rows[VKEY]["vector"], dtype=np.float32)) == DIM


def test_the_second_row_is_not_mistaken_for_another_search_model(app_db, tmp_path,
                                                                 monkeypatch):
    """影片頁的「已有 N 個取樣幀,但屬於其他模型」是給「換了搜尋模型」用的。
    DINO 那一列是衍生資料,算進去每支影片都會跳出一句假話。"""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    listed = [v for v in video.list_videos() if v["id"] == video_id][0]

    assert listed["search_issue"] is None
    assert listed["frame_count"] == 1 and listed["all_frame_count"] == 1


def test_a_visual_model_that_will_not_load_does_not_fail_the_video(app_db, tmp_path,
                                                                   monkeypatch):
    """少了 DINO 使用者少的是幾個軸;少了 primary 才是這支影片沒得搜。而且那些
    幀不能被記成掃過 —— 之後補跑要接得回來。"""
    def boom(*a, **k):
        raise RuntimeError("no weights, no network")
    monkeypatch.setattr(visual_model, "load_with_progress", boom)
    monkeypatch.setattr(visual_model, "embed_images_with_patches", boom)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)

    last = _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())])

    assert app_db.query("SELECT COUNT(*) c FROM video_frames WHERE video_id=?",
                        (video_id,))[0]["c"] == 1
    assert any("DINOv2" in e for e in last["errors"])
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=?", (video_id,))}
    assert regions.AXIS_SCENE not in scanned
    # 穿著程度不載模型,不該跟著一起等
    assert regions.AXIS_EXPOSURE in scanned


# ---------- one frame, directly ----------

def test_exposure_is_measured_with_the_visual_model_off(app_db, tmp_path):
    """穿著程度是純算術,不該等一個下載。"""
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 2.0, _kp(**FIGURE), BBOX)

    stored = regions.index_video_frame_axes(video_id, 2.0, _figure_image(), None)

    assert stored[regions.AXIS_EXPOSURE] == 1
    assert regions.get_vector(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                              regions.COVER_SPACE, regions.COVER_MODEL) is not None
    scanned = {r["axis"] for r in app_db.query(
        "SELECT axis FROM video_axis_scans WHERE video_id=?", (video_id,))}
    assert scanned == {regions.AXIS_EXPOSURE}


def test_a_frame_whose_people_fill_it_is_still_marked_as_looked_at(app_db, tmp_path,
                                                                   monkeypatch):
    """人物填滿畫面 = 這一幀沒有場景,那是答案不是失敗。記成沒掃過的話,每次
    backfill 都會重算它一遍,而覆蓋率永遠停在 100% 以下。"""
    _dino(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _insert_instance(video_id, 2.0, _kp(**FIGURE), [0.0, 0.0, 1.0, 1.0])

    stored = regions.index_video_frame_axes(video_id, 2.0, _figure_image(), VKEY)

    assert stored[regions.AXIS_SCENE] == 0
    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=? AND axis=?",
        (video_id, regions.AXIS_SCENE))[0]["c"] == 1


def test_a_frame_is_addressed_by_its_time_not_by_a_row_id(app_db, tmp_path,
                                                          monkeypatch):
    """`video_frames` 是 INSERT OR REPLACE 寫的,SQLite 的 REPLACE 是刪掉再插,
    rowid 會換新 —— 所以幀層級的向量不能掛在那個 id 上。"""
    _dino(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    db_mod.execute(
        "INSERT INTO video_frames(video_id, ts, model, vector, thumb) VALUES (?,?,?,?,1)",
        (video_id, 2.0, "SigLIP2-B16", unit_vec(4, 0).tobytes()))
    before = app_db.query("SELECT id FROM video_frames WHERE video_id=?",
                          (video_id,))[0]["id"]
    regions.index_video_frame_axes(video_id, 2.0, _figure_image(), VKEY)

    db_mod.execute(
        "INSERT OR REPLACE INTO video_frames(video_id, ts, model, vector, thumb) "
        "VALUES (?,?,?,?,1)", (video_id, 2.0, "SigLIP2-B16", unit_vec(4, 1).tobytes()))
    after = app_db.query(
        "SELECT id FROM video_frames WHERE video_id=? AND model='SigLIP2-B16'",
        (video_id,))[0]["id"]

    assert after != before                      # the premise of the whole design
    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE,
                                    VKEY) is not None


# ---------- forgetting ----------

def test_re_detecting_the_poses_of_a_frame_forgets_their_vectors(app_db, tmp_path,
                                                                 monkeypatch):
    """重掃一幀 = DELETE + INSERT,id 會重發。忘記清,舊 id 上的穿著程度向量
    就再也取不回來,而且每重掃一次累積一次。"""
    video_id = _make_video(app_db, tmp_path)
    old = _insert_instance(video_id, 2.0, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, old, regions.COVER_SPACE,
                  regions.COVER_MODEL, np.ones(regions.COVER_DIM, dtype=np.float32))
    regions.mark_video_frame(video_id, 2.0, regions.AXIS_EXPOSURE)
    monkeypatch.setattr(pose, "detect_image", lambda rgb, progress_cb=None: [])

    pose.index_video_frame(video_id, 2.0, _figure_image())

    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 0
    # 人變了,那一幀的穿著程度就得重算,所以掃描記號也要跟著消失
    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=?",
        (video_id,))[0]["c"] == 0


def test_purging_a_video_forgets_the_axes_derived_from_it(app_db, tmp_path):
    """`video_frame_regions` 從 videos cascade,但人物向量住在
    `region_embeddings`,那裡沒有外鍵 —— 而 purge 留下 videos 那一列。"""
    video_id = _make_video(app_db, tmp_path)
    other = _make_video(app_db, tmp_path, "other.mp4")
    for vid in (video_id, other):
        instance = _insert_instance(vid, 2.0, _kp(**FIGURE), BBOX)
        regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                      regions.COVER_SPACE, regions.COVER_MODEL,
                      np.ones(regions.COVER_DIM, dtype=np.float32))
        regions.store_frame(vid, 2.0, regions.SCENE_SPACE, VKEY,
                            unit_vec(DIM, 0))
        regions.mark_video_frame(vid, 2.0, regions.AXIS_SCENE)

    video.purge_video_derived(video_id)

    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 1      # 另一支沒被波及
    assert regions.get_frame_vector(other, 2.0, regions.SCENE_SPACE, VKEY) is not None

    video.purge_video_derived(None)

    assert regions.get_frame_vector(other, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query("SELECT COUNT(*) c FROM video_axis_scans")[0]["c"] == 0


def test_changing_the_preset_forgets_the_old_frames_axes(app_db, tmp_path,
                                                         monkeypatch):
    """取樣點整組換掉,舊幀的向量沒有一個還對得上時間。"""
    _dino(monkeypatch)
    _fake_pose_pass(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    _run_job(app_db, monkeypatch, video_id, [(1.0, _figure_image())], preset="低")

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE,
                                    VKEY) is not None

    _run_job(app_db, monkeypatch, video_id, [(3.0, _figure_image())], preset="高")

    assert regions.get_frame_vector(video_id, 1.0, regions.SCENE_SPACE, VKEY) is None
    assert regions.get_frame_vector(video_id, 3.0, regions.SCENE_SPACE,
                                    VKEY) is not None
    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE video_id=? AND ts=1.0",
        (video_id,))[0]["c"] == 0


def test_a_file_whose_bytes_changed_forgets_the_axes_of_its_old_frames(
        app_db, tmp_path, monkeypatch):
    """同一個路徑、不同的內容 —— videos 那一列活著,幀全部作廢。"""
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 2.0, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance, regions.COVER_SPACE,
                  regions.COVER_MODEL, np.ones(regions.COVER_DIM, dtype=np.float32))
    regions.store_frame(video_id, 2.0, regions.SCENE_SPACE, VKEY, unit_vec(DIM, 0))
    path = app_db.query("SELECT path FROM videos WHERE id=?", (video_id,))[0]["path"]
    with open(path, "wb") as fh:
        fh.write(b"different bytes entirely")

    video.sync_scanned({path: (None, pathlib.Path(path))},
                       {"videos_seen": 0, "videos_new": 0, "videos_changed": 0,
                        "errors": []}, lambda p: None)

    assert regions.get_frame_vector(video_id, 2.0, regions.SCENE_SPACE, VKEY) is None
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 0


# ---------- 讀取端:這些向量真的被拿來排名 ----------
#
# 寫進去而沒有人讀,和沒有寫是一樣的。這一段守的是「同一個 space 裡照片與幀
# 排同一份名次」,以及「哪幾根軸看得見幀」是問資料問出來的,不是一個常數。

from app import search                                          # noqa: E402
from tests.conftest import make_image, make_video_frame         # noqa: E402
from tests.test_exposure_axis import _cover, _finished, _stored_person  # noqa: E402
from tests.test_scene_axis import DIM as SCENE_DIM              # noqa: E402


def _scene_photo(app_db, path, vector):
    image_id = make_image(app_db, path, unit_vec(512, 0))
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   (db_mod.now(), image_id))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, VKEY, vector)
    regions.mark_indexed(regions.AXIS_SCENE, [image_id])
    return image_id


def _scene_frame(app_db, video_id, ts, vector):
    make_video_frame(app_db, video_id, ts, unit_vec(4, 0))
    regions.store_frame(video_id, ts, regions.SCENE_SPACE, VKEY, vector)


def test_the_scene_axis_ranks_a_frame_beside_the_photos(app_db, tmp_path,
                                                        monkeypatch):
    """照片與幀的場景向量寫在同一個 space,所以是一支查詢向量、一份名次。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    query = _scene_photo(app_db, "q.jpg", unit_vec(SCENE_DIM, 0))
    _scene_photo(app_db, "elsewhere.jpg", unit_vec(SCENE_DIM, 1))
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 4.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_region(
        query, regions.SCENE_SPACE, include_images=True, include_frames=True)

    assert warning is None
    assert scores[("video", video_id, 4.0)] == pytest.approx(1.0)
    assert meta["frame_candidates"] == 1
    # 覆蓋率講的是圖庫建到哪裡,幀不算進去 —— 建置按鈕也是照片的。
    assert meta["vectors"] == 2


def test_without_video_in_the_query_the_frames_stay_out(app_db, tmp_path,
                                                        monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    query = _scene_photo(app_db, "q.jpg", unit_vec(SCENE_DIM, 0))
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 4.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()

    scores, _, meta = search._axis_region(query, regions.SCENE_SPACE,
                                          include_images=True, include_frames=False)

    assert scores == {} and "frame_candidates" not in meta


def test_asking_only_for_video_no_longer_silences_the_scene_axis(app_db, tmp_path,
                                                                 monkeypatch):
    """媒體選「只要影片」時,場景軸以前整根閉嘴(它只看得到照片)。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    query = _scene_photo(app_db, "q.jpg", unit_vec(SCENE_DIM, 0))
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 4.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()

    scores, warning, _ = search._axis_region(query, regions.SCENE_SPACE,
                                             include_images=False, include_frames=True)

    assert list(scores) == [("video", video_id, 4.0)] and warning is None


def test_the_exposure_axis_answers_with_a_frame(app_db, tmp_path):
    """穿著程度收到的是一張抽樣幀,不是一支影片 —— 收到影片就等於讓某一秒的
    穿著替另一秒發言。"""
    query = _stored_person(app_db, "q.png", (0.9, 0.9, 0.9, 0.9))
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 7.5, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover((0.9, 0.9, 0.9, 0.9)))
    _finished(app_db)

    scores, warning, meta = search.exposure_scores(query, include_frames=True)

    assert scores[("video", video_id, 7.5)] == pytest.approx(1.0, abs=1e-6)
    assert meta["frame_candidates"] == 1
    assert warning is None


def test_two_people_in_one_frame_collapse_onto_that_frame(app_db, tmp_path):
    """一幀裡有好幾個人時取最像的那一個,和照片端同一條規則。"""
    query = _stored_person(app_db, "q.png", (0.9, 0.9, 0.9, 0.9))
    video_id = _make_video(app_db, tmp_path)
    for idx, ratios in enumerate([(0.1, 0.1, 0.1, 0.1), (0.9, 0.9, 0.9, 0.9)]):
        instance = _insert_instance(video_id, 7.5, _kp(**FIGURE), BBOX, person_idx=idx)
        regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance,
                      regions.COVER_SPACE, regions.COVER_MODEL, _cover(ratios))
    _finished(app_db)

    scores, _, _ = search.exposure_scores(query, include_frames=True)

    frames = [cand for cand in scores if cand[0] == "video"]
    assert frames == [("video", video_id, 7.5)]
    assert scores[frames[0]] == pytest.approx(1.0, abs=1e-6)


# ---------- 「這根軸看不看得見影片」是資料的問題 ----------

def test_an_axis_with_no_frame_vectors_yet_is_not_claimed_to_see_video(app_db,
                                                                       monkeypatch):
    """補跑還沒跑,場景就還是一根照片軸。宣稱看得見的話,每支影片都會在那根軸
    上缺席,而缺席會被融合的分母當成「不像」。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    search.invalidate_embedding_cache()

    assert search.frame_capable_axes() == search.FRAME_CAPABLE_ALWAYS


def test_an_axis_starts_seeing_video_the_moment_its_vectors_exist(app_db, tmp_path,
                                                                  monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 1.0, unit_vec(SCENE_DIM, 0))
    instance = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)
    regions.store(regions.SCOPE_VIDEO_POSE_INSTANCE, instance, regions.COVER_SPACE,
                  regions.COVER_MODEL, _cover((0.5, 0.5, 0.5, 0.5)))
    search.invalidate_embedding_cache()

    assert set(search.frame_capable_axes()) == set(
        search.FRAME_CAPABLE_ALWAYS) | {"scene", "exposure"}


def test_with_dinov2_off_the_scene_axis_stops_seeing_video_too(app_db, tmp_path,
                                                               monkeypatch):
    """場景向量是 DINO 產的:模型關掉,那根軸整根不能用,照片與幀一起。"""
    video_id = _make_video(app_db, tmp_path)
    _scene_frame(app_db, video_id, 1.0, unit_vec(SCENE_DIM, 0))
    search.invalidate_embedding_cache()
    monkeypatch.setattr(visual_model, "active_key", lambda: None)

    assert "scene" not in search.frame_capable_axes()


# ---------- 整體軸:一份名次只能有一把尺 ----------

def _overall_frames(app_db, video_id, times, dino_for=()):
    for ts in times:
        make_video_frame(app_db, video_id, ts, unit_vec(512, 0))
        if ts in dino_for:
            db_mod.execute(
                "INSERT INTO video_frames(video_id, ts, model, vector, thumb) "
                "VALUES (?,?,?,?,1)",
                (video_id, ts, VKEY, unit_vec(SCENE_DIM, 0).tobytes()))
    search.invalidate_video_cache()


def test_the_overall_axis_uses_dino_once_every_frame_has_one(app_db, tmp_path,
                                                             monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    image_id = make_image(app_db, "q.jpg", unit_vec(512, 0))
    db_mod.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, unit_vec(SCENE_DIM, 0).tobytes()))
    video_id = _make_video(app_db, tmp_path)
    _overall_frames(app_db, video_id, [1.0, 2.0], dino_for=(1.0, 2.0))
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_overall(image_id, include_frames=True)

    assert meta["space"] == "visual" and meta["model"] == VKEY
    assert "notes" not in meta
    assert scores[("video", video_id, 1.0)] == pytest.approx(1.0)


def test_a_half_backfilled_library_falls_back_to_one_shared_space(app_db, tmp_path,
                                                                  monkeypatch):
    """一張幀沒有 DINO 向量時,它不是排在後面,是整個從這根軸消失 —— 那會被讀成
    「這支影片不像」。所以整根軸退回兩邊都有的 CLIP,並把理由說出來。"""
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    image_id = make_image(app_db, "q.jpg", unit_vec(512, 0))
    video_id = _make_video(app_db, tmp_path)
    _overall_frames(app_db, video_id, [1.0, 2.0], dino_for=(1.0,))
    search.invalidate_embedding_cache()

    scores, warning, meta = search._axis_overall(image_id, include_frames=True)

    assert meta["space"] == "semantic"
    assert any("還有 1 張" in note for note in meta["notes"])
    assert set(scores) == {("video", video_id, 1.0), ("video", video_id, 2.0)}


# ---------- 階段 B:衣著(索引端) ----------
#
# 這根軸是七根裡唯一真正在意解析度的:上半身裁切常常只佔畫面一小塊,先縮到 512
# 再裁,等於拿一張放大過的模糊布料去和照片端的清晰布料比。D-10 之後抽樣幀是原生
# 解析度,所以這裡釘的是「裁切真的來自那張原生幀」——而不是某個工作尺寸。

def _clothing_crops(monkeypatch):
    """記下真正交給編碼器的裁切。"""
    seen = []

    def embed(images, key=None):
        seen.extend(images)
        return np.tile(unit_vec(DIM, 1), (len(images), 1))
    monkeypatch.setattr(visual_model, "embed_images", embed)
    monkeypatch.setattr(app_models, "embed_images",
                        lambda model, images: np.tile(unit_vec(DIM, 2),
                                                      (len(images), 1)))
    return seen


def test_the_garment_crops_come_from_the_native_frame(app_db, tmp_path, monkeypatch):
    """同一個人、同一個構圖,只是畫面大小不同 —— 裁切必須跟著一起大。

    先縮再裁的話兩邊會裁出一樣大的東西,而那正是 D-10 之前的行為。
    """
    crops = _clothing_crops(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    sizes = []
    for i, side in enumerate((400, 1600)):
        _insert_instance(video_id, float(i), _kp(**FIGURE), BBOX)
        crops.clear()
        regions.index_video_frame_axes(
            video_id, float(i), _figure_image().resize((side, side)), VKEY,
            axes=(regions.AXIS_CLOTHING,))
        sizes.append(max(c.width for c in crops))

    assert sizes[1] > sizes[0] * 3      # 4 倍畫面,裁切也要 ~4 倍


def test_each_person_gets_six_vectors(app_db, tmp_path, monkeypatch):
    """上/下 × dino/clip/color,和照片端同一組 space。"""
    _clothing_crops(monkeypatch)
    video_id = _make_video(app_db, tmp_path)
    instance = _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)

    regions.index_video_frame_axes(video_id, 1.0, _figure_image(), VKEY,
                                   axes=(regions.AXIS_CLOTHING,))

    spaces = {r["space"] for r in app_db.query(
        "SELECT space FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, instance))}
    assert spaces == {regions.cloth_space(p, f)
                      for p in regions.CLOTH_PARTS for f in regions.CLOTH_FAMILIES}


def test_both_encoders_failing_is_not_an_answer(app_db, tmp_path, monkeypatch):
    """「這一幀沒有衣服可比」要蓋記號,「模型載不起來」不可以 —— 後者下次還要
    再遇到它。只有顏色的向量也不存:那會排出一個只看色相的名次。"""
    def boom(*a, **k):
        raise RuntimeError("no model")
    monkeypatch.setattr(visual_model, "embed_images", boom)
    monkeypatch.setattr(app_models, "embed_images", boom)
    video_id = _make_video(app_db, tmp_path)
    _insert_instance(video_id, 1.0, _kp(**FIGURE), BBOX)

    regions.index_video_frame_axes(video_id, 1.0, _figure_image(), VKEY,
                                   axes=(regions.AXIS_CLOTHING,))

    assert app_db.query(
        "SELECT COUNT(*) c FROM video_axis_scans WHERE axis=?",
        (regions.AXIS_CLOTHING,))[0]["c"] == 0
    assert app_db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE scope=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE,))[0]["c"] == 0


def _video_context(job_id, payload, progress_cb):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, payload=payload,
                           report_progress=progress_cb, checkpoint=lambda: None)
