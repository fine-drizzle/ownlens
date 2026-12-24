"""抽樣幀以**原生解析度**解碼,以及它唯一真正的代價:記憶體。

在這之前,每一張抽樣幀在任何人看到它之前都先被 ffmpeg 縮到 `frame_max_side`
(512)。那個數字是 2026-07 為了餵 CLIP 訂的 —— 那時 CLIP 是這張幀唯一的消費者,
後來它就靜靜變成了所有人的數字:姿態偵測想要 1024、穿著程度想要 640,兩者都
只拿到 512,於是影片的關鍵點系統性地比照片粗,而穿著程度和照片端的 640 之間
有一個一比一變成距離的偏差(那根軸的距離是絕對差)。照片從來沒有這個問題:
原圖留著,每根軸自己縮。

`-vf scale` 是解碼**之後**才跑的濾鏡,所以拿掉它解碼成本一模一樣。真正多付的是
記憶體:4K 一張 RGB 約 25MB,8K 約 100MB。所以這裡釘兩件事 ——

1. 原生模式真的沒有叫 ffmpeg 縮(否則整件事沒發生,而且沒有人會發現)。
2. 同時活著的幀數有上限,而且是按**像素預算**算的,不是固定的 `seek_batch`。
   一段裡的幀不再先收成一個 list:決定留下就落地。
"""
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app import video
from conftest import unit_vec


def _fake_ffmpeg(monkeypatch):
    """記下命令列,不真的跑 —— 這裡要看的就是那串參數。"""
    seen = []
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(video.subprocess, "run", lambda cmd, **k: (
        seen.append(cmd),
        SimpleNamespace(returncode=0, stdout=b"", stderr=b""))[1])
    return seen


# ---------- 1. 原生就是不縮 ----------

def test_native_decoding_never_asks_ffmpeg_to_scale(monkeypatch):
    seen = _fake_ffmpeg(monkeypatch)

    video._seek_one("a.mp4", 1.0, 1, 0)
    video._seek_many("a.mp4", [1.0, 2.0], 1, 0)

    assert "-vf" not in seen[0]
    assert "scale=" not in " ".join(seen[1])


def test_a_max_side_still_scales_when_someone_asks_for_it(monkeypatch):
    """0 是預設,不是唯一選項:機器吃不消時還是要能一起降級。"""
    seen = _fake_ffmpeg(monkeypatch)

    video._seek_one("a.mp4", 1.0, 1, 512)
    video._seek_many("a.mp4", [1.0, 2.0], 1, 512)

    assert seen[0][seen[0].index("-vf") + 1] == "scale='min(512,iw)':-2"
    assert "scale='min(512,iw)':-2" in " ".join(seen[1])


def test_the_shipped_default_is_native():
    """這個測試存在的理由:預設值改回 512 的話,上面兩個測試仍然全過,而整件
    事沒有發生 —— 沒有人會發現影片幀又被縮回去了。"""
    assert int(video.DEFAULT_CONFIG["frame_max_side"]) == 0


# ---------- 2. 記憶體有上限,而且看畫面大小 ----------

def test_bigger_frames_mean_fewer_of_them_alive_at_once(monkeypatch):
    monkeypatch.setattr(video, "config", lambda: dict(video.DEFAULT_CONFIG))
    ceiling = video._clamped_int("seek_batch", 12, 1, 32)

    assert video._frames_in_flight(640 * 360) == ceiling      # 小畫面:設定值說了算
    assert video._frames_in_flight(None) == ceiling           # 不知道:退回設定值
    assert 1 <= video._frames_in_flight(7680 * 4320) < video._frames_in_flight(3840 * 2160)


# ---------- 3. 一段的幀不再先收成一個 list ----------

def _img(seed: int, size: int = 32) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def test_frames_land_while_the_segment_is_still_being_decoded(app_db, tmp_path,
                                                              monkeypatch):
    """8K 的畫面 → 一次只握一張,所以走訪到第 i 張時前面的都已經在庫裡了。

    這是「拿掉 scale」的代價被綁住的地方:如果哪天有人把 extract_segment 收回
    成 list,這個測試會看到 pulled 一路衝到底而資料庫還是空的。
    """
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"placeholder")
    video_id = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(media), media.stat().st_size, media.stat().st_mtime, 30.0))
    rows_seen = []

    def source(*a, **k):
        for i in range(6):
            rows_seen.append(app_db.query(
                "SELECT COUNT(*) c FROM video_frames WHERE video_id=?",
                (video_id,))[0]["c"])
            yield (float(i), _img(i))

    batch_sizes = []
    monkeypatch.setattr(video, "probe", lambda p: {"width": 7680, "height": 4320,
                                                   "fps": 30.0})
    monkeypatch.setattr(video, "extract_segment", source)
    monkeypatch.setattr(video.models, "embed_images", lambda model, images: (
        batch_sizes.append(len(images)),
        np.vstack([unit_vec(8, i) for i in range(len(images))]))[1])
    monkeypatch.setattr(video.models, "load_with_progress", lambda *a, **k: {})
    # 這裡量的是抽樣的流程,不是姿態偵測 —— 真的跑 ONNX 只會讓測試慢 50 秒。
    from app import pose
    monkeypatch.setattr(pose, "index_video_frame", lambda *a, **k: 0)
    monkeypatch.setattr(video, "config", lambda: {
        **video.DEFAULT_CONFIG, "sampling_strategy": "sparse_seek"})

    video.run_video_index_job(_video_context(1, {"video_id": video_id, "preset": "中", "model": "SigLIP2-B16"}, lambda p: None))

    # 同時活著的幀數是按像素預算算的,不是 seek_batch 的 12 —— 8K 之下遠小於它。
    budget = video._frames_in_flight(7680 * 4320)
    assert max(batch_sizes) == budget < video._clamped_int("seek_batch", 12, 1, 32)
    # 還在走訪來源時,前面的幀就已經落地了 —— 但也不是全部(留著一張 pending)。
    # 兩個方向都要:等於 0 表示又收成 list 了,等於 6 表示 pending 沒有留住。
    assert 0 < rows_seen[-1] < 6
    assert app_db.query("SELECT COUNT(*) c FROM video_frames WHERE video_id=?",
                        (video_id,))[0]["c"] == 6


def _video_context(job_id, payload, progress_cb):
    from types import SimpleNamespace
    return SimpleNamespace(job_id=job_id, payload=payload,
                           report_progress=progress_cb, checkpoint=lambda: None)
