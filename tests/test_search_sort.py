"""/api/search 的純瀏覽排序(sort=taken|added)。

重點不只是「順序對」,還有「回應誠實說出實際用了什麼」:有搜尋條件時排序訊號
一定壓過使用者選的排序,前端要靠回應裡的 "sort" 決定下拉要不要停用,所以那個
欄位錯了比排序本身錯了更難察覺。
"""
import pytest

from conftest import make_image, make_tag, unit_vec

import app.search as search


def _set_times(app_db, image_id, *, taken=None, indexed=None):
    app_db.execute("UPDATE images SET taken_at=?, indexed_at=? WHERE id=?",
                   (taken, indexed, image_id))


def test_default_browse_is_file_time(app_db):
    old = make_image(app_db, "old.jpg", unit_vec(4, 0), mtime=100.0)
    new = make_image(app_db, "new.jpg", unit_vec(4, 1), mtime=200.0)

    result = search.search(media="photo")

    assert [i["id"] for i in result["items"]] == [new, old]
    assert result["sort"] == "file"


def test_sort_by_taken_at(app_db):
    # 檔案時間跟拍攝時間刻意相反,只有真的照 taken_at 排才會通過。
    a = make_image(app_db, "a.jpg", unit_vec(4, 0), mtime=100.0)
    b = make_image(app_db, "b.jpg", unit_vec(4, 1), mtime=200.0)
    _set_times(app_db, a, taken="2024-05-01T10:00:00", indexed="2020-01-01T00:00:00+00:00")
    _set_times(app_db, b, taken="2001-05-01T10:00:00", indexed="2020-01-02T00:00:00+00:00")

    result = search.search(media="photo", sort="taken")

    assert [i["id"] for i in result["items"]] == [a, b]
    assert result["sort"] == "taken"


def test_taken_falls_back_to_mtime_when_exif_is_missing(app_db):
    """沒有 EXIF 的照片(截圖、掃描檔)用檔案時間,不會被沉底。"""
    no_exif_new = make_image(app_db, "shot.png", unit_vec(4, 0), mtime=2_000_000_000.0)
    exif_old = make_image(app_db, "cam.jpg", unit_vec(4, 1), mtime=0.0)
    _set_times(app_db, exif_old, taken="1990-01-01T00:00:00")

    result = search.search(media="photo", sort="taken")

    assert [i["id"] for i in result["items"]] == [no_exif_new, exif_old]


def test_sort_by_added(app_db):
    first = make_image(app_db, "first.jpg", unit_vec(4, 0), mtime=999.0)
    second = make_image(app_db, "second.jpg", unit_vec(4, 1), mtime=1.0)
    _set_times(app_db, first, indexed="2024-01-01T00:00:00+00:00")
    _set_times(app_db, second, indexed="2024-06-01T00:00:00+00:00")

    result = search.search(media="photo", sort="added")

    assert [i["id"] for i in result["items"]] == [second, first]
    assert result["sort"] == "added"


def test_added_falls_back_to_mtime_without_indexed_at(app_db):
    unindexed = make_image(app_db, "u.jpg", unit_vec(4, 0), mtime=5_000_000_000.0,
                           indexed=False)
    indexed = make_image(app_db, "i.jpg", unit_vec(4, 1), mtime=0.0)
    _set_times(app_db, indexed, indexed="1971-01-01T00:00:00+00:00")

    result = search.search(media="photo", sort="added")

    assert [i["id"] for i in result["items"]] == [unindexed, indexed]


def test_sort_is_ignored_when_a_query_ranks_the_results(app_db, monkeypatch):
    import numpy as np

    a = make_image(app_db, "q_a.jpg", unit_vec(4, 0), mtime=1.0)
    b = make_image(app_db, "q_b.jpg", unit_vec(4, 1), mtime=2.0)
    _set_times(app_db, a, taken="2030-01-01T00:00:00")   # 若照 taken 排,a 會在最前
    # b 的向量跟查詢向量對齊 → 相關度應該讓 b 贏
    monkeypatch.setattr(search, "_semantic_scores",
                        lambda model, matrix, q: matrix @ np.array(
                            [0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    result = search.search(q="anything", media="photo", sort="taken")

    assert result["sort"] == "relevance"
    assert [i["id"] for i in result["items"]] == [b, a]


def test_sort_is_ignored_when_a_tag_ranks_the_results(app_db):
    tag_id = make_tag(app_db, "ranker")
    a = make_image(app_db, "t_a.jpg", unit_vec(4, 0), mtime=1.0)
    b = make_image(app_db, "t_b.jpg", unit_vec(4, 1), mtime=2.0)
    for image_id, score in ((a, 0.9), (b, 0.1)):
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                       (image_id, tag_id, score))
    _set_times(app_db, b, taken="2030-01-01T00:00:00")

    result = search.search(media="photo", require=[tag_id], threshold=0.5, sort="taken")

    assert result["sort"] == "relevance"
    assert result["items"][0]["id"] == a


def test_exclude_only_still_counts_as_browsing(app_db):
    """排除只縮小結果集,不參與排序 —— 使用者選的排序仍然應該生效。"""
    tag_id = make_tag(app_db, "excluded")
    a = make_image(app_db, "x_a.jpg", unit_vec(4, 0), mtime=1.0)
    b = make_image(app_db, "x_b.jpg", unit_vec(4, 1), mtime=2.0)
    _set_times(app_db, a, taken="2030-01-01T00:00:00")
    _set_times(app_db, b, taken="1990-01-01T00:00:00")

    result = search.search(media="photo", exclude=[tag_id], sort="taken")

    assert result["sort"] == "taken"
    assert [i["id"] for i in result["items"]] == [a, b]


def test_videos_sort_by_indexed_at_and_fall_back_for_taken(app_db):
    """影片沒有 EXIF,所以 sort="taken" 對影片就是檔案時間;"added" 才有自己的
    欄位可用。兩種媒體混在同一份結果裡,所以刻度必須一致(都是 epoch 秒)。"""
    from conftest import make_video, make_video_frame

    app_db.set_setting("videos_enabled", "1")
    photo = make_image(app_db, "mix.jpg", unit_vec(4, 0), mtime=100.0)
    _set_times(app_db, photo, indexed="2024-01-01T00:00:00+00:00")
    video_id = make_video(app_db, "mix.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 1))
    app_db.execute("UPDATE videos SET mtime=?, indexed_at=? WHERE id=?",
                   (50.0, "2024-06-01T00:00:00+00:00", video_id))

    by_added = search.search(sort="added")
    assert [i.get("id") or i["video_id"] for i in by_added["items"]] == [video_id, photo]

    # taken:影片退回 mtime(50)< 照片 mtime(100),順序反過來
    by_taken = search.search(sort="taken")
    assert [i.get("id") or i["video_id"] for i in by_taken["items"]] == [photo, video_id]


def test_tag_only_search_ranks_videos_by_tag_confidence_not_mtime(app_db, monkeypatch):
    """純標籤搜尋時影片不能用 mtime(epoch 秒)當分數:那把尺比照片的標籤信心(0~1)
    大十個數量級,影片會永遠排在所有照片前面,探索頁每個標籤的第一名都變成同一支影片。"""
    import numpy as np
    from conftest import make_video, make_video_frame

    app_db.set_setting("videos_enabled", "1")
    tag_id = make_tag(app_db, "ranker_v")
    photo = make_image(app_db, "tv.jpg", unit_vec(4, 0), mtime=1.0)
    app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                   (photo, tag_id, 0.9))
    video_id = make_video(app_db, "tv.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 1))
    app_db.execute("UPDATE videos SET mtime=? WHERE id=?", (2_000_000_000.0, video_id))
    monkeypatch.setattr(search, "_video_frame_tag_scores",
                        lambda *a, **k: np.array([0.6]))

    result = search.search(require=[tag_id], threshold=0.5)

    # 照片 id 與影片 id 是兩個獨立的序列,可能同號,所以要連 type 一起比。
    keys = [(i["type"], i.get("id") or i["video_id"]) for i in result["items"]]
    assert keys == [("image", photo), ("video", video_id)]


# ---------- API ----------

def test_api_rejects_an_unknown_sort(api_client, app_db):
    assert api_client.get("/api/search?sort=nonsense").status_code == 400


@pytest.mark.parametrize("value", ["taken", "added"])
def test_api_accepts_the_documented_sorts(api_client, app_db, value):
    body = api_client.get(f"/api/search?sort={value}&media=photo").json()
    assert body["sort"] == value


def test_complete_timeline_is_available_on_first_page_and_can_seek(app_db):
    newest = make_image(app_db, "newest.jpg", unit_vec(4, 0))
    oldest = make_image(app_db, "oldest.jpg", unit_vec(4, 1))
    excluded = make_image(app_db, "outside.png", unit_vec(4, 2))
    _set_times(app_db, newest, taken="2026-10-01T12:00:00")
    _set_times(app_db, oldest, taken="2017-07-01T12:00:00")
    _set_times(app_db, excluded, taken="2010-01-01T12:00:00")
    first = search.search(media="photo", sort="taken", name_like=".jpg", limit=1)
    assert [m["month"] for m in first["timeline"]] == ["2026-10", "2017-7"]
    assert first["next_offset"] == 1
    anchor = first["timeline"][-1]
    last = search.search(media="photo", sort="taken", name_like=".jpg",
                         limit=1, offset=anchor["offset"])
    assert last["items"][0]["id"] == oldest
    assert last["timeline"] == first["timeline"]
    assert last["next_offset"] == last["total"]


def test_timeline_includes_video_month_and_is_absent_for_added(app_db):
    from conftest import make_video, make_video_frame
    from datetime import datetime
    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "older.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 1))
    stamp = datetime(2017, 7, 15, 12).timestamp()
    app_db.execute("UPDATE videos SET mtime=? WHERE id=?", (stamp, video_id))
    assert search.search(sort="taken")["timeline"][0]["month"] == "2017-7"
    assert search.search(sort="added")["timeline"] == []


def test_taken_at_and_mtime_share_local_clock_and_timeline_month(app_db):
    from datetime import datetime
    nov_exif = make_image(app_db, "nov_exif.jpg", unit_vec(4, 0), mtime=10.0)
    dec_mtime = make_image(app_db, "dec_mtime.png", unit_vec(4, 1),
                           mtime=datetime(2025, 12, 1, 1, 0).timestamp())
    dec_exif = make_image(app_db, "dec_exif.jpg", unit_vec(4, 2), mtime=10.0)
    _set_times(app_db, nov_exif, taken="2025-11-30T23:30:00")
    _set_times(app_db, dec_exif, taken="2025-12-01T02:00:00")

    result = search.search(media="photo", sort="taken")

    assert [i["id"] for i in result["items"]] == [dec_exif, dec_mtime, nov_exif]
    assert [m["month"] for m in result["timeline"]] == ["2025-12", "2025-11"]
    assert result["timeline"][1]["offset"] == 2
