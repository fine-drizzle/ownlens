"""回收桶(app/trash.py):丟進去 → 列得到 → 還原得回來。

刻意都走真實檔案系統(tmp_path)而不是 mock:這個模組唯一的職責就是搬動使用者
的原檔,「檔案到底在不在那裡」正是要被保護的性質。唯一被替換掉的是
``send2trash`` —— 測試不該把東西丟進跑測試那台機器的系統資源回收筒。
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import make_image, unit_vec

import app.trash as trash


@pytest.fixture
def no_system_trash(monkeypatch):
    """記錄「本來會被送進系統資源回收筒」的路徑,並直接刪掉檔案。"""
    sent: list[str] = []

    def _fake(path):
        sent.append(str(path))
        Path(path).unlink()

    monkeypatch.setattr(trash.send2trash, "send2trash", _fake)
    return sent


def _photo(app_db, tmp_path, name: str = "a.jpg", axis: int = 0) -> tuple[int, Path]:
    """一張真的存在於磁碟上、也在資料庫裡的照片。"""
    src = tmp_path / "library" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"jpeg-bytes")
    image_id = make_image(app_db, str(src), unit_vec(4, axis), mtime=1.0)
    return image_id, src


def test_trash_moves_the_file_and_marks_missing(app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)

    result = trash.trash_images([image_id])

    assert result == {"trashed": [image_id], "failed": []}
    assert not src.exists()                       # 原位置空了
    rows = app_db.query("SELECT * FROM trash_items")
    assert len(rows) == 1
    stored = app_db.TRASH_DIR / rows[0]["stored_name"]
    assert stored.is_file() and stored.read_bytes() == b"jpeg-bytes"
    assert rows[0]["original_path"] == str(src)
    assert app_db.query("SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 1


def test_stored_name_keeps_the_original_filename(app_db, tmp_path):
    """資料庫掛掉時,使用者還要認得出 data/trash/ 裡的是哪張。"""
    image_id, src = _photo(app_db, tmp_path, "holiday.jpg")

    trash.trash_images([image_id])

    stored_name = app_db.query("SELECT stored_name FROM trash_items")[0]["stored_name"]
    assert stored_name.endswith("__holiday.jpg")
    assert stored_name != "holiday.jpg"           # uuid 前綴避免同名相撞


def test_same_filename_from_two_folders_does_not_collide(app_db, tmp_path):
    a, _ = _photo(app_db, tmp_path / "one", "dup.jpg", axis=0)
    b, _ = _photo(app_db, tmp_path / "two", "dup.jpg", axis=1)

    trash.trash_images([a, b])

    names = {r["stored_name"] for r in app_db.query("SELECT stored_name FROM trash_items")}
    assert len(names) == 2
    assert len(list(app_db.TRASH_DIR.iterdir())) == 2


def test_missing_source_file_is_reported_as_failed(app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)
    src.unlink()

    result = trash.trash_images([image_id])

    assert result["trashed"] == []
    assert [f["id"] for f in result["failed"]] == [image_id]
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 0


def test_failed_trash_db_update_moves_original_back(app_db, tmp_path, monkeypatch):
    image_id, src = _photo(app_db, tmp_path)

    @contextmanager
    def failed_transaction():
        raise RuntimeError("database unavailable")
        yield

    monkeypatch.setattr(trash.db, "transaction", failed_transaction)
    result = trash.trash_images([image_id])

    assert result["trashed"] == []
    assert src.is_file() and src.read_bytes() == b"jpeg-bytes"
    assert list(app_db.TRASH_DIR.iterdir()) == []
    assert app_db.query(
        "SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 0


def test_unknown_image_id_is_skipped_not_failed(app_db, tmp_path):
    """沿用舊 /api/trash 的行為:前端送來的一批 id 裡有已經消失的不算錯誤。"""
    assert trash.trash_images([9999]) == {"trashed": [], "failed": []}


def test_list_reports_days_left_and_totals(app_db, tmp_path):
    image_id, _ = _photo(app_db, tmp_path)
    trash.trash_images([image_id])

    listing = trash.list_items()

    assert listing["total"] == 1
    assert listing["retention_days"] == trash.RETENTION_DAYS
    assert listing["total_size"] == 100          # conftest.make_image 寫的 size
    item = listing["items"][0]
    assert item["kind"] == "image"
    assert item["ref_id"] == image_id
    assert item["name"] == "a.jpg"
    assert item["days_left"] == trash.RETENTION_DAYS


def test_list_is_newest_first(app_db, tmp_path):
    first, _ = _photo(app_db, tmp_path, "first.jpg", axis=0)
    second, _ = _photo(app_db, tmp_path, "second.jpg", axis=1)
    trash.trash_images([first])
    app_db.execute("UPDATE trash_items SET deleted_at=? WHERE ref_id=?",
                   ("2020-01-01T00:00:00+00:00", first))
    trash.trash_images([second])

    assert [i["ref_id"] for i in trash.list_items()["items"]] == [second, first]


def test_restore_puts_the_file_back(app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)
    trash.trash_images([image_id])
    item_id = app_db.query("SELECT id FROM trash_items")[0]["id"]

    result = trash.restore([item_id])

    assert result == {"restored": [item_id], "failed": []}
    assert src.is_file() and src.read_bytes() == b"jpeg-bytes"
    assert app_db.query("SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 0
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 0
    assert list(app_db.TRASH_DIR.iterdir()) == []


def test_failed_restore_db_update_moves_file_back_to_trash(app_db, tmp_path,
                                                            monkeypatch):
    image_id, src = _photo(app_db, tmp_path)
    trash.trash_images([image_id])
    row = app_db.query("SELECT id, stored_name FROM trash_items")[0]
    stored = app_db.TRASH_DIR / row["stored_name"]

    @contextmanager
    def failed_transaction():
        raise RuntimeError("database unavailable")
        yield

    monkeypatch.setattr(trash.db, "transaction", failed_transaction)
    result = trash.restore([row["id"]])

    assert result["restored"] == []
    assert stored.is_file() and not src.exists()
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 1
    assert app_db.query(
        "SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 1


def test_restore_never_overwrites_an_occupied_path(app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)
    trash.trash_images([image_id])
    item_id = app_db.query("SELECT id FROM trash_items")[0]["id"]
    src.write_bytes(b"a-different-newer-file")     # 使用者後來放了新檔

    result = trash.restore([item_id])

    assert result["restored"] == []
    assert result["failed"][0]["id"] == item_id
    assert "沒有覆蓋" in result["failed"][0]["error"]
    assert src.read_bytes() == b"a-different-newer-file"   # 新檔完好
    # 項目還在回收桶裡,使用者可以自己處理衝突後再試一次
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 1
    assert app_db.query("SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 1


def test_restore_fails_when_the_original_folder_is_gone(app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)
    trash.trash_images([image_id])
    item_id = app_db.query("SELECT id FROM trash_items")[0]["id"]
    src.parent.rmdir()

    result = trash.restore([item_id])

    assert result["restored"] == []
    assert "原資料夾" in result["failed"][0]["error"]
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 1


def test_restore_all(app_db, tmp_path):
    a, src_a = _photo(app_db, tmp_path, "a1.jpg", axis=0)
    b, src_b = _photo(app_db, tmp_path, "b1.jpg", axis=1)
    trash.trash_images([a, b])

    result = trash.restore_all()

    assert len(result["restored"]) == 2 and result["failed"] == []
    assert src_a.is_file() and src_b.is_file()


def test_list_drops_rows_whose_file_was_deleted_by_hand(app_db, tmp_path):
    """有人自己去 data/trash/ 把檔案刪了:那一列已經沒有用處,不要一直回它。"""
    image_id, _ = _photo(app_db, tmp_path)
    trash.trash_images([image_id])
    stored_name = app_db.query("SELECT stored_name FROM trash_items")[0]["stored_name"]
    (app_db.TRASH_DIR / stored_name).unlink()

    listing = trash.list_items()

    assert listing["items"] == [] and listing["total"] == 0
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 0


def test_expired_items_are_purged(app_db, tmp_path, no_system_trash):
    fresh, _ = _photo(app_db, tmp_path, "fresh.jpg", axis=0)
    old, _ = _photo(app_db, tmp_path, "old.jpg", axis=1)
    trash.trash_images([fresh, old])
    stale = (datetime.now(timezone.utc)
             - timedelta(days=trash.RETENTION_DAYS + 1)).isoformat()
    app_db.execute("UPDATE trash_items SET deleted_at=? WHERE ref_id=?", (stale, old))

    assert trash.purge_expired() == 1

    remaining = app_db.query("SELECT ref_id FROM trash_items")
    assert [r["ref_id"] for r in remaining] == [fresh]
    # 到期的照片是交給系統資源回收筒,不是直接 unlink —— 最後一道網子還在。
    assert len(no_system_trash) == 1


def test_days_left_never_goes_negative(app_db, tmp_path):
    image_id, _ = _photo(app_db, tmp_path)
    trash.trash_images([image_id])
    stale = (datetime.now(timezone.utc)
             - timedelta(days=trash.RETENTION_DAYS + 5)).isoformat()
    app_db.execute("UPDATE trash_items SET deleted_at=?", (stale,))

    assert trash.list_items()["items"][0]["days_left"] == 0


def test_empty_sends_everything_to_the_system_recycle_bin(app_db, tmp_path,
                                                          no_system_trash):
    a, _ = _photo(app_db, tmp_path, "e1.jpg", axis=0)
    b, _ = _photo(app_db, tmp_path, "e2.jpg", axis=1)
    trash.trash_images([a, b])

    assert trash.empty() == {"removed": 2}

    assert len(no_system_trash) == 2
    assert app_db.query("SELECT COUNT(*) c FROM trash_items")[0]["c"] == 0
    assert list(app_db.TRASH_DIR.iterdir()) == []


def test_trashed_photos_leave_the_search_results(app_db, tmp_path):
    import app.search as search

    image_id, _ = _photo(app_db, tmp_path)
    kept, _ = _photo(app_db, tmp_path, "kept.jpg", axis=1)
    assert len(search.search(media="photo")["items"]) == 2

    trash.trash_images([image_id])

    assert [i["id"] for i in search.search(media="photo")["items"]] == [kept]


# ---------- API 契約 ----------

def test_trash_api_round_trip(api_client, app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)

    posted = api_client.post("/api/trash", json={"image_ids": [image_id]}).json()
    assert posted == {"trashed": [image_id], "trashed_videos": [], "failed": []}

    listing = api_client.get("/api/trash").json()
    assert listing["total"] == 1 and listing["retention_days"] == 30
    item = listing["items"][0]
    assert set(item) == {"id", "kind", "ref_id", "name", "original_path",
                         "size", "duration", "deleted_at", "days_left"}

    restored = api_client.post("/api/trash/restore", json={"ids": [item["id"]]}).json()
    assert restored == {"restored": [item["id"]], "failed": []}
    assert src.is_file()


def test_trash_api_restore_all_and_empty(api_client, app_db, tmp_path, no_system_trash):
    a, src_a = _photo(app_db, tmp_path, "r1.jpg", axis=0)
    b, _ = _photo(app_db, tmp_path, "r2.jpg", axis=1)

    api_client.post("/api/trash", json={"image_ids": [a, b]})
    body = api_client.post("/api/trash/restore-all").json()
    assert len(body["restored"]) == 2 and body["failed"] == []
    assert src_a.is_file()

    api_client.post("/api/trash", json={"image_ids": [a, b]})
    assert api_client.post("/api/trash/empty").json() == {"removed": 2}
    assert api_client.get("/api/trash").json()["total"] == 0


def test_thumb_still_served_for_a_trashed_image(api_client, app_db, tmp_path):
    """前端的回收桶格子打的是 /api/thumb/{ref_id},而那時原檔已經不在原位。
    已經快取的縮圖必須照樣拿得到。"""
    import app.indexer as indexer

    image_id, _ = _photo(app_db, tmp_path)
    thumb = indexer.thumb_path(image_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"cached-thumb")

    api_client.post("/api/trash", json={"image_ids": [image_id]})

    r = api_client.get(f"/api/thumb/{image_id}")
    assert r.status_code == 200 and r.content == b"cached-thumb"


def test_thumb_404s_when_there_is_no_cached_thumbnail(api_client, app_db, tmp_path):
    """沒有快取就 404(前端顯示佔位),不會為了 missing 的圖去重產縮圖而爆掉。"""
    image_id, _ = _photo(app_db, tmp_path)
    api_client.post("/api/trash", json={"image_ids": [image_id]})

    assert api_client.get(f"/api/thumb/{image_id}").status_code == 404


def test_thumb_404s_when_cached_file_is_marked_stale(api_client, app_db, tmp_path):
    import app.artifacts as artifacts
    import app.indexer as indexer

    image_id, _ = _photo(app_db, tmp_path)
    thumb = indexer.thumb_path(image_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"old-pixels")
    artifacts.set_status("image", image_id, "thumbnail", "stale",
                         fingerprint="changed")

    assert api_client.get(f"/api/thumb/{image_id}").status_code == 404


# ---------- 影片 ----------
# 影片跟照片走同一條路徑,所以這裡測的是「差別的地方」:查的是 videos 表、
# 還原改的是 videos.missing、列表要帶得出長度、兩種媒體混在一起也要分得開。

def _video(app_db, tmp_path, name: str = "clip.mp4", duration: float = 12.5) -> tuple[int, Path]:
    """一支真的存在於磁碟上、也在資料庫裡的影片。"""
    src = tmp_path / "library" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"mp4-bytes")
    video_id = app_db.execute(
        "INSERT INTO videos(path, missing, duration) VALUES (?,0,?)", (str(src), duration))
    return video_id, src


def test_trash_moves_the_video_and_marks_it_missing(app_db, tmp_path):
    video_id, src = _video(app_db, tmp_path)
    result = trash.trash_videos([video_id])

    assert result == {"trashed": [video_id], "failed": []}
    assert not src.exists()
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 1
    stored = app_db.query("SELECT kind, stored_name FROM trash_items")[0]
    assert stored["kind"] == "video"
    assert (app_db.TRASH_DIR / stored["stored_name"]).is_file()


def test_restore_puts_the_video_back_and_clears_missing(app_db, tmp_path):
    video_id, src = _video(app_db, tmp_path)
    trash.trash_videos([video_id])
    item_id = app_db.query("SELECT id FROM trash_items")[0]["id"]

    assert trash.restore([item_id]) == {"restored": [item_id], "failed": []}
    assert src.is_file()
    assert src.read_bytes() == b"mp4-bytes"
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 0


def test_restoring_a_video_does_not_touch_an_image_with_the_same_id(app_db, tmp_path):
    """ref_id 在兩張表裡都從 1 開始,所以還原一定要看 kind,不能只看 ref_id。"""
    image_id, _ = _photo(app_db, tmp_path, "a.jpg")
    video_id, _ = _video(app_db, tmp_path)
    trash.trash_images([image_id])
    trash.trash_videos([video_id])
    video_item = app_db.query("SELECT id FROM trash_items WHERE kind='video'")[0]["id"]

    trash.restore([video_item])

    # 影片回來了,照片還在回收桶裡 —— 沒有被順手還原。
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 0
    assert app_db.query("SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 1


def test_list_reports_duration_for_videos_and_none_for_photos(app_db, tmp_path):
    image_id, _ = _photo(app_db, tmp_path, "a.jpg")
    video_id, _ = _video(app_db, tmp_path, duration=90.0)
    trash.trash_images([image_id])
    trash.trash_videos([video_id])

    by_kind = {it["kind"]: it for it in trash.list_items()["items"]}
    assert by_kind["video"]["duration"] == 90.0
    assert by_kind["image"]["duration"] is None


def test_missing_video_file_is_reported_as_failed(app_db, tmp_path):
    video_id, src = _video(app_db, tmp_path)
    src.unlink()

    result = trash.trash_videos([video_id])

    assert result["trashed"] == []
    assert result["failed"][0]["id"] == video_id
    # 資料庫沒有被動到:檔案沒搬成功就不該說它在回收桶裡。
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 0
    assert app_db.query("SELECT COUNT(*) n FROM trash_items")[0]["n"] == 0


def test_trash_api_takes_photos_and_videos_in_one_call(api_client, app_db, tmp_path):
    image_id, image_src = _photo(app_db, tmp_path, "a.jpg")
    video_id, video_src = _video(app_db, tmp_path)

    result = api_client.post("/api/trash", json={
        "image_ids": [image_id], "video_ids": [video_id]}).json()

    # 兩種 id 分開回報:合成一個陣列的話,收到 [1] 的人分不出是照片還是影片。
    assert result["trashed"] == [image_id]
    assert result["trashed_videos"] == [video_id]
    assert result["failed"] == []
    assert not image_src.exists() and not video_src.exists()
    assert api_client.get("/api/trash").json()["total"] == 2


def test_trash_api_still_accepts_photos_only(api_client, app_db, tmp_path):
    """舊的呼叫端只送 image_ids,不該因為多了影片就得改。"""
    image_id, _ = _photo(app_db, tmp_path, "a.jpg")

    result = api_client.post("/api/trash", json={"image_ids": [image_id]}).json()

    assert result["trashed"] == [image_id]
    assert result["trashed_videos"] == []


def test_video_thumb_still_served_for_a_trashed_video(api_client, app_db, tmp_path):
    """回收桶格子的影片封面打的是 /api/video-thumb/{ref_id}/0,而那時原檔已經
    在 data/trash/ 裡。已經快取的取樣幀必須照樣拿得到 —— 跟照片同一個道理。"""
    from conftest import make_video_frame

    video_id, _ = _video(app_db, tmp_path)
    make_video_frame(app_db, video_id, 3.0, unit_vec(4, 0))
    cached = app_db.VIDEO_THUMB_DIR / f"{video_id}_3000.jpg"
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"cached-frame")

    api_client.post("/api/trash", json={"video_ids": [video_id]})

    r = api_client.get(f"/api/video-thumb/{video_id}/0")
    assert r.status_code == 200 and r.content == b"cached-frame"


def test_video_thumb_404s_rather_than_rebuilding_from_the_trash(api_client, app_db, tmp_path):
    """沒有快取就 404。重建需要原檔,而原檔現在在回收桶裡用另一個名字躺著 ——
    這裡要 404,不是去把它挖出來解碼。"""
    from conftest import make_video_frame

    video_id, _ = _video(app_db, tmp_path)
    make_video_frame(app_db, video_id, 3.0, unit_vec(4, 0))
    api_client.post("/api/trash", json={"video_ids": [video_id]})

    assert api_client.get(f"/api/video-thumb/{video_id}/0").status_code == 404


# ---------- 通知「復原」契約 ----------

def test_undo_items_distinguish_photo_and_video_with_the_same_ref_id(
        api_client, app_db, tmp_path):
    """照片與影片的 ref_id 可相同；通知必須用各自的 trash_items.id 還原。"""
    image_id, image_src = _photo(app_db, tmp_path, "same-id.jpg")
    video_id, video_src = _video(app_db, tmp_path, "same-id.mp4")
    assert image_id == video_id

    result = api_client.post("/api/trash", json={
        "image_ids": [image_id],
        "video_ids": [video_id],
        "include_undo": True,
    }).json()

    assert result["trashed"] == [image_id]
    assert result["trashed_videos"] == [video_id]
    assert result["failed"] == []
    assert len(result["undo_items"]) == 2
    assert len({item["id"] for item in result["undo_items"]}) == 2
    by_kind = {item["kind"]: item for item in api_client.get("/api/trash").json()["items"]}
    assert {(item["id"], item["stored_name"]) for item in result["undo_items"]} == {
        (item["id"], app_db.query(
            "SELECT stored_name FROM trash_items WHERE id=?", (item["id"],))[0]["stored_name"])
        for item in by_kind.values()
    }

    photo_item = by_kind["image"]
    photo_name = app_db.query(
        "SELECT stored_name FROM trash_items WHERE id=?", (photo_item["id"],))[0]["stored_name"]
    restored = api_client.post("/api/trash/restore", json={
        "ids": [photo_item["id"]],
        "expected_names": {photo_item["id"]: photo_name},
    }).json()
    assert restored == {"restored": [photo_item["id"]], "failed": []}
    assert image_src.is_file() and not video_src.exists()
    assert app_db.query("SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 0
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 1

    video_item = by_kind["video"]
    video_name = app_db.query(
        "SELECT stored_name FROM trash_items WHERE id=?", (video_item["id"],))[0]["stored_name"]
    restored = api_client.post("/api/trash/restore", json={
        "ids": [video_item["id"]],
        "expected_names": {video_item["id"]: video_name},
    }).json()
    assert restored == {"restored": [video_item["id"]], "failed": []}
    assert video_src.is_file()


def test_expired_undo_cannot_restore_a_new_item_that_reused_its_id(
        api_client, app_db, tmp_path, no_system_trash):
    """舊通知不能因 SQLite 重用 trash_items.id 而把後來刪除的檔案救回來。"""
    old_id, _ = _photo(app_db, tmp_path, "expired.jpg")
    old = api_client.post("/api/trash", json={
        "image_ids": [old_id], "include_undo": True}).json()["undo_items"][0]
    stale = (datetime.now(timezone.utc)
             - timedelta(days=trash.RETENTION_DAYS + 1)).isoformat()
    app_db.execute("UPDATE trash_items SET deleted_at=? WHERE id=?", (stale, old["id"]))
    assert trash.purge_expired() == 1

    new_id, new_src = _photo(app_db, tmp_path, "new-delete.jpg", axis=1)
    new = api_client.post("/api/trash", json={
        "image_ids": [new_id], "include_undo": True}).json()["undo_items"][0]
    assert new["id"] == old["id"], "fixture should exercise SQLite row-id reuse"
    assert new["stored_name"] != old["stored_name"]

    stale_restore = api_client.post("/api/trash/restore", json={
        "ids": [old["id"]],
        "expected_names": {old["id"]: old["stored_name"]},
    }).json()
    assert stale_restore["restored"] == []
    assert stale_restore["failed"] == [{
        "id": old["id"], "error": "回收桶裡沒有這個項目", "retryable": False}]
    assert not new_src.exists()
    assert app_db.query("SELECT missing FROM images WHERE id=?", (new_id,))[0]["missing"] == 1

    cleanup = api_client.post("/api/trash/restore", json={
        "ids": [new["id"]],
        "expected_names": {new["id"]: new["stored_name"]},
    }).json()
    assert cleanup == {"restored": [new["id"]], "failed": []}
    assert new_src.is_file()


def test_expected_names_restore_is_partial_and_leaves_the_mismatch_in_trash(
        api_client, app_db, tmp_path):
    first_id, first_src = _photo(app_db, tmp_path, "partial-1.jpg")
    second_id, second_src = _photo(app_db, tmp_path, "partial-2.jpg", axis=1)
    undo = api_client.post("/api/trash", json={
        "image_ids": [first_id, second_id], "include_undo": True}).json()["undo_items"]

    result = api_client.post("/api/trash/restore", json={
        "ids": [item["id"] for item in undo],
        "expected_names": {
            undo[0]["id"]: undo[0]["stored_name"],
            undo[1]["id"]: "stale-notification-name.jpg",
        },
    }).json()

    assert result["restored"] == [undo[0]["id"]]
    assert result["failed"] == [{
        "id": undo[1]["id"], "error": "回收桶裡沒有這個項目", "retryable": False}]
    assert first_src.is_file() and not second_src.exists()
    assert app_db.query("SELECT missing FROM images WHERE id=?", (first_id,))[0]["missing"] == 0
    assert app_db.query("SELECT missing FROM images WHERE id=?", (second_id,))[0]["missing"] == 1

    cleanup = api_client.post("/api/trash/restore", json={
        "ids": [undo[1]["id"]],
        "expected_names": {undo[1]["id"]: undo[1]["stored_name"]},
    }).json()
    assert cleanup == {"restored": [undo[1]["id"]], "failed": []}
    assert second_src.is_file()
