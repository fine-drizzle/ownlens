"""Trash bin (app/trash.py): trash -> list -> restore.

Intentionally exercises the real filesystem (tmp_path) instead of mocks: this
module's sole job is moving the user's original files, so whether the file is
actually present at a path is the exact invariant under test. Only ``send2trash``
is stubbed so tests never send files to the host OS recycle bin.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import make_image, unit_vec

import app.trash as trash


@pytest.fixture
def no_system_trash(monkeypatch):
    """Record paths that would be sent to the OS recycle bin and unlink them directly."""
    sent: list[str] = []

    def _fake(path):
        sent.append(str(path))
        Path(path).unlink()

    monkeypatch.setattr(trash.send2trash, "send2trash", _fake)
    return sent


def _photo(app_db, tmp_path, name: str = "a.jpg", axis: int = 0) -> tuple[int, Path]:
    """A photo that exists both on disk and in the database."""
    src = tmp_path / "library" / name
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"jpeg-bytes")
    image_id = make_image(app_db, str(src), unit_vec(4, axis), mtime=1.0)
    return image_id, src


def test_trash_moves_the_file_and_marks_missing(app_db, tmp_path):
    image_id, src = _photo(app_db, tmp_path)

    result = trash.trash_images([image_id])

    assert result == {"trashed": [image_id], "failed": []}
    assert not src.exists()                       # original location is now empty
    rows = app_db.query("SELECT * FROM trash_items")
    assert len(rows) == 1
    stored = app_db.TRASH_DIR / rows[0]["stored_name"]
    assert stored.is_file() and stored.read_bytes() == b"jpeg-bytes"
    assert rows[0]["original_path"] == str(src)
    assert app_db.query("SELECT missing FROM images WHERE id=?", (image_id,))[0]["missing"] == 1


def test_stored_name_keeps_the_original_filename(app_db, tmp_path):
    """If the database fails, the user can still tell which file is which in data/trash/."""
    image_id, src = _photo(app_db, tmp_path, "holiday.jpg")

    trash.trash_images([image_id])

    stored_name = app_db.query("SELECT stored_name FROM trash_items")[0]["stored_name"]
    assert stored_name.endswith("__holiday.jpg")
    assert stored_name != "holiday.jpg"           # uuid prefix prevents name collisions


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
    """Preserve legacy /api/trash behavior: already-gone IDs in a batch are not errors."""
    assert trash.trash_images([9999]) == {"trashed": [], "failed": []}


def test_list_reports_days_left_and_totals(app_db, tmp_path):
    image_id, _ = _photo(app_db, tmp_path)
    trash.trash_images([image_id])

    listing = trash.list_items()

    assert listing["total"] == 1
    assert listing["retention_days"] == trash.RETENTION_DAYS
    assert listing["total_size"] == 100          # size written by conftest.make_image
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
    src.write_bytes(b"a-different-newer-file")     # user later placed a new file here

    result = trash.restore([item_id])

    assert result["restored"] == []
    assert result["failed"][0]["id"] == item_id
    assert "沒有覆蓋" in result["failed"][0]["error"]
    assert src.read_bytes() == b"a-different-newer-file"   # newer file left intact
    # Item remains in trash so the user can resolve the conflict and retry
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
    """If a file in data/trash/ was deleted manually, drop the useless DB row."""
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
    # Expired photos go to the OS recycle bin instead of unlink -- final safety net preserved.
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


# ---------- API contract ----------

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
    """The trash grid requests /api/thumb/{ref_id} after the original file has moved.
    Any cached thumbnail must still be served."""
    import app.indexer as indexer

    image_id, _ = _photo(app_db, tmp_path)
    thumb = indexer.thumb_path(image_id)
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"cached-thumb")

    api_client.post("/api/trash", json={"image_ids": [image_id]})

    r = api_client.get(f"/api/thumb/{image_id}")
    assert r.status_code == 200 and r.content == b"cached-thumb"


def test_thumb_404s_when_there_is_no_cached_thumbnail(api_client, app_db, tmp_path):
    """Return 404 when uncached (UI shows placeholder) instead of failing to regenerate a missing file."""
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


# ---------- Videos ----------
# Videos follow the same flow as photos, so these tests cover the differences:
# querying the videos table, updating videos.missing on restore, exposing
# duration in the listing, and keeping mixed media types distinct.

def _video(app_db, tmp_path, name: str = "clip.mp4", duration: float = 12.5) -> tuple[int, Path]:
    """A video that exists both on disk and in the database."""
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
    """ref_id starts at 1 in both tables, so restore must check kind rather than ref_id alone."""
    image_id, _ = _photo(app_db, tmp_path, "a.jpg")
    video_id, _ = _video(app_db, tmp_path)
    trash.trash_images([image_id])
    trash.trash_videos([video_id])
    video_item = app_db.query("SELECT id FROM trash_items WHERE kind='video'")[0]["id"]

    trash.restore([video_item])

    # Video is restored while the photo remains in trash -- not restored accidentally.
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
    # Database left untouched: a file that failed to move must not appear trashed.
    assert app_db.query("SELECT missing FROM videos WHERE id=?", (video_id,))[0]["missing"] == 0
    assert app_db.query("SELECT COUNT(*) n FROM trash_items")[0]["n"] == 0


def test_trash_api_takes_photos_and_videos_in_one_call(api_client, app_db, tmp_path):
    image_id, image_src = _photo(app_db, tmp_path, "a.jpg")
    video_id, video_src = _video(app_db, tmp_path)

    result = api_client.post("/api/trash", json={
        "image_ids": [image_id], "video_ids": [video_id]}).json()

    # Report IDs separately: merging into one list would make [1] ambiguous between photo and video.
    assert result["trashed"] == [image_id]
    assert result["trashed_videos"] == [video_id]
    assert result["failed"] == []
    assert not image_src.exists() and not video_src.exists()
    assert api_client.get("/api/trash").json()["total"] == 2


def test_trash_api_still_accepts_photos_only(api_client, app_db, tmp_path):
    """Legacy callers send only image_ids and should not break after video support was added."""
    image_id, _ = _photo(app_db, tmp_path, "a.jpg")

    result = api_client.post("/api/trash", json={"image_ids": [image_id]}).json()

    assert result["trashed"] == [image_id]
    assert result["trashed_videos"] == []


def test_video_thumb_still_served_for_a_trashed_video(api_client, app_db, tmp_path):
    """The trash grid loads video covers via /api/video-thumb/{ref_id}/0 while the original
    file sits in data/trash/. Cached sampled frames must still be served, same as photos."""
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
    """Return 404 when uncached. Rebuilding requires the original file, which now lives in
    trash under a different name; return 404 instead of digging it out to decode."""
    from conftest import make_video_frame

    video_id, _ = _video(app_db, tmp_path)
    make_video_frame(app_db, video_id, 3.0, unit_vec(4, 0))
    api_client.post("/api/trash", json={"video_ids": [video_id]})

    assert api_client.get(f"/api/video-thumb/{video_id}/0").status_code == 404


# ---------- Notification undo contract ----------

def test_undo_items_distinguish_photo_and_video_with_the_same_ref_id(
        api_client, app_db, tmp_path):
    """Photos and videos can share ref_id; undo must restore by each row's trash_items.id."""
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
    """Stale notifications must not restore a later deletion if SQLite reuses trash_items.id."""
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
