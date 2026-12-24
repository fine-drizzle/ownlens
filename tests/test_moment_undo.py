import pytest

from app import replay_lists, video_bookmarks
from test_video_bookmarks import make_original_video


def test_version_36_upgrade_preserves_existing_moments(app_db, tmp_path):
    vid, _, clip, group = setup_clip(app_db, tmp_path)
    app_db.execute("DROP TABLE moment_delete_undo")
    app_db.execute("DELETE FROM schema_migrations WHERE version >= 37")
    app_db.init_db()
    assert app_db.query("SELECT name FROM sqlite_master WHERE name='moment_delete_undo'")
    assert video_bookmarks.list_bookmarks(vid)["items"][1]["id"] == clip["id"]
    assert replay_lists.get(group["id"])["bookmark_ids"] == group["bookmark_ids"]


def setup_clip(app_db, tmp_path):
    vid, source = make_original_video(app_db, tmp_path, duration=10)
    a = video_bookmarks.save(vid, 1, "before")
    b = video_bookmarks.save(vid, 6.5, "clip")
    c = video_bookmarks.save(vid, 9, "after")
    clip = video_bookmarks.update(vid, b["id"], start_ms=5000, end_ms=8500,
                                  use_for_recommendation=True, revision=b["revision"])
    group = replay_lists.save("queue", [a["id"], b["id"], c["id"]])
    return vid, source, clip, group


def test_delete_restore_preserves_choice_and_order(app_db, api_client, tmp_path):
    vid, _, clip, group = setup_clip(app_db, tmp_path)
    token = api_client.delete(f"/api/videos/{vid}/bookmarks/{clip['id']}").json()["undo_token"]
    assert replay_lists.get(group["id"])["bookmark_ids"] == [group["bookmark_ids"][0], group["bookmark_ids"][2]]
    response = api_client.post(f"/api/videos/{vid}/bookmarks/restore", json={"token": token})
    assert response.status_code == 200
    result = response.json()
    for field in ("id", "ts_ms", "label", "created_at", "source_signature", "start_ms", "end_ms", "use_for_recommendation"):
        assert result[field] == clip[field]
    assert result["revision"] > clip["revision"]
    assert replay_lists.get(group["id"])["bookmark_ids"] == group["bookmark_ids"]
    assert api_client.post(f"/api/videos/{vid}/bookmarks/restore", json={"token": token}).status_code == 409


@pytest.mark.parametrize("change", ["source", "list", "replacement", "expired"])
def test_undo_rejects_changed_state_atomically(app_db, api_client, tmp_path, change):
    vid, source, clip, group = setup_clip(app_db, tmp_path)
    token = video_bookmarks.remove(vid, clip["id"])["undo_token"]
    if change == "source":
        source.write_bytes(b"replaced original")
    elif change == "list":
        fresh = replay_lists.get(group["id"])
        replay_lists.save("edited", fresh["bookmark_ids"][::-1], fresh["id"], fresh["revision"])
    elif change == "replacement":
        video_bookmarks.save(vid, clip["ts"], "new choice")
    else:
        app_db.execute("UPDATE moment_delete_undo SET expires_at=0 WHERE token=?", (token,))
    before = [dict(r) for r in app_db.query("SELECT * FROM video_bookmarks ORDER BY id")]
    before_list = replay_lists.get(group["id"])["bookmark_ids"]
    result = api_client.post(f"/api/videos/{vid}/bookmarks/restore", json={"token": token})
    assert result.status_code == 409
    assert [dict(r) for r in app_db.query("SELECT * FROM video_bookmarks ORDER BY id")] == before
    assert replay_lists.get(group["id"])["bookmark_ids"] == before_list
