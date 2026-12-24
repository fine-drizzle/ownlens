"""Replay queues resolve live bookmark records and do not own preference data."""
import numpy as np

from app import lucky, models, search, taste_sources, video_bookmarks
from conftest import make_video_frame
from test_video_bookmarks import make_original_video


def _moment_settings():
    return {"collection_ids": [], "tag_ids": [], "ratings_enabled": False,
            "views_enabled": False, "moments_enabled": True}


def _create_list(api_client, name, bookmark_ids):
    response = api_client.post("/api/replay-lists", json={
        "name": name, "bookmark_ids": bookmark_ids,
    })
    assert response.status_code == 200, response.text
    return response.json()


def _seed_feature(db, bookmark_id, vector):
    """The moment's searchable frame (built by moment_sync) is its preference feature."""
    row = db.query("SELECT video_id, ts_ms FROM video_bookmarks WHERE id=?", (bookmark_id,))[0]
    make_video_frame(db, row["video_id"], row["ts_ms"] / 1000.0, vector, model=models.primary_model())
    search.invalidate_video_cache()


def test_post_get_preserves_order_and_resolves_current_bookmark_fields(
        app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    first = video_bookmarks.save(video_id, 3.0, "first")
    second = video_bookmarks.save(video_id, 8.0, "second")
    queue = _create_list(api_client, "Watch later", [second["id"], first["id"]])
    list_id = queue["id"]

    assert queue["bookmark_ids"] == [second["id"], first["id"]]
    assert [item["id"] for item in queue["items"]] == [second["id"], first["id"]]
    assert [item["label"] for item in queue["items"]] == ["second", "first"]
    all_lists = api_client.get("/api/replay-lists")
    assert all_lists.status_code == 200, all_lists.text
    assert all_lists.json()["items"][0]["bookmark_ids"] == [second["id"], first["id"]]

    moved_and_renamed = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{second['id']}",
        json={"label": "renamed second", "ts": 8.25},
    )
    assert moved_and_renamed.status_code == 200, moved_and_renamed.text
    current = api_client.get(f"/api/replay-lists/{list_id}")
    assert current.status_code == 200, current.text
    data = current.json()
    assert data["bookmark_ids"] == [second["id"], first["id"]]
    assert [item["id"] for item in data["items"]] == [second["id"], first["id"]]
    assert data["items"][0]["label"] == "renamed second"
    assert data["items"][0]["anchor_ms"] == 8250
    assert data["items"][1]["label"] == "first"

    revision = data["revision"]
    reordered = api_client.put(f"/api/replay-lists/{list_id}", json={
        "name": "Watch later, edited", "bookmark_ids": [first["id"], second["id"]],
        "revision": revision,
    })
    assert reordered.status_code == 200, reordered.text
    assert reordered.json()["revision"] > revision
    assert reordered.json()["bookmark_ids"] == [first["id"], second["id"]]

    stale_editor = api_client.put(f"/api/replay-lists/{list_id}", json={
        "name": "Stale overwrite", "bookmark_ids": [second["id"]],
        "revision": revision,
    })
    assert stale_editor.status_code == 409, stale_editor.text
    after_conflict = api_client.get(f"/api/replay-lists/{list_id}").json()
    assert after_conflict["name"] == "Watch later, edited"
    assert after_conflict["bookmark_ids"] == [first["id"], second["id"]]


def test_removing_list_membership_keeps_bookmark_and_preference_feature(
        app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    moment = video_bookmarks.save(video_id, 6.0, "favorite moment")
    other = video_bookmarks.save(video_id, 12.0, "archive moment")
    enabled = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{moment['id']}",
        json={"use_for_recommendation": True, "revision": moment["revision"]},
    )
    assert enabled.status_code == 200, enabled.text
    _seed_feature(app_db, moment["id"], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    taste_sources.update_sources(_moment_settings())

    queue = _create_list(api_client, "Selected moments", [moment["id"], other["id"]])
    before_signals, _views = lucky._collect_signals()
    assert [s["bookmark_id"] for s in before_signals if s["kind"] == "moment"] == [moment["id"]]
    before_vectors, _weights, _descriptors = lucky._signal_vectors(
        before_signals, models.primary_model())
    assert len(before_vectors) == 1

    removed_from_queue = api_client.put(f"/api/replay-lists/{queue['id']}", json={
        "name": queue["name"], "bookmark_ids": [other["id"]], "revision": queue["revision"],
    })
    assert removed_from_queue.status_code == 200, removed_from_queue.text
    assert removed_from_queue.json()["bookmark_ids"] == [other["id"]]
    assert app_db.query("SELECT id FROM video_bookmarks WHERE id=?", (moment["id"],))
    assert video_bookmarks.moment_feature(moment["id"]) is not None

    after_signals, _views = lucky._collect_signals()
    assert [s["bookmark_id"] for s in after_signals if s["kind"] == "moment"] == [moment["id"]]
    after_vectors, _weights, _descriptors = lucky._signal_vectors(
        after_signals, models.primary_model())
    assert len(after_vectors) == 1
    np.testing.assert_array_equal(after_vectors[0], before_vectors[0])


def test_missing_source_is_stale_and_deleting_bookmark_cascades_list_id(
        app_db, api_client, tmp_path):
    video_id, source = make_original_video(app_db, tmp_path, duration=30)
    kept = video_bookmarks.save(video_id, 4.0, "still here")
    removed = video_bookmarks.save(video_id, 7.0, "source gone")
    queue = _create_list(api_client, "Needs review", [removed["id"], kept["id"]])
    source.unlink()

    stale_queue = api_client.get(f"/api/replay-lists/{queue['id']}")
    assert stale_queue.status_code == 200, stale_queue.text
    stale_item = next(item for item in stale_queue.json()["items"] if item["id"] == removed["id"])
    assert stale_item["stale"] is True
    assert stale_item["unavailable"] is True
    assert stale_queue.json()["bookmark_ids"] == [removed["id"], kept["id"]]

    deletion = api_client.delete(f"/api/videos/{video_id}/bookmarks/{removed['id']}")
    assert deletion.status_code == 200, deletion.text
    after_delete = api_client.get(f"/api/replay-lists/{queue['id']}")
    assert after_delete.status_code == 200, after_delete.text
    assert after_delete.json()["bookmark_ids"] == [kept["id"]]
    assert [item["id"] for item in after_delete.json()["items"]] == [kept["id"]]
