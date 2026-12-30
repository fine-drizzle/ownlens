"""Explicit video-index rebuild actions preserve the rest of the library."""
from conftest import make_video, make_video_frame, unit_vec


def test_rebuild_all_clears_only_video_derived_data_and_enqueues(api_client, app_db):
    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "old-import.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))

    response = api_client.post("/api/videos/rebuild-all", json={"preset": "中"})

    assert response.status_code == 200
    assert response.json()["enqueued"] == 1
    assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 0
    job = app_db.query("SELECT kind, payload FROM jobs ORDER BY id DESC LIMIT 1")[0]
    assert job["kind"] == "video_index"
    assert '"video_id": 1' in job["payload"]
