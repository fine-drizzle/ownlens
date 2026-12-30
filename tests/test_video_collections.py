"""Video membership and frame similarity in the media library."""

import numpy as np
from PIL import Image

from app import models, search, video
from conftest import make_image, make_video, make_video_frame, unit_vec


def test_collection_items_support_images_and_videos(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "混合媒體"}).json()["id"]
    video_id = app_db.execute(
        """INSERT INTO videos(path, missing, play_status, vcodec, acodec)
           VALUES (?,?,?,?,?)""",
        ("C:/media/demo.mp4", 0, "direct", "h264", "aac"),
    )

    response = api_client.post(
        f"/api/collections/{collection_id}/add",
        json={"image_ids": [], "video_ids": [video_id]},
    )
    assert response.status_code == 200
    items = api_client.get(f"/api/collections/{collection_id}/items").json()["items"]
    assert len(items) == 1
    assert items[0]["type"] == "video"
    assert items[0]["video_id"] == video_id
    assert items[0]["vcodec"] == "h264"
    assert items[0]["acodec"] == "aac"

    api_client.post(
        f"/api/collections/{collection_id}/remove",
        json={"image_ids": [], "video_ids": [video_id]},
    )
    assert api_client.get(f"/api/collections/{collection_id}/items").json()["items"] == []


def test_similar_images_from_video_frame(app_db, api_client):
    video_id = make_video(app_db, "C:/media/source.mp4")
    make_video_frame(app_db, video_id, 3.0, unit_vec(8, 0))
    closest = make_image(app_db, "closest.jpg", unit_vec(8, 0))
    make_image(app_db, "other.jpg", unit_vec(8, 1))

    response = api_client.get(f"/api/similar-frame/{video_id}/3000")
    assert response.status_code == 200
    assert response.json()["items"][0]["id"] == closest


def test_video_frame_similarity_filters_photos_videos_and_all(app_db, api_client):
    app_db.set_setting("videos_enabled", "1")
    source_id = make_video(app_db, "C:/media/source.mp4")
    target_id = make_video(app_db, "C:/media/target.mp4")
    decoy_id = make_video(app_db, "C:/media/decoy.mp4")
    make_video_frame(app_db, source_id, 3.0, unit_vec(8, 0))
    make_video_frame(app_db, target_id, 4.0, unit_vec(8, 0))
    make_video_frame(app_db, decoy_id, 5.0, unit_vec(8, 1))
    photo_id = make_image(app_db, "matching-photo.jpg", unit_vec(8, 0))
    search.invalidate_video_cache()

    photos = api_client.get(
        f"/api/similar-frame/{source_id}/3000?media=photo").json()["items"]
    assert photos and all(item["type"] == "image" for item in photos)
    assert photos[0]["id"] == photo_id

    videos = api_client.get(
        f"/api/similar-frame/{source_id}/3000?media=video").json()["items"]
    assert videos and all(item["type"] == "video" for item in videos)
    assert videos[0]["video_id"] == target_id
    assert all(item["video_id"] != source_id for item in videos)

    all_media = api_client.get(
        f"/api/similar-frame/{source_id}/3000?media=all").json()["items"]
    assert {item["type"] for item in all_media} == {"image", "video"}


def test_image_similarity_endpoint_honors_media_filter(app_db, api_client):
    app_db.set_setting("videos_enabled", "1")
    query_id = make_image(app_db, "query.jpg", unit_vec(8, 0))
    match_id = make_image(app_db, "match.jpg", unit_vec(8, 0))
    target_video = make_video(app_db, "C:/media/matching-video.mp4")
    make_video_frame(app_db, target_video, 2.0, unit_vec(8, 0))
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()

    photos = api_client.get(f"/api/similar/{query_id}?media=photo").json()["items"]
    assert photos and all(item["type"] == "image" for item in photos)
    assert photos[0]["id"] == match_id

    videos = api_client.get(f"/api/similar/{query_id}?media=video").json()["items"]
    assert videos and all(item["type"] == "video" for item in videos)
    assert videos[0]["video_id"] == target_video


def test_frame_similarity_empty_media_filter_is_a_valid_empty_result(app_db, api_client):
    app_db.set_setting("videos_enabled", "1")
    source_id = make_video(app_db, "C:/media/only-video.mp4")
    make_video_frame(app_db, source_id, 1.0, unit_vec(8, 0))
    search.invalidate_video_cache()

    response = api_client.get(
        f"/api/similar-frame/{source_id}/1000?media=video")
    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["total"] == 0


def test_live_frame_similarity_embeds_the_exact_requested_frame(
        app_db, api_client, monkeypatch):
    source_id = make_video(app_db, "C:/media/source.mp4")
    closest = make_image(app_db, "closest.jpg", unit_vec(8, 0))
    make_image(app_db, "other.jpg", unit_vec(8, 1))
    seen = {}

    def extract(path, ts, max_side):
        seen.update(path=path, ts=ts, max_side=max_side)
        return Image.new("RGB", (16, 16))

    monkeypatch.setattr(video, "extract_frame_at", extract)
    monkeypatch.setattr(
        models, "embed_images",
        lambda key, images: np.asarray([unit_vec(8, 0)], dtype=np.float32))
    search.invalidate_embedding_cache()

    response = api_client.get(
        f"/api/similar-frame/{source_id}/2750?media=photo&live=true")

    assert response.status_code == 200
    assert response.json()["source"]["live"] is True
    assert response.json()["source"]["ts"] == 2.75
    assert response.json()["items"][0]["id"] == closest
    assert seen["path"] == "C:/media/source.mp4"
    assert seen["ts"] == 2.75
