import math

import pytest

from app import video_bookmarks
from conftest import make_video, make_video_frame, unit_vec


def make_original_video(db, tmp_path, name="a.mp4", data=b"synthetic original", duration=None):
    source = tmp_path / name
    source.write_bytes(data)
    vid = make_video(db, str(source))
    stat = source.stat()
    db.execute("UPDATE videos SET size=?,mtime=?,duration=? WHERE id=?",
               (stat.st_size, stat.st_mtime, duration, vid))
    return vid, source


def test_independent_moments_survive_resampling_and_album_evidence(app_db, api_client, tmp_path):
    vid, _source = make_original_video(app_db, tmp_path, "moments.mp4", duration=100)
    cid = api_client.post("/api/collections", json={"name": "Original set"}).json()["id"]
    api_client.post(f"/api/collections/{cid}/add", json={
        "videos": [{"video_id": vid, "evidence_ts": 8, "evidence_source": "player"}]})
    for ts in (4.125, 52.750):
        response = api_client.post(f"/api/videos/{vid}/bookmarks", json={"ts": ts})
        assert response.status_code == 200
        assert response.json()["created"]
    make_video_frame(app_db, vid, 10, unit_vec(4, 0))
    app_db.execute("DELETE FROM video_frames WHERE video_id=?", (vid,))
    # A transcode is a derivative; it must not invalidate original moments.
    app_db.execute("UPDATE videos SET play_path='derived.mp4' WHERE id=?", (vid,))
    items = api_client.get(f"/api/videos/{vid}/bookmarks").json()["items"]
    assert [item["ts"] for item in items] == [4.125, 52.750]
    assert not any(item["stale"] for item in items)
    assert app_db.query("SELECT evidence_ts FROM collection_video_items")[0]["evidence_ts"] == 8
    assert not app_db.query("SELECT * FROM frame_labels")


def test_moment_idempotence_name_remove_and_wrong_video(app_db, api_client, tmp_path):
    vid, _source = make_original_video(app_db, tmp_path, "a.mp4")
    other, _other_source = make_original_video(app_db, tmp_path, "b.mp4")
    first = video_bookmarks.save(vid, 2.125, "Name")
    assert video_bookmarks.save(vid, 2.125)["id"] == first["id"]
    assert video_bookmarks.list_bookmarks(vid)["items"][0]["label"] == "Name"
    path = f"/api/videos/{vid}/bookmarks/{first['id']}"
    assert api_client.patch(path, json={"label": "renamed"}).status_code == 200
    assert api_client.delete(f"/api/videos/{other}/bookmarks/{first['id']}").status_code == 404
    assert api_client.delete(path).status_code == 200
    assert not video_bookmarks.list_bookmarks(vid)["items"]


@pytest.mark.parametrize("ts", [-1, math.inf, math.nan, 10.01])
def test_invalid_original_timestamp_rejected(app_db, tmp_path, ts):
    vid, _source = make_original_video(app_db, tmp_path, duration=10)
    with pytest.raises(ValueError):
        video_bookmarks.save(vid, ts)
    assert not app_db.query("SELECT * FROM video_bookmarks")


def test_source_replacement_marks_old_moment_and_preserves_it_without_scan(app_db, tmp_path):
    vid, source = make_original_video(app_db, tmp_path)
    video_bookmarks.save(vid, 5)
    assert not video_bookmarks.list_bookmarks(vid)["items"][0]["stale"]
    source.write_bytes(b"externally replaced original with different size")
    assert video_bookmarks.list_bookmarks(vid)["items"][0]["stale"]
    assert video_bookmarks.save(vid, 5)["created"]
    assert len(video_bookmarks.list_bookmarks(vid)["items"]) == 2


def test_missing_original_keeps_moments_but_marks_them_unavailable(app_db, tmp_path):
    vid, source = make_original_video(app_db, tmp_path)
    video_bookmarks.save(vid, 5)
    source.unlink()

    result = video_bookmarks.list_bookmarks(vid)
    assert result["missing"]
    assert result["items"][0]["stale"]
    assert result["items"][0]["unavailable"]
    with pytest.raises(ValueError, match="unavailable"):
        video_bookmarks.save(vid, 6)
    assert len(app_db.query("SELECT * FROM video_bookmarks WHERE video_id=?", (vid,))) == 1


def test_player_cannot_save_old_position_against_replaced_source(app_db, tmp_path, api_client):
    vid, source = make_original_video(app_db, tmp_path)
    signature = video_bookmarks.list_bookmarks(vid)["source_signature"]
    source.write_bytes(b"changed original after the player opened")
    response = api_client.post(f"/api/videos/{vid}/bookmarks", json={
        "ts": 3, "source_signature": signature})
    assert response.status_code == 400
    assert not app_db.query("SELECT * FROM video_bookmarks")


def test_migration_preserves_membership_and_moments(app_db, tmp_path):
    vid, _source = make_original_video(app_db, tmp_path)
    video_bookmarks.save(vid, 2)
    app_db.execute("DELETE FROM schema_migrations WHERE version>=32")
    app_db.init_db()
    assert len(video_bookmarks.list_bookmarks(vid)["items"]) == 1
    assert app_db.query("SELECT MAX(version) n FROM schema_migrations")[0]["n"] == app_db.CURRENT_SCHEMA_VERSION


def test_moment_nudge_keeps_id_and_name(app_db, api_client, tmp_path):
    vid, _source = make_original_video(app_db, tmp_path, duration=10)
    first = video_bookmarks.save(vid, 2.0, "jump")
    other = video_bookmarks.save(vid, 3.0)
    path = f"/api/videos/{vid}/bookmarks/{first['id']}"
    response = api_client.patch(path, json={"ts": 2.0333})
    assert response.status_code == 200 and response.json()["ts"] == 2.033
    items = video_bookmarks.list_bookmarks(vid)["items"]
    assert [(i["id"], i["ts"], i["label"]) for i in items] == [(first["id"], 2.033, "jump"), (other["id"], 3.0, "")]
    # Label-only updates do not move the moment.
    assert api_client.patch(path, json={"label": "peak"}).status_code == 200
    assert video_bookmarks.list_bookmarks(vid)["items"][0]["ts"] == 2.033
    # Cannot land on another moment, outside the video, or against a replaced original.
    assert api_client.patch(path, json={"ts": 3.0}).status_code == 400
    assert api_client.patch(path, json={"ts": 10.5}).status_code == 400
    assert api_client.patch(path, json={"ts": 2.1, "source_signature": "old"}).status_code == 400
    assert api_client.patch(f"/api/videos/{vid}/bookmarks/999", json={"ts": 1}).status_code == 404


def test_moved_moment_rejected_after_source_replacement(app_db, tmp_path):
    vid, source = make_original_video(app_db, tmp_path)
    first = video_bookmarks.save(vid, 5)
    source.write_bytes(b"externally replaced original with different size")
    with pytest.raises(ValueError, match="changed"):
        video_bookmarks.update(vid, first["id"], ts=5.5)
    video_bookmarks.update(vid, first["id"], label="kept")
    assert video_bookmarks.list_bookmarks(vid)["items"][0]["label"] == "kept"


def test_moment_images_are_exact_cached_and_pruned(app_db, api_client, tmp_path, monkeypatch):
    vid, source = make_original_video(app_db, tmp_path, "clip 片段.mp4", duration=30)
    calls = []

    def fake_extract(path, ts, max_side, quality):
        calls.append((ts, max_side))
        return b"\xff\xd8fake-jpeg"
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", fake_extract)
    moment = video_bookmarks.save(vid, 12.345)

    first = api_client.get(f"/api/videos/{vid}/moment-thumb/12345")
    assert first.status_code == 200 and first.content == b"\xff\xd8fake-jpeg"
    assert api_client.get(f"/api/videos/{vid}/moment-thumb/12345").status_code == 200
    assert len(calls) == 1 and calls[0][0] == 12.345        # exact time, extracted once
    cached = list((app_db.VIDEO_THUMB_DIR / "moments").glob(f"{vid}_12345_*.jpg"))
    assert len(cached) == 1

    # Moving the moment drops the stale exact image; removing drops the rest.
    video_bookmarks.update(vid, moment["id"], ts=12.4)
    assert not cached[0].exists()
    api_client.get(f"/api/videos/{vid}/moment-thumb/12400")
    video_bookmarks.remove(vid, moment["id"])
    assert not list((app_db.VIDEO_THUMB_DIR / "moments").glob(f"{vid}_*.jpg"))

    full = api_client.get(f"/api/videos/{vid}/moment-frame/12400")
    assert full.status_code == 200 and calls[-1] == (12.4, None)
    disposition = full.headers["content-disposition"]
    assert "attachment" in disposition and "00m12s400.jpg" in disposition and "UTF-8''" in disposition

    assert api_client.get(f"/api/videos/{vid}/moment-thumb/31000").status_code == 400
    source.unlink()
    assert api_client.get(f"/api/videos/{vid}/moment-thumb/1000").status_code == 400


def test_library_wide_moment_list(app_db, api_client, tmp_path):
    a, _ = make_original_video(app_db, tmp_path, "beach_100%.mp4", duration=60)
    b, b_source = make_original_video(app_db, tmp_path, "zoo.mp4", duration=60)
    trashed, _ = make_original_video(app_db, tmp_path, "gone.mp4", duration=60)
    video_bookmarks.save(a, 3, "wave")
    video_bookmarks.save(b, 9, "lion")
    video_bookmarks.save(a, 1)
    video_bookmarks.save(trashed, 2, "lost")
    app_db.execute("UPDATE videos SET missing=1 WHERE id=?", (trashed,))

    recent = api_client.get("/api/video-bookmarks").json()
    assert recent["total"] == 4 and [i["ts"] for i in recent["items"]] == [2, 1, 9, 3]
    assert recent["items"][0]["stale"] and recent["items"][0]["unavailable"]
    assert recent["items"][1]["video"] == {"video_id": a, "type": "video", "name": "beach_100%.mp4",
                                           "duration": 60, "width": None, "height": None,
                                           "mtime": recent["items"][1]["video"]["mtime"]}
    by_video = api_client.get("/api/video-bookmarks?sort=video").json()["items"]
    assert [(i["video_id"], i["ts"]) for i in by_video] == [(a, 1), (a, 3), (trashed, 2), (b, 9)]
    assert [i["label"] for i in api_client.get("/api/video-bookmarks?q=lion").json()["items"]] == ["lion"]
    # LIKE wildcards in the query are literal.
    assert api_client.get("/api/video-bookmarks?q=100%25").json()["total"] == 2
    assert api_client.get("/api/video-bookmarks?q=beac_").json()["total"] == 0   # not a wildcard
    b_source.write_bytes(b"replaced")
    assert [i["stale"] for i in api_client.get("/api/video-bookmarks?q=zoo").json()["items"]] == [True]
