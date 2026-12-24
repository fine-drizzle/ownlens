"""Browser-first video playback and fallback preparation contracts."""


def _video(db, path, status, *, vcodec=None, acodec=None):
    return db.execute(
        """INSERT INTO videos(path, missing, play_status, vcodec, acodec)
           VALUES (?,0,?,?,?)""",
        (str(path), status, vcodec, acodec),
    )


def test_prepare_playback_transcodes_after_browser_rejects_direct_source(app_db, api_client):
    video_id = _video(app_db, "C:/media/optimistic.mp4", "direct",
                      vcodec="h264", acodec="aac")

    response = api_client.post(f"/api/videos/{video_id}/prepare-playback")

    assert response.status_code == 200
    assert response.json()["kind"] == "video_transcode"
    job = app_db.query("SELECT kind, payload, state FROM jobs WHERE id=?",
                       (response.json()["job_id"],))[0]
    assert job["kind"] == "video_transcode"
    assert f'"video_id": {video_id}' in job["payload"]
    assert job["state"] == "queued"


def test_prepare_playback_keeps_lossless_remux_for_h264_container(app_db, api_client):
    video_id = _video(app_db, "C:/media/source.mkv", "remux",
                      vcodec="h264", acodec="aac")

    response = api_client.post(f"/api/videos/{video_id}/prepare-playback")

    assert response.status_code == 200
    assert response.json()["kind"] == "video_remux"


def test_prepare_playback_rejects_duplicate_active_job(app_db, api_client):
    video_id = _video(app_db, "C:/media/source.wmv", "transcode", vcodec="vc1")
    first = api_client.post(f"/api/videos/{video_id}/prepare-playback")
    second = api_client.post(f"/api/videos/{video_id}/prepare-playback")

    assert first.status_code == 200
    assert second.status_code == 409


def test_original_video_uses_specific_mime_and_range_even_when_server_expected_transcode(
        app_db, api_client, tmp_path):
    media = tmp_path / "legacy.avi"
    media.write_bytes(b"0123456789")
    video_id = _video(app_db, media, "transcode", vcodec="mpeg4", acodec="mp3")

    response = api_client.get(
        f"/api/video-file/{video_id}", headers={"Range": "bytes=2-5"})

    assert response.status_code == 206
    assert response.headers["content-type"].startswith("video/x-msvideo")
    assert response.headers["content-range"] == "bytes 2-5/10"
    assert response.content == b"2345"
