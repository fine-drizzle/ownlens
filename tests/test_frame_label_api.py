"""P1-4 — HTTP-level tests for the new frame-label endpoints
(legacy/docs/PLAN-FRAME-LABELS.md §4). Exercises FastAPI routing/validation/auth
through TestClient; the underlying persistence and training logic is
already covered at the module level by test_frame_labels.py and
test_frame_training.py."""
from PIL import Image

from app import video
from conftest import make_tag, make_video, make_video_frame, unit_vec

DIM = 8


def test_post_frame_label_writes_row(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_a")
    video_id = make_video(app_db, "a.mp4")

    r = api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 1.5, "tag_id": tag_id, "value": 1, "source": "player"})

    assert r.status_code == 200
    assert r.json()["ok"] is True
    row = app_db.query(
        "SELECT value, source FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 1.5, tag_id))[0]
    assert row["value"] == 1 and row["source"] == "player"


def test_post_frame_label_rejects_pose_tag(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_pose", feature_space="pose")
    video_id = make_video(app_db, "b.mp4")

    r = api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 1.0, "tag_id": tag_id, "value": 1, "source": "detail"})

    assert r.status_code == 400


def test_post_frame_label_missing_video_404(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_missing_video")

    r = api_client.post("/api/frame-labels", json={
        "video_id": 999999, "ts": 1.0, "tag_id": tag_id, "value": 1, "source": "detail"})

    assert r.status_code == 404


def test_post_frame_label_rejects_bad_source(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_bad_source")
    video_id = make_video(app_db, "c.mp4")

    r = api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 1.0, "tag_id": tag_id, "value": 1, "source": "hacker"})

    assert r.status_code == 400


def test_post_frame_label_rejects_bad_value(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_bad_value")
    video_id = make_video(app_db, "d.mp4")

    r = api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 1.0, "tag_id": tag_id, "value": 5, "source": "detail"})

    assert r.status_code == 400


def test_batch_frame_label_writes_all(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_batch")
    video_id = make_video(app_db, "e.mp4")

    r = api_client.post("/api/frame-labels/batch", json={
        "items": [{"video_id": video_id, "ts": 1.0}, {"video_id": video_id, "ts": 2.0}],
        "tag_id": tag_id, "value": -1, "source": "group"})

    assert r.status_code == 200
    assert r.json()["count"] == 2
    rows = app_db.query(
        "SELECT ts, value, source FROM frame_labels WHERE video_id=? AND tag_id=? ORDER BY ts",
        (video_id, tag_id))
    assert [dict(x) for x in rows] == [
        {"ts": 1.0, "value": -1, "source": "group"},
        {"ts": 2.0, "value": -1, "source": "group"}]


def test_delete_frame_label_keeps_history(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_delete")
    video_id = make_video(app_db, "f.mp4")
    api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 3.0, "tag_id": tag_id, "value": 1, "source": "detail"})

    r = api_client.delete(f"/api/frame-labels/{video_id}/3000/{tag_id}")

    assert r.status_code == 200
    assert app_db.query(
        "SELECT 1 FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 3.0, tag_id)) == []
    events = app_db.query(
        "SELECT value, action FROM frame_label_events WHERE video_id=? AND ts=? AND tag_id=? "
        "ORDER BY id", (video_id, 3.0, tag_id))
    assert [dict(e) for e in events] == [
        {"value": 1, "action": "set"}, {"value": 0, "action": "clear"}]


def test_delete_frame_label_missing_is_a_noop(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_delete_missing")
    video_id = make_video(app_db, "f2.mp4")

    r = api_client.delete(f"/api/frame-labels/{video_id}/1000/{tag_id}")

    assert r.status_code == 200


def test_label_all_frames_for_video(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_all")
    video_id = make_video(app_db, "g.mp4")
    for i, ts in enumerate([1.0, 2.0, 3.0]):
        make_video_frame(app_db, video_id, ts, unit_vec(DIM, i))

    r = api_client.post(f"/api/videos/{video_id}/label-all", json={"tag_id": tag_id, "value": 1})

    assert r.status_code == 200
    assert r.json()["count"] == 3
    rows = app_db.query(
        "SELECT ts, value, source FROM frame_labels WHERE video_id=? AND tag_id=? ORDER BY ts",
        (video_id, tag_id))
    assert [r2["source"] for r2 in rows] == ["video_all"] * 3
    assert [r2["value"] for r2 in rows] == [1, 1, 1]


def test_get_frame_labels_for_video(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_get")
    video_id = make_video(app_db, "h.mp4")
    api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 1.0, "tag_id": tag_id, "value": 1, "source": "detail"})
    api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 2.0, "tag_id": tag_id, "value": -1, "source": "detail"})

    r = api_client.get(f"/api/videos/{video_id}/frame-labels")

    assert r.status_code == 200
    data = sorted(r.json(), key=lambda x: x["ts"])
    assert [d["value"] for d in data] == [1, -1]


def test_get_video_frames_returns_thumb_url_and_labels(app_db, api_client):
    tag_id = make_tag(app_db, "api_tag_frames")
    video_id = make_video(app_db, "i.mp4")
    for i, ts in enumerate([1.0, 2.0, 3.0]):
        make_video_frame(app_db, video_id, ts, unit_vec(DIM, i))
    api_client.post("/api/frame-labels", json={
        "video_id": video_id, "ts": 2.0, "tag_id": tag_id, "value": 1, "source": "player"})

    r = api_client.get(f"/api/videos/{video_id}/frames")

    assert r.status_code == 200
    data = r.json()
    assert [d["ts"] for d in data] == [1.0, 2.0, 3.0]
    assert data[0]["thumb_url"] == f"/api/video-thumb/{video_id}/1000"
    assert data[1]["labels"] == {str(tag_id): 1}


def test_get_video_frames_around_picks_nearest(app_db, api_client):
    video_id = make_video(app_db, "j.mp4")
    for i, ts in enumerate([0.0, 5.0, 10.0, 15.0, 20.0]):
        make_video_frame(app_db, video_id, ts, unit_vec(DIM, i))

    r = api_client.get(f"/api/videos/{video_id}/frames", params={"around": 9.0, "limit": 2})

    assert r.status_code == 200
    ts_list = [d["ts"] for d in r.json()]
    assert ts_list == [5.0, 10.0]   # two nearest to 9.0, returned in time order


def test_get_video_frames_missing_video_404(app_db, api_client):
    r = api_client.get("/api/videos/999999/frames")
    assert r.status_code == 404


def test_video_thumbnail_repairs_rounded_timestamp_and_missing_cache(
        app_db, api_client, tmp_path, monkeypatch):
    source = tmp_path / "rounded-source.mp4"
    source.write_bytes(b"placeholder")
    video_id = make_video(app_db, str(source))
    make_video_frame(app_db, video_id, 1.234, unit_vec(DIM, 0))
    extracted = []

    def fake_extract(path, ts, max_side):
        extracted.append((path, ts, max_side))
        return Image.new("RGB", (640, 360), (20, 120, 90))

    monkeypatch.setattr(video, "extract_frame_at", fake_extract)

    # Search results from older versions requested 1230ms after rounding the
    # real 1234ms frame.  The endpoint should resolve and rebuild it.
    r = api_client.get(f"/api/video-thumb/{video_id}/1230")

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/jpeg")
    assert r.headers["cache-control"] == "private, no-store"
    assert extracted and extracted[0][1] == 1.234
    assert (app_db.VIDEO_THUMB_DIR / f"{video_id}_1234.jpg").is_file()


def test_video_thumbnail_missing_video_or_frames_is_404(app_db, api_client):
    r = api_client.get("/api/video-thumb/999999/1000")
    assert r.status_code == 404
