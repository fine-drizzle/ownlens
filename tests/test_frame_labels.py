"""P1-2 — labels.py frame_record/frame_clear/frame_batch_record mirror
record/clear/batch_record exactly, but keyed by (video_id, ts, tag_id)."""
from conftest import make_tag, make_video

import app.labels as labels


def test_frame_record_writes_current_value_and_event(app_db):
    tag_id = make_tag(app_db, "tag_frame_a")
    video_id = make_video(app_db, "v1.mp4")

    labels.frame_record(video_id, 12.5, tag_id, 1, source="player")

    row = app_db.query(
        "SELECT value, source FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 12.5, tag_id))[0]
    assert row["value"] == 1 and row["source"] == "player"
    events = app_db.query(
        "SELECT value, source FROM frame_label_events WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 12.5, tag_id))
    assert [dict(e) for e in events] == [{"value": 1, "source": "player"}]


def test_frame_record_overwrite_updates_current_value_keeps_history(app_db):
    tag_id = make_tag(app_db, "tag_frame_b")
    video_id = make_video(app_db, "v2.mp4")

    labels.frame_record(video_id, 3.0, tag_id, 1, source="detail")
    labels.frame_record(video_id, 3.0, tag_id, -1, source="group")

    row = app_db.query(
        "SELECT value FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 3.0, tag_id))[0]
    assert row["value"] == -1
    events = app_db.query(
        "SELECT value FROM frame_label_events WHERE video_id=? AND ts=? AND tag_id=? ORDER BY id",
        (video_id, 3.0, tag_id))
    assert [e["value"] for e in events] == [1, -1]


def test_frame_clear_removes_current_value_and_appends_tombstone(app_db):
    tag_id = make_tag(app_db, "tag_frame_c")
    video_id = make_video(app_db, "v3.mp4")
    labels.frame_record(video_id, 5.0, tag_id, 1, source="detail")

    labels.frame_clear(video_id, 5.0, tag_id)

    assert app_db.query(
        "SELECT 1 FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 5.0, tag_id)) == []
    events = app_db.query(
        "SELECT value, action FROM frame_label_events WHERE video_id=? AND ts=? AND tag_id=? "
        "ORDER BY id", (video_id, 5.0, tag_id))
    assert [dict(e) for e in events] == [
        {"value": 1, "action": "set"}, {"value": 0, "action": "clear"}]


def test_frame_batch_record_writes_every_item(app_db):
    tag_id = make_tag(app_db, "tag_frame_d")
    video_id = make_video(app_db, "v4.mp4")
    items = [(video_id, 1.0), (video_id, 2.0), (video_id, 3.0)]

    n = labels.frame_batch_record(items, tag_id, 1, source="video_all")

    assert n == 3
    rows = app_db.query(
        "SELECT ts, value, source FROM frame_labels WHERE video_id=? AND tag_id=? ORDER BY ts",
        (video_id, tag_id))
    assert [dict(r) for r in rows] == [
        {"ts": 1.0, "value": 1, "source": "video_all"},
        {"ts": 2.0, "value": 1, "source": "video_all"},
        {"ts": 3.0, "value": 1, "source": "video_all"},
    ]


def test_frame_labels_independent_of_image_labels(app_db):
    """A frame label and an image label must never collide, even for the
    same tag — they live in separate tables with separate primary keys."""
    tag_id = make_tag(app_db, "tag_frame_e")
    video_id = make_video(app_db, "v5.mp4")

    labels.frame_record(video_id, 1.0, tag_id, 1, source="player")

    assert app_db.query("SELECT COUNT(*) c FROM labels")[0]["c"] == 0
    assert app_db.query("SELECT COUNT(*) c FROM label_events")[0]["c"] == 0
