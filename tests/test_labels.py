"""Image label current state and replayable append-only event history."""
from conftest import make_image, make_tag

import app.labels as labels


def test_record_updates_current_value_and_appends_history(app_db):
    tag_id = make_tag(app_db, "tag_a")
    image_id = make_image(app_db, "a.jpg", [1, 0, 0, 0])

    labels.record(image_id, tag_id, 1, source="detail")

    row = app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id))[0]
    assert row["value"] == 1
    events = app_db.query(
        "SELECT value, source FROM label_events WHERE image_id=? AND tag_id=? ORDER BY id",
        (image_id, tag_id))
    assert [dict(e) for e in events] == [{"value": 1, "source": "detail"}]

    labels.record(image_id, tag_id, -1, source="batch")

    row = app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id))[0]
    assert row["value"] == -1   # current value overwritten
    events = app_db.query(
        "SELECT value FROM label_events WHERE image_id=? AND tag_id=? ORDER BY id",
        (image_id, tag_id))
    assert [e["value"] for e in events] == [1, -1]   # both events preserved


def test_clear_removes_current_value_and_appends_tombstone(app_db):
    tag_id = make_tag(app_db, "tag_b")
    image_id = make_image(app_db, "b.jpg", [0, 1, 0, 0])
    labels.record(image_id, tag_id, 1, source="detail")

    labels.clear(image_id, tag_id)

    assert app_db.query(
        "SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id)) == []
    events = app_db.query(
        "SELECT value, action FROM label_events WHERE image_id=? AND tag_id=? ORDER BY id",
        (image_id, tag_id))
    assert [dict(e) for e in events] == [
        {"value": 1, "action": "set"}, {"value": 0, "action": "clear"}]


def test_batch_record_writes_every_image(app_db):
    tag_id = make_tag(app_db, "tag_c")
    ids = [make_image(app_db, f"c{i}.jpg", [float(i == j) for j in range(4)]) for i in range(3)]

    n = labels.batch_record(ids, tag_id, 1, source="batch")

    assert n == 3
    rows = app_db.query("SELECT image_id, value FROM labels WHERE tag_id=?", (tag_id,))
    assert {r["image_id"]: r["value"] for r in rows} == {i: 1 for i in ids}
