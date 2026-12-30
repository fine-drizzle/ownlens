"""V3-3 — exclusive groups: a positive label on one tag auto-negatives its
siblings in the same (flagged-exclusive) group_name, without ever
overwriting a hand-made label. legacy/docs/PLAN-LABELING-V3.md §V3-3."""
import json

from conftest import make_image, make_tag, make_video, make_video_frame

import app.labels as labels


def _flag_exclusive(db_mod, group: str) -> None:
    db_mod.set_setting("exclusive_groups", json.dumps([group], ensure_ascii=False))


def test_no_op_when_group_not_flagged_exclusive(app_db):
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?)", (a, b))
    img = make_image(app_db, "x.jpg", __import__("numpy").zeros(4, dtype="float32"))

    touched = labels.apply_exclusive(img, a)

    assert touched == []
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, b)) == []


def test_positive_writes_negative_to_siblings(app_db):
    import numpy as np
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    c = make_tag(app_db, "c")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?,?)", (a, b, c))
    _flag_exclusive(app_db, "衣著")
    img = make_image(app_db, "x.jpg", np.zeros(4, dtype="float32"))

    labels.record(img, a, 1, source="detail")
    touched = labels.apply_exclusive(img, a)

    assert set(touched) == {b, c}
    for sib in (b, c):
        row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, sib))[0]
        assert row["value"] == -1
    events = app_db.query(
        "SELECT source FROM label_events WHERE image_id=? AND tag_id=?", (img, b))
    assert events[-1]["source"] == "exclusive"


def test_never_overwrites_hand_label(app_db):
    import numpy as np
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?)", (a, b))
    _flag_exclusive(app_db, "衣著")
    img = make_image(app_db, "x.jpg", np.zeros(4, dtype="float32"))

    labels.record(img, b, 1, source="detail")   # user hand-labeled b positive first
    labels.record(img, a, 1, source="detail")
    touched = labels.apply_exclusive(img, a)

    assert b not in touched
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, b))[0]
    assert row["value"] == 1   # untouched


def test_refreshes_existing_exclusive_label(app_db):
    """Re-triggering exclusive (e.g. re-labeling a already positive) should
    still be able to (re)write a sibling whose current source is itself
    'exclusive' — it's not a hand label, so it's fair game."""
    import numpy as np
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?)", (a, b))
    _flag_exclusive(app_db, "衣著")
    img = make_image(app_db, "x.jpg", np.zeros(4, dtype="float32"))

    labels.record(img, a, 1, source="detail")
    first = labels.apply_exclusive(img, a)
    second = labels.apply_exclusive(img, a)   # re-trigger, e.g. duplicate call

    assert first == [b] and second == [b]


def test_ordinal_sibling_excluded(app_db):
    import numpy as np
    a = make_tag(app_db, "a")
    ordinal = make_tag(app_db, "程度", kind="ordinal")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?)", (a, ordinal))
    _flag_exclusive(app_db, "衣著")
    img = make_image(app_db, "x.jpg", np.zeros(4, dtype="float32"))

    labels.record(img, a, 1, source="detail")
    touched = labels.apply_exclusive(img, a)

    assert ordinal not in touched


def test_frame_variant_parallels_image_variant(app_db):
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?)", (a, b))
    _flag_exclusive(app_db, "衣著")
    vid = make_video(app_db, "v.mp4")

    labels.frame_record(vid, 1.0, a, 1, source="player")
    touched = labels.apply_exclusive_frame(vid, 1.0, a)

    assert touched == [b]
    row = app_db.query(
        "SELECT value FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?", (vid, 1.0, b))[0]
    assert row["value"] == -1


def test_clear_exclusive_only_removes_exclusive_current_rows(app_db):
    import numpy as np
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    c = make_tag(app_db, "c")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?,?)", (a, b, c))
    _flag_exclusive(app_db, "衣著")
    img1 = make_image(app_db, "x1.jpg", np.zeros(4, dtype="float32"))
    img2 = make_image(app_db, "x2.jpg", np.zeros(4, dtype="float32"))

    labels.record(img1, a, 1, source="detail")
    labels.apply_exclusive(img1, a)          # b,c auto-negative on img1
    labels.record(img2, a, 1, source="detail")
    labels.apply_exclusive(img2, a)          # b,c auto-negative on img2
    labels.record(img2, b, 1, source="detail")   # user then hand-overrides b on img2

    n = labels.clear_exclusive("衣著")

    # img1: b,c were pure exclusive -> both cleared
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img1, b)) == []
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img1, c)) == []
    # img2: b was hand-overridden -> survives; c still pure exclusive -> cleared
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img2, b))[0]
    assert row["value"] == 1
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img2, c)) == []
    assert n == 3   # img1.b, img1.c, img2.c
    # events are never deleted
    assert app_db.query(
        "SELECT COUNT(*) n FROM label_events WHERE tag_id=? AND source='exclusive'", (b,)
    )[0]["n"] >= 1


def test_api_endpoint_wiring_and_settings_roundtrip(app_db, api_client):
    a = api_client.post("/api/tags", json={"name": "a", "group": "衣著"}).json()["id"]
    b = api_client.post("/api/tags", json={"name": "b", "group": "衣著"}).json()["id"]
    import numpy as np
    img = make_image(app_db, "x.jpg", np.zeros(4, dtype="float32"))

    # not exclusive yet -> no side effect
    api_client.post("/api/labels", json={"image_id": img, "tag_id": a, "value": 1})
    assert api_client.get("/api/tags/exclusive-groups").json() == []
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, b)) == []

    r = api_client.post("/api/tags/exclusive-groups", json={"group": "衣著", "exclusive": True})
    assert r.json()["groups"] == ["衣著"]
    assert api_client.get("/api/tags/exclusive-groups").json() == ["衣著"]

    api_client.post("/api/labels", json={"image_id": img, "tag_id": a, "value": 1})
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, b))[0]
    assert row["value"] == -1

    r = api_client.delete("/api/labels/exclusive", params={"group": "衣著"})
    assert r.json()["ok"] is True
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, b)) == []


def test_rename_group_carries_exclusive_flag(app_db, api_client):
    api_client.post("/api/tags", json={"name": "a", "group": "衣著"})
    api_client.post("/api/tags/exclusive-groups", json={"group": "衣著", "exclusive": True})

    api_client.post("/api/tags/rename-group", json={"old": "衣著", "new": "服裝"})

    assert api_client.get("/api/tags/exclusive-groups").json() == ["服裝"]


def test_disbanding_group_drops_exclusive_flag(app_db, api_client):
    api_client.post("/api/tags", json={"name": "a", "group": "衣著"})
    api_client.post("/api/tags/exclusive-groups", json={"group": "衣著", "exclusive": True})

    api_client.post("/api/tags/rename-group", json={"old": "衣著", "new": ""})

    assert api_client.get("/api/tags/exclusive-groups").json() == []
