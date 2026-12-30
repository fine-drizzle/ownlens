"""AUTO-M2 — auto_organize.py: opt-in per-tag auto-labeling + review queue.
legacy/docs/PLAN-AUTO-ORGANIZE.md §M2."""
from conftest import make_image, make_tag
import pytest

import app.auto_organize as auto_organize
import app.labels as labels


@pytest.fixture(autouse=True)
def ready_gate(monkeypatch):
    # These tests exercise writes/review/undo after model acceptance.
    monkeypatch.setattr(auto_organize.classifiers, "gate_info", lambda tag_id: {
        "gate_status": "ready", "auto_label_allowed": True, "gate_threshold": 0.9})


def test_no_evidence_never_bypasses_untrained_gate(app_db, monkeypatch):
    import numpy as np
    tag_id = make_tag(app_db, "no-evidence")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    image_id = make_image(app_db, "unverified.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, image_id, tag_id, 0.99)
    monkeypatch.setattr(auto_organize.classifiers, "gate_info", lambda tag_id: {
        "gate_status": "untrained", "auto_label_allowed": False, "gate_threshold": None})
    assert auto_organize.scan_tag(tag_id) == {"auto": 0, "queued": 1}
    assert not app_db.query("SELECT 1 FROM labels")


def _set_thresholds(db_mod, tag_id, hi, lo):
    db_mod.execute("UPDATE tags SET auto_hi=?, auto_lo=? WHERE id=?", (hi, lo, tag_id))


def _score(db_mod, image_id, tag_id, score):
    db_mod.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                    (image_id, tag_id, score))


def test_opt_out_tag_is_untouched(app_db):
    tag_id = make_tag(app_db, "a")   # auto_hi/auto_lo left NULL
    img = make_image(app_db, "i.jpg", __import__("numpy").zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.99)

    result = auto_organize.scan_tag(tag_id)

    assert result == {"auto": 0, "queued": 0}
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id)) == []


def test_high_score_becomes_auto_label(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.95)

    result = auto_organize.scan_tag(tag_id)

    assert result == {"auto": 1, "queued": 0}
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == 1
    events = app_db.query(
        "SELECT source FROM label_events WHERE image_id=? AND tag_id=?", (img, tag_id))
    assert events[-1]["source"] == "auto"


def test_mid_score_goes_to_review_queue(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)

    result = auto_organize.scan_tag(tag_id)

    assert result == {"auto": 0, "queued": 1}
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id)) == []
    row = app_db.query(
        "SELECT score FROM review_queue WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert abs(row["score"] - 0.75) < 1e-9


def test_low_score_is_ignored(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.3)

    result = auto_organize.scan_tag(tag_id)

    assert result == {"auto": 0, "queued": 0}


def test_never_overwrites_any_existing_label(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    labels.record(img, tag_id, -1, source="detail")   # hand-labeled negative
    _score(app_db, img, tag_id, 0.99)                 # classifier disagrees strongly

    result = auto_organize.scan_tag(tag_id)

    assert result == {"auto": 0, "queued": 0}
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == -1   # untouched


def test_rescan_prunes_queue_entries_that_got_labeled(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)
    auto_organize.scan_tag(tag_id)
    assert len(app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (img,))) == 1

    labels.record(img, tag_id, 1, source="detail")   # user labels it directly, bypassing review
    auto_organize.scan_tag(tag_id)

    assert app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (img,)) == []


def test_rescan_prunes_entries_whose_score_drifted_out_of_band(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)
    auto_organize.scan_tag(tag_id)
    assert len(app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (img,))) == 1

    app_db.execute("UPDATE scores SET score=0.1 WHERE image_id=? AND tag_id=?", (img, tag_id))
    auto_organize.scan_tag(tag_id)

    assert app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (img,)) == []


def test_decide_approve_writes_positive_review_source(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)
    auto_organize.scan_tag(tag_id)

    auto_organize.decide(img, tag_id, approve=True)

    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == 1
    events = app_db.query(
        "SELECT source FROM label_events WHERE image_id=? AND tag_id=?", (img, tag_id))
    assert events[-1]["source"] == "review"
    assert app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (img,)) == []


def test_decide_reject_writes_negative(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)
    auto_organize.scan_tag(tag_id)

    auto_organize.decide(img, tag_id, approve=False)

    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == -1


def test_skip_removes_without_labeling(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)
    auto_organize.scan_tag(tag_id)

    auto_organize.skip(img, tag_id)

    assert app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (img,)) == []
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id)) == []


def test_clear_auto_reverts_only_still_current_auto_labels(app_db):
    import numpy as np
    tag_id = make_tag(app_db, "a")
    _set_thresholds(app_db, tag_id, 0.9, 0.6)
    img1 = make_image(app_db, "i1.jpg", np.zeros(4, dtype="float32"))
    img2 = make_image(app_db, "i2.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img1, tag_id, 0.95)
    _score(app_db, img2, tag_id, 0.95)
    auto_organize.scan_tag(tag_id)   # both auto-labeled
    labels.record(img2, tag_id, -1, source="detail")   # user overrides one

    n = auto_organize.clear_auto(tag_id)

    assert n == 1
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img1, tag_id)) == []
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img2, tag_id))[0]
    assert row["value"] == -1   # hand override survives


def test_review_queue_items_filters_by_tag(app_db):
    import numpy as np
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    _set_thresholds(app_db, a, 0.9, 0.6)
    _set_thresholds(app_db, b, 0.9, 0.6)
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, a, 0.75)
    _score(app_db, img, b, 0.75)
    auto_organize.scan_tag(a)
    auto_organize.scan_tag(b)

    items_a = auto_organize.review_queue_items(tag_id=a)
    items_all = auto_organize.review_queue_items()

    assert [it["tag_id"] for it in items_a] == [a]
    assert len(items_all) == 2


def test_patch_sets_and_validates_thresholds(app_db, api_client):
    tag_id = api_client.post("/api/tags", json={"name": "a"}).json()["id"]

    r = api_client.patch(f"/api/tags/{tag_id}", json={"auto_hi": 0.9, "auto_lo": 0.6})
    assert r.status_code == 200
    row = app_db.query("SELECT auto_hi, auto_lo FROM tags WHERE id=?", (tag_id,))[0]
    assert row["auto_hi"] == 0.9 and row["auto_lo"] == 0.6

    # lo > hi is rejected
    bad = api_client.patch(f"/api/tags/{tag_id}", json={"auto_hi": 0.5, "auto_lo": 0.8})
    assert bad.status_code == 400

    # only one of the pair provided is rejected (would leave an inconsistent NULL/float mix)
    tag2 = api_client.post("/api/tags", json={"name": "b"}).json()["id"]
    bad2 = api_client.patch(f"/api/tags/{tag2}", json={"auto_hi": 0.9})
    assert bad2.status_code == 400

    r2 = api_client.delete(f"/api/tags/{tag_id}/auto-organize")
    assert r2.status_code == 200
    row2 = app_db.query("SELECT auto_hi, auto_lo FROM tags WHERE id=?", (tag_id,))[0]
    assert row2["auto_hi"] is None and row2["auto_lo"] is None


def test_review_queue_and_decide_api_roundtrip(app_db, api_client):
    import numpy as np
    tag_id = api_client.post("/api/tags", json={"name": "a"}).json()["id"]
    api_client.patch(f"/api/tags/{tag_id}", json={"auto_hi": 0.9, "auto_lo": 0.6})
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.75)
    auto_organize.scan_tag(tag_id)   # call directly -- job execution is async, not test-deterministic

    got = api_client.get(f"/api/review-queue?tag_id={tag_id}").json()
    assert [it["image_id"] for it in got] == [img]

    r = api_client.post("/api/review-queue/decide",
                        json={"image_id": img, "tag_id": tag_id, "approve": True})
    assert r.status_code == 200
    row = app_db.query("SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == 1
    assert api_client.get(f"/api/review-queue?tag_id={tag_id}").json() == []


def test_review_batch_approve_and_reject_are_atomic(app_db, api_client):
    import numpy as np
    tag_id = api_client.post("/api/tags", json={"name": "batch-review"}).json()["id"]
    api_client.patch(f"/api/tags/{tag_id}", json={"auto_hi": 0.9, "auto_lo": 0.6})
    approve = make_image(app_db, "approve.jpg", np.zeros(4, dtype="float32"))
    reject = make_image(app_db, "reject.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, approve, tag_id, 0.8)
    _score(app_db, reject, tag_id, 0.7)
    auto_organize.scan_tag(tag_id)

    r1 = api_client.post("/api/review-queue/batch", json={
        "items": [{"image_id": approve, "tag_id": tag_id}], "action": "approve"})
    r2 = api_client.post("/api/review-queue/batch", json={
        "items": [{"image_id": reject, "tag_id": tag_id}], "action": "reject"})

    assert r1.status_code == 200 and r2.status_code == 200
    values = {r["image_id"]: r["value"] for r in app_db.query(
        "SELECT image_id, value FROM labels WHERE tag_id=?", (tag_id,))}
    assert values == {approve: 1, reject: -1}
    assert app_db.query("SELECT 1 FROM review_queue WHERE tag_id=?", (tag_id,)) == []


def test_review_batch_skip_removes_without_label(app_db, api_client):
    import numpy as np
    tag_id = api_client.post("/api/tags", json={"name": "batch-skip"}).json()["id"]
    api_client.patch(f"/api/tags/{tag_id}", json={"auto_hi": 0.9, "auto_lo": 0.6})
    image_id = make_image(app_db, "skip.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, image_id, tag_id, 0.7)
    auto_organize.scan_tag(tag_id)

    response = api_client.post("/api/review-queue/batch", json={
        "items": [{"image_id": image_id, "tag_id": tag_id}], "action": "skip"})

    assert response.status_code == 200
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=?", (image_id,)) == []
    assert app_db.query("SELECT 1 FROM review_queue WHERE image_id=?", (image_id,)) == []


def test_clear_auto_api_roundtrip(app_db, api_client):
    import numpy as np
    tag_id = api_client.post("/api/tags", json={"name": "a"}).json()["id"]
    api_client.patch(f"/api/tags/{tag_id}", json={"auto_hi": 0.9, "auto_lo": 0.6})
    img = make_image(app_db, "i.jpg", np.zeros(4, dtype="float32"))
    _score(app_db, img, tag_id, 0.95)
    auto_organize.scan_tag(tag_id)

    r = api_client.delete(f"/api/labels/auto?tag_id={tag_id}")
    assert r.status_code == 200 and r.json()["count"] == 1
    assert app_db.query("SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id)) == []


def test_scan_trigger_endpoint_enqueues_job(api_client):
    r = api_client.post("/api/auto-organize/scan")
    assert r.status_code == 200
    assert r.json()["job_id"] is not None

    import app.jobs as jobs
    jobs.run_pending_for_test() if hasattr(jobs, "run_pending_for_test") else None
