"""New-image suggestions (app/auto_organize.py, new-image suggestions section).

Covers start_watching_new_images, suggest_new_images/suggest_all_new_images,
pending_new_image_count, suggestion_items/suggestion_count,
decide_suggestions/skip_suggestions, the /api/tag-suggestions* endpoints, and
the classifiers.train()/indexer hooks that call into this module.
"""
import numpy as np
import pytest

from conftest import make_image, make_tag, unit_vec

import app.auto_organize as auto_organize
import app.classifiers as classifiers
import app.jobs as jobs
import app.labels as labels

ZERO = np.zeros(4, dtype="float32")


def _score(db_mod, image_id, tag_id, score):
    db_mod.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                    (image_id, tag_id, score))


def _set_gate(monkeypatch, threshold, status="ready"):
    monkeypatch.setattr(
        auto_organize.classifiers, "gate_info",
        lambda tag_id: {"gate_status": status, "gate_threshold": threshold})


def _no_gate(monkeypatch):
    monkeypatch.setattr(
        auto_organize.classifiers, "gate_info",
        lambda tag_id: {"gate_status": "untrained", "gate_threshold": None})


# ---------- start_watching_new_images ----------

def test_start_watching_sets_watermark_to_current_max_id(app_db):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "i1.jpg", ZERO)
    img2 = make_image(app_db, "i2.jpg", ZERO)

    auto_organize.start_watching_new_images(tag_id)

    row = app_db.query(
        "SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?", (tag_id,))[0]
    assert row["after_image_id"] == img2


def test_start_watching_is_idempotent(app_db):
    tag_id = make_tag(app_db, "a")
    img1 = make_image(app_db, "i1.jpg", ZERO)
    auto_organize.start_watching_new_images(tag_id)
    make_image(app_db, "i2.jpg", ZERO)   # arrives after watching started

    auto_organize.start_watching_new_images(tag_id)   # must not reset the watermark

    row = app_db.query(
        "SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?", (tag_id,))[0]
    assert row["after_image_id"] == img1


def test_create_tag_initializes_suggestion_watermark(app_db, api_client):
    make_image(app_db, "i1.jpg", ZERO)
    img2 = make_image(app_db, "i2.jpg", ZERO)

    r = api_client.post("/api/tags", json={"name": "旗袍"})
    assert r.status_code == 200
    tag_id = r.json()["id"]

    row = app_db.query(
        "SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?", (tag_id,))[0]
    assert row["after_image_id"] == img2   # the library at creation time is not "new"


# ---------- suggest_new_images: new vs. pre-existing, threshold, filters ----------

def test_pre_existing_images_never_suggested(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    img = make_image(app_db, "pre.jpg", ZERO)
    started = auto_organize.suggest_new_images(tag_id)
    assert started == {"suggested": 0, "status": "started"}

    _set_gate(monkeypatch, 0.5)
    _score(app_db, img, tag_id, 0.99)

    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 0, "status": "evaluated", "evaluated": 0}
    assert auto_organize.suggestion_count(tag_id) == 0


def test_new_image_above_threshold_is_suggested(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)   # started, watermark = pre's id
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, new_img, tag_id, 0.9)

    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 1, "status": "evaluated", "evaluated": 1}
    row = app_db.query(
        "SELECT score FROM tag_suggestions WHERE image_id=? AND tag_id=?",
        (new_img, tag_id))[0]
    assert abs(row["score"] - 0.9) < 1e-9


def test_new_image_below_threshold_is_not_suggested(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, new_img, tag_id, 0.3)

    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 0, "status": "evaluated", "evaluated": 1}
    assert auto_organize.suggestion_count(tag_id) == 0


def test_labeled_new_image_is_not_suggested(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, new_img, tag_id, 0.9)
    labels.record(new_img, tag_id, 1, source="detail")   # labeled through another path first

    result = auto_organize.suggest_new_images(tag_id)

    assert result["suggested"] == 0
    assert auto_organize.suggestion_count(tag_id) == 0


def test_not_indexed_new_image_is_not_suggested(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO, indexed=False)
    _score(app_db, new_img, tag_id, 0.99)

    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 0, "status": "evaluated", "evaluated": 0}
    assert auto_organize.suggestion_count(tag_id) == 0


def test_missing_new_image_is_not_suggested(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO)
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (new_img,))
    _score(app_db, new_img, tag_id, 0.99)

    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 0, "status": "evaluated", "evaluated": 0}
    assert auto_organize.suggestion_count(tag_id) == 0


# ---------- no usable gate: defer, then catch up once a gate appears ----------

def test_no_gate_defers_and_watermark_does_not_advance(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    before = app_db.query(
        "SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?", (tag_id,))[0][
        "after_image_id"]

    _no_gate(monkeypatch)
    new_img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, new_img, tag_id, 0.9)

    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 0, "status": "waiting_for_gate"}
    after = app_db.query(
        "SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?", (tag_id,))[0][
        "after_image_id"]
    assert after == before   # unchanged -- new_img must still be evaluated later
    assert auto_organize.pending_new_image_count(tag_id) == 1


def test_gate_appearing_later_evaluates_accumulated_images(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)

    _no_gate(monkeypatch)
    img1 = make_image(app_db, "n1.jpg", ZERO)
    _score(app_db, img1, tag_id, 0.9)
    auto_organize.suggest_new_images(tag_id)   # waiting_for_gate
    img2 = make_image(app_db, "n2.jpg", ZERO)
    _score(app_db, img2, tag_id, 0.95)

    _set_gate(monkeypatch, 0.5)
    result = auto_organize.suggest_new_images(tag_id)

    assert result == {"suggested": 2, "status": "evaluated", "evaluated": 2}
    assert auto_organize.suggestion_count(tag_id) == 2


# ---------- watermark advances; skip is permanent ----------

def test_watermark_advances_after_evaluation(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, new_img, tag_id, 0.9)

    auto_organize.suggest_new_images(tag_id)

    row = app_db.query(
        "SELECT after_image_id FROM tag_suggestion_state WHERE tag_id=?", (tag_id,))[0]
    assert row["after_image_id"] == new_img


def test_skip_does_not_come_back_on_rerun(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    new_img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, new_img, tag_id, 0.9)
    auto_organize.suggest_new_images(tag_id)
    assert auto_organize.suggestion_count(tag_id) == 1

    n = auto_organize.skip_suggestions([(new_img, tag_id)])
    assert n == 1
    assert auto_organize.suggestion_count(tag_id) == 0

    result = auto_organize.suggest_new_images(tag_id)

    assert result["suggested"] == 0
    assert auto_organize.suggestion_count(tag_id) == 0
    assert app_db.query(
        "SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (new_img, tag_id)) == []


# ---------- refresh from scores: prune below threshold, update stored score ----------

def test_rescore_prunes_below_threshold_and_updates_stored_score(app_db, monkeypatch):
    tag_id = make_tag(app_db, "a")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    img_a = make_image(app_db, "a.jpg", ZERO)
    img_b = make_image(app_db, "b.jpg", ZERO)
    _score(app_db, img_a, tag_id, 0.9)
    _score(app_db, img_b, tag_id, 0.8)
    auto_organize.suggest_new_images(tag_id)
    assert auto_organize.suggestion_count(tag_id) == 2

    # simulate a retrain: img_a's score drifts below threshold, img_b's rises.
    app_db.execute("UPDATE scores SET score=0.2 WHERE image_id=? AND tag_id=?",
                    (img_a, tag_id))
    app_db.execute("UPDATE scores SET score=0.95 WHERE image_id=? AND tag_id=?",
                    (img_b, tag_id))

    auto_organize.suggest_new_images(tag_id)

    assert app_db.query("SELECT 1 FROM tag_suggestions WHERE image_id=?", (img_a,)) == []
    row_b = app_db.query(
        "SELECT score FROM tag_suggestions WHERE image_id=?", (img_b,))[0]
    assert abs(row_b["score"] - 0.95) < 1e-9


# ---------- unsupported tag shapes ----------

def test_pose_tag_is_unsupported(app_db):
    tag_id = make_tag(app_db, "pose-tag", feature_space="pose")
    result = auto_organize.suggest_new_images(tag_id)
    assert result == {"suggested": 0, "status": "unsupported"}


def test_ordinal_tag_is_unsupported(app_db):
    tag_id = make_tag(app_db, "ordinal-tag", kind="ordinal")
    result = auto_organize.suggest_new_images(tag_id)
    assert result == {"suggested": 0, "status": "unsupported"}


# ---------- suggestion_items / suggestion_count ----------

def test_suggestion_items_filters_by_tag_and_hides_labeled_elsewhere(app_db, monkeypatch):
    tag_a = make_tag(app_db, "a")
    tag_b = make_tag(app_db, "b")
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_a)
    auto_organize.suggest_new_images(tag_b)
    _set_gate(monkeypatch, 0.5)
    img1 = make_image(app_db, "img1.jpg", ZERO)
    img2 = make_image(app_db, "img2.jpg", ZERO)
    _score(app_db, img1, tag_a, 0.9)
    _score(app_db, img2, tag_b, 0.9)
    auto_organize.suggest_new_images(tag_a)
    auto_organize.suggest_new_images(tag_b)

    items_a = auto_organize.suggestion_items(tag_id=tag_a)
    assert [it["image_id"] for it in items_a] == [img1]
    assert items_a[0]["tag_name"] == "a"
    assert items_a[0]["name"] == "img1.jpg"

    items_all = auto_organize.suggestion_items()
    assert len(items_all) == 2
    assert auto_organize.suggestion_count(tag_a) == 1
    assert auto_organize.suggestion_count(tag_b) == 1

    # img2 gets labeled through a completely different path (e.g. detail page);
    # suggestion_items/suggestion_count must not surface it any more even
    # though the tag_suggestions row itself hasn't been deleted yet.
    labels.record(img2, tag_b, 1, source="detail")

    assert auto_organize.suggestion_items(tag_id=tag_b) == []
    assert auto_organize.suggestion_count(tag_b) == 0


# ---------- API: batch approve/reject/skip ----------

def test_api_batch_approve_writes_label_and_clears_review_queue(app_db, api_client, monkeypatch):
    tag_id = api_client.post("/api/tags", json={"name": "approve-me"}).json()["id"]
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, img, tag_id, 0.9)
    auto_organize.suggest_new_images(tag_id)
    # a stray review_queue row for the same pair must also be cleared on decide
    app_db.execute(
        "INSERT INTO review_queue(image_id, tag_id, score, created_at) VALUES (?,?,?,?)",
        (img, tag_id, 0.9, app_db.now()))

    r = api_client.post("/api/tag-suggestions/batch", json={
        "items": [{"image_id": img, "tag_id": tag_id}], "action": "approve"})

    assert r.status_code == 200 and r.json()["count"] == 1
    row = app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == 1
    events = app_db.query(
        "SELECT source FROM label_events WHERE image_id=? AND tag_id=?", (img, tag_id))
    assert events[-1]["source"] == "suggestion"
    assert app_db.query(
        "SELECT 1 FROM tag_suggestions WHERE image_id=? AND tag_id=?", (img, tag_id)) == []
    assert app_db.query(
        "SELECT 1 FROM review_queue WHERE image_id=? AND tag_id=?", (img, tag_id)) == []


def test_api_batch_reject_writes_negative_label(app_db, api_client, monkeypatch):
    tag_id = api_client.post("/api/tags", json={"name": "reject-me"}).json()["id"]
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, img, tag_id, 0.9)
    auto_organize.suggest_new_images(tag_id)

    r = api_client.post("/api/tag-suggestions/batch", json={
        "items": [{"image_id": img, "tag_id": tag_id}], "action": "reject"})

    assert r.status_code == 200 and r.json()["count"] == 1
    row = app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id))[0]
    assert row["value"] == -1
    events = app_db.query(
        "SELECT source FROM label_events WHERE image_id=? AND tag_id=?", (img, tag_id))
    assert events[-1]["source"] == "suggestion"


def test_api_batch_skip_does_not_label(app_db, api_client, monkeypatch):
    tag_id = api_client.post("/api/tags", json={"name": "skip-me"}).json()["id"]
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, img, tag_id, 0.9)
    auto_organize.suggest_new_images(tag_id)

    r = api_client.post("/api/tag-suggestions/batch", json={
        "items": [{"image_id": img, "tag_id": tag_id}], "action": "skip"})

    assert r.status_code == 200 and r.json()["count"] == 1
    assert app_db.query(
        "SELECT 1 FROM labels WHERE image_id=? AND tag_id=?", (img, tag_id)) == []
    assert app_db.query(
        "SELECT 1 FROM tag_suggestions WHERE image_id=? AND tag_id=?", (img, tag_id)) == []


def test_api_batch_invalid_action_is_400(app_db, api_client):
    tag_id = api_client.post("/api/tags", json={"name": "t"}).json()["id"]
    img = make_image(app_db, "i.jpg", ZERO)

    r = api_client.post("/api/tag-suggestions/batch", json={
        "items": [{"image_id": img, "tag_id": tag_id}], "action": "bogus"})

    assert r.status_code == 400


def test_api_batch_unknown_image_is_404(api_client):
    tag_id = api_client.post("/api/tags", json={"name": "t"}).json()["id"]

    r = api_client.post("/api/tag-suggestions/batch", json={
        "items": [{"image_id": 999999, "tag_id": tag_id}], "action": "approve"})

    assert r.status_code == 404


def test_api_get_tag_suggestions_roundtrip(app_db, api_client, monkeypatch):
    tag_id = api_client.post("/api/tags", json={"name": "list-me"}).json()["id"]
    make_image(app_db, "pre.jpg", ZERO)
    auto_organize.suggest_new_images(tag_id)
    _set_gate(monkeypatch, 0.5)
    img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, img, tag_id, 0.9)
    auto_organize.suggest_new_images(tag_id)

    got = api_client.get(f"/api/tag-suggestions?tag_id={tag_id}").json()

    assert [it["image_id"] for it in got] == [img]


# ---------- suggest_all_new_images only iterates semantic binary tags ----------

def test_suggest_all_only_iterates_semantic_binary_tags(app_db, monkeypatch):
    sem = make_tag(app_db, "sem")
    make_tag(app_db, "pose-tag", feature_space="pose")
    make_tag(app_db, "ordinal-tag", kind="ordinal")

    calls = []
    original = auto_organize.suggest_new_images

    def spy(tag_id):
        calls.append(tag_id)
        return original(tag_id)

    monkeypatch.setattr(auto_organize, "suggest_new_images", spy)

    auto_organize.suggest_all_new_images()

    assert calls == [sem]


def test_suggest_all_new_images_checkpoints_job_context(app_db, monkeypatch):
    make_tag(app_db, "sem")
    calls = []

    class FakeContext:
        def checkpoint(self):
            calls.append("checkpoint")

    auto_organize.suggest_all_new_images(context=FakeContext())

    assert calls == ["checkpoint"]


# ---------- classifiers.train() hook ----------

def test_train_calls_suggest_new_images_unless_scan_index_active(app_db, monkeypatch):
    monkeypatch.setattr(classifiers.visual_model, "active_key", lambda: None)
    tag_id = make_tag(app_db, "gate")
    for i in range(30):
        value = 1 if i < 15 else -1
        image_id = make_image(app_db, f"g{i}.jpg", unit_vec(8, i % 8))
        app_db.execute(
            "INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
            (image_id, tag_id, value, app_db.now()))

    calls = []
    monkeypatch.setattr(auto_organize, "suggest_new_images", lambda tid: calls.append(tid))

    result = classifiers.train(tag_id)

    assert result["ok"]
    assert calls == [tag_id]   # no scan_index job active -> guard lets it through

    calls.clear()
    monkeypatch.setattr(jobs, "has_active", lambda kind: kind == "scan_index")

    result2 = classifiers.train(tag_id)

    assert result2["ok"]
    assert calls == []   # guard blocks it while a scan is active


# ---------- regression: existing auto_organize suite still passes ----------
# (run separately by the harness; see the runner report for the actual
# pass/fail counts of tests/test_auto_organize.py)


def test_list_tags_reports_suggestion_and_pending_counts(app_db, api_client, monkeypatch):
    real_gate_info = classifiers.gate_info
    tag_id = make_tag(app_db, "a")
    auto_organize.start_watching_new_images(tag_id)
    img = make_image(app_db, "new.jpg", ZERO)
    _score(app_db, img, tag_id, 0.9)

    _no_gate(monkeypatch)
    auto_organize.suggest_new_images(tag_id)
    # list_tags itself calls gate_info and needs the real, full dict.
    monkeypatch.setattr(auto_organize.classifiers, "gate_info", real_gate_info)
    row = next(t for t in api_client.get("/api/tags").json() if t["id"] == tag_id)
    assert row["suggestion_count"] == 0
    assert row["suggestion_pending_new_images"] == 1   # waiting for a gate

    _set_gate(monkeypatch, 0.5)
    auto_organize.suggest_new_images(tag_id)
    monkeypatch.setattr(auto_organize.classifiers, "gate_info", real_gate_info)
    row = next(t for t in api_client.get("/api/tags").json() if t["id"] == tag_id)
    assert row["suggestion_count"] == 1
    assert row["suggestion_pending_new_images"] == 0
