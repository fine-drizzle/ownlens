"""S5 — protects app/classifiers.py's maybe_auto_retrain() threshold logic:
once a classifier exists, it should enqueue a retrain job exactly when 10+
new label_events have accumulated since the last training, and not before.
Uses a fake classifiers row (no real training) so this test never touches
the model/embedding machinery."""
import numpy as np
from conftest import make_image, make_tag

import app.classifiers as classifiers
import app.labels as labels


def _insert_fake_classifier(app_db, tag_id: int, trained_at: str) -> None:
    app_db.execute(
        """INSERT INTO classifiers
           (tag_id, coef, intercept, intercept2, coef2, model, n_pos, n_neg,
            train_accuracy, cv_score, trained_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (tag_id, np.zeros(4, dtype=np.float32).tobytes(), 0.0, None, None,
         "SigLIP2-B16", 2, 2, 1.0, None, trained_at))
    app_db.execute("UPDATE classifiers SET feature_schema=?, gate_status='review_only' WHERE tag_id=?",
                   (classifiers.FEATURE_SCHEMA, tag_id))


def test_enqueues_after_10_new_events(app_db, monkeypatch):
    tag_id = make_tag(app_db, "tag_retrain")
    _insert_fake_classifier(app_db, tag_id, trained_at="2020-01-01T00:00:00+00:00")

    calls = []
    monkeypatch.setattr(classifiers.jobs, "enqueue", lambda kind, payload=None: calls.append((kind, payload)))

    for i in range(10):
        image_id = make_image(app_db, f"e{i}.jpg", [1.0, 0, 0, 0])
        labels.record(image_id, tag_id, 1, source="detail")

    classifiers.maybe_auto_retrain(tag_id)

    assert calls == [("retrain", {"tag_id": tag_id})]


def test_does_not_enqueue_below_threshold(app_db, monkeypatch):
    tag_id = make_tag(app_db, "tag_no_retrain")
    _insert_fake_classifier(app_db, tag_id, trained_at="2020-01-01T00:00:00+00:00")

    calls = []
    monkeypatch.setattr(classifiers.jobs, "enqueue", lambda kind, payload=None: calls.append((kind, payload)))

    for i in range(9):
        image_id = make_image(app_db, f"f{i}.jpg", [1.0, 0, 0, 0])
        labels.record(image_id, tag_id, 1, source="detail")

    classifiers.maybe_auto_retrain(tag_id)

    assert calls == []


def test_enqueues_once_min_per_class_reached_with_no_classifier_yet(app_db, monkeypatch):
    tag_id = make_tag(app_db, "tag_first_train")
    calls = []
    monkeypatch.setattr(classifiers.jobs, "enqueue", lambda kind, payload=None: calls.append((kind, payload)))

    pos_ids = [make_image(app_db, f"p{i}.jpg", [1.0, 0, 0, 0]) for i in range(2)]
    neg_ids = [make_image(app_db, f"n{i}.jpg", [0, 1.0, 0, 0]) for i in range(1)]
    for iid in pos_ids:
        labels.record(iid, tag_id, 1, source="detail")
    for iid in neg_ids:
        labels.record(iid, tag_id, -1, source="detail")
    classifiers.maybe_auto_retrain(tag_id)
    assert calls == []   # only 1 negative so far, below MIN_PER_CLASS=2

    neg2 = make_image(app_db, "n_last.jpg", [0, 1.0, 0, 0])
    labels.record(neg2, tag_id, -1, source="detail")
    classifiers.maybe_auto_retrain(tag_id)

    assert calls == [("retrain", {"tag_id": tag_id})]
