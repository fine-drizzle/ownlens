"""AUTO-M1 — GET /api/tags/quality: read-only per-tag health overview.
legacy/docs/PLAN-AUTO-ORGANIZE.md §M1."""
from conftest import make_image, make_tag, unit_vec

import app.classifiers as classifiers

DIM = 8


def test_label_count_alone_cannot_report_a_gate_as_reliable(app_db, api_client):
    tag_id = make_tag(app_db, "count-is-not-validation")
    for i in range(30):
        image_id = make_image(app_db, f"quality-{i}.jpg", unit_vec(DIM, i % 2))
        app_db.execute("INSERT INTO labels(image_id,tag_id,value,labeled_at) VALUES (?,?,?,?)",
                       (image_id, tag_id, 1 if i % 2 == 0 else -1, app_db.now()))
    assert classifiers.train(tag_id)["ok"]
    quality = next(t for t in api_client.get("/api/tags/quality").json() if t["id"] == tag_id)
    tag = next(t for t in api_client.get("/api/tags").json() if t["id"] == tag_id)
    assert quality["gate_status"] == "review_only" and not quality["reliable"]
    assert not tag["classifier"]["reliable"]


def test_untrained_tag_uses_raw_label_counts(app_db, api_client):
    tag_id = make_tag(app_db, "untrained")
    img_p = make_image(app_db, "p.jpg", unit_vec(DIM, 0))
    img_n = make_image(app_db, "n.jpg", unit_vec(DIM, 1))
    app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,1,?)",
                    (img_p, tag_id, app_db.now()))
    app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,-1,?)",
                    (img_n, tag_id, app_db.now()))

    got = next(t for t in api_client.get("/api/tags/quality").json() if t["id"] == tag_id)

    assert got["n_pos"] == 1 and got["n_neg"] == 1
    assert got["trained_at"] is None and got["cv_score"] is None
    assert got["reliable"] is False


def test_trained_tag_uses_classifier_capped_counts(app_db, api_client, no_network_model):
    tag_id = make_tag(app_db, "trained")
    for i in range(2):
        img = make_image(app_db, f"p{i}.jpg", unit_vec(DIM, i))
        app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,1,?)",
                        (img, tag_id, app_db.now()))
    for i in range(2):
        img = make_image(app_db, f"n{i}.jpg", unit_vec(DIM, i + 2))
        app_db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,-1,?)",
                        (img, tag_id, app_db.now()))
    result = classifiers.train(tag_id)
    assert result["ok"] is True

    got = next(t for t in api_client.get("/api/tags/quality").json() if t["id"] == tag_id)

    assert got["n_pos"] == 2 and got["n_neg"] == 2
    assert got["trained_at"] is not None


def test_score_buckets(app_db, api_client):
    tag_id = make_tag(app_db, "bucketed")
    for i, s in enumerate([0.9, 0.8, 0.5, 0.1, 0.2]):
        img = make_image(app_db, f"i{i}.jpg", unit_vec(DIM, i))
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                        (img, tag_id, s))

    got = next(t for t in api_client.get("/api/tags/quality").json() if t["id"] == tag_id)

    assert got["score_buckets"] == {"high": 2, "mid": 1, "low": 2}


def test_ordinal_tags_excluded(app_db, api_client):
    make_tag(app_db, "程度", kind="ordinal")

    names = [t["name"] for t in api_client.get("/api/tags/quality").json()]

    assert "程度" not in names


def test_exclusive_neg_ratio_and_auto_fields(app_db, api_client):
    import app.labels as labels
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    app_db.execute("UPDATE tags SET group_name='g' WHERE id IN (?,?)", (a, b))
    app_db.execute("INSERT INTO settings(key, value) VALUES ('exclusive_groups', '[\"g\"]')")
    img1 = make_image(app_db, "i1.jpg", unit_vec(DIM, 0))
    img2 = make_image(app_db, "i2.jpg", unit_vec(DIM, 1))

    labels.record(img1, a, 1, source="detail")
    labels.apply_exclusive(img1, a)          # b gets an exclusive auto-negative on img1
    labels.record(img2, b, -1, source="detail")   # a genuine hand negative on b

    got = next(t for t in api_client.get("/api/tags/quality").json() if t["id"] == b)
    assert got["exclusive_neg_ratio"] == 0.5   # 1 of 2 negatives is exclusive-derived
    assert got["auto_hi"] is None and got["auto_lo"] is None
    assert got["review_queue_count"] == 0

    api_client.patch(f"/api/tags/{b}", json={"auto_hi": 0.9, "auto_lo": 0.6})
    got2 = next(t for t in api_client.get("/api/tags/quality").json() if t["id"] == b)
    assert got2["auto_hi"] == 0.9 and got2["auto_lo"] == 0.6
