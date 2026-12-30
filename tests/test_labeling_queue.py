"""S4 — protects classifiers.labeling_queue()'s cold-start path (no scores
yet for this tag): candidates must fall back to newest-first (-mtime).
Uses orthogonal unit vectors so _diversify's similarity clustering never
kicks in, keeping the ordering assertion exact. Phase 2 adds an
exemplar-similarity prior and frame candidates on top of this — this test
must still pass unchanged when there are no positive labels yet."""
from conftest import make_image, make_tag, unit_vec

import app.classifiers as classifiers

DIM = 8
N = 6


def test_cold_start_orders_by_recency_desc(app_db):
    tag_id = make_tag(app_db, "tag_queue")
    ids = [make_image(app_db, f"img{i}.jpg", unit_vec(DIM, i), mtime=float(i)) for i in range(N)]

    queue = classifiers.labeling_queue(tag_id, limit=10)

    assert [item["id"] for item in queue] == list(reversed(ids))


def test_exemplar_prior_ranks_similar_to_positive_first(app_db):
    """P2-1: with one positive example, an unlabeled candidate whose vector
    matches the positive must outrank others even with no scores at all."""
    import numpy as np
    import app.labels as labels

    tag_id = make_tag(app_db, "tag_prior")
    pos_id = make_image(app_db, "pos.jpg", unit_vec(DIM, 0), mtime=0.0)
    labels.record(pos_id, tag_id, 1, source="detail")
    # twin of the positive but older than everything else; near-parallel not
    # identical so _diversify's dedup (0.97) doesn't drop it vs the positive
    twin_vec = np.array([0.95, 0.312] + [0.0] * (DIM - 2), dtype=np.float32)
    twin = make_image(app_db, "twin.jpg", twin_vec / np.linalg.norm(twin_vec), mtime=1.0)
    others = [make_image(app_db, f"o{i}.jpg", unit_vec(DIM, i + 2), mtime=float(i + 10))
              for i in range(3)]

    queue = classifiers.labeling_queue(tag_id, limit=10)

    ids = [item["id"] for item in queue]
    assert ids[0] == twin              # similarity to the positive wins
    assert set(ids) == {twin, *others}  # positive itself (labeled) excluded


def test_frame_stack_folding(app_db):
    """P2-2: adjacent same-video near-identical unlabeled frames fold into a
    frame_stack; a distant/different frame stays a single frame item."""
    import numpy as np
    from conftest import make_video, make_video_frame

    app_db.set_setting("videos_enabled", "1")
    tag_id = make_tag(app_db, "tag_stack")
    video_id = make_video(app_db, "v_stack.mp4")
    base = unit_vec(DIM, 0)
    near = np.array([0.98, 0.199] + [0.0] * (DIM - 2), dtype=np.float32)
    near = near / np.linalg.norm(near)          # cos≈0.98 ≥ STACK_COS
    make_video_frame(app_db, video_id, 1.0, base)
    make_video_frame(app_db, video_id, 2.0, near)
    make_video_frame(app_db, video_id, 200.0, unit_vec(DIM, 3))   # far in time+content

    queue = classifiers.labeling_queue(tag_id, limit=10)

    stacks = [i for i in queue if i["type"] == "frame_stack"]
    singles = [i for i in queue if i["type"] == "frame"]
    assert len(stacks) == 1 and stacks[0]["count"] == 2
    assert sorted(stacks[0]["ts_list"]) == [1.0, 2.0]
    assert len(singles) == 1 and singles[0]["ts"] == 200.0
    assert stacks[0]["thumb_url"].startswith(f"/api/video-thumb/{video_id}/")


# ---------- V3-2: cold-start stratified interleave ----------

def test_interleave_pure_high_high_uncertain_pattern():
    cands = [{"id": i} for i in range(6)]
    effs = [0.9, 0.85, 0.5, 0.45, 0.1, 0.05]   # idx 2,3 fall in [0.4,0.6]
    out = classifiers._interleave_cold_start(cands, effs)
    ids = [c["id"] for c in out]
    assert ids[:2] == [0, 1]          # two highest-eff first
    assert ids[2] in (2, 3)           # then one from the uncertain band
    assert set(ids) == {0, 1, 2, 3, 4, 5}   # nothing dropped


def test_interleave_falls_back_to_eff_desc_when_uncertain_band_empty():
    cands = [{"id": i} for i in range(4)]
    effs = [0.9, 0.8, 0.1, 0.0]   # none in [0.4, 0.6]
    out = classifiers._interleave_cold_start(cands, effs)
    assert [c["id"] for c in out] == [0, 1, 2, 3]


def test_labeling_queue_interleaves_high_and_uncertain_bands(app_db):
    """End-to-end through labeling_queue (incl. _diversify pass-through):
    orthogonal vectors so diversify never reorders, isolating the interleave
    logic itself. 4 high-band + 2 uncertain-band candidates -> expect
    high, high, uncertain, high, high, uncertain."""
    tag_id = make_tag(app_db, "tag_interleave")
    h_ids = [make_image(app_db, f"h{i}.jpg", unit_vec(DIM, i), mtime=float(i))
              for i in range(4)]
    u_ids = [make_image(app_db, f"u{i}.jpg", unit_vec(DIM, i + 4), mtime=float(i + 10))
              for i in range(2)]
    for iid, s in zip(h_ids, [0.95, 0.90, 0.85, 0.80]):
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                        (iid, tag_id, s))
    for iid, s in zip(u_ids, [0.55, 0.45]):
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                        (iid, tag_id, s))

    queue = classifiers.labeling_queue(tag_id, limit=30)

    ids = [item["id"] for item in queue]
    assert ids[0:2] == h_ids[0:2]
    assert ids[2] in u_ids
    assert ids[3:5] == h_ids[2:4]
    assert ids[5] in u_ids
    assert {ids[2], ids[5]} == set(u_ids)


# ---------- queue mode self-reporting (labeling_queue_with_mode) ----------

def test_mode_is_recent_without_any_signal(app_db):
    """No scores, no positive prior, no frame candidates — falls back to recency."""
    tag_id = make_tag(app_db, "mode_recent")
    ids = [make_image(app_db, f"r{i}.jpg", unit_vec(DIM, i), mtime=float(i))
           for i in range(3)]

    result = classifiers.labeling_queue_with_mode(tag_id, limit=10)

    assert result["mode"] == classifiers.QUEUE_MODE_RECENT
    assert [item["id"] for item in result["items"]] == list(reversed(ids))


def test_mode_is_likely_during_cold_start(app_db):
    """Has scores but < 10 labels: surface likely positives first."""
    tag_id = make_tag(app_db, "mode_likely")
    ids = [make_image(app_db, f"l{i}.jpg", unit_vec(DIM, i), mtime=float(i))
           for i in range(3)]
    for iid, s in zip(ids, [0.9, 0.5, 0.1]):
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                       (iid, tag_id, s))

    result = classifiers.labeling_queue_with_mode(tag_id, limit=10)

    assert result["mode"] == classifiers.QUEUE_MODE_LIKELY


def test_mode_is_uncertain_once_enough_labels_exist(app_db):
    """Once >= 10 labels exist, switch to uncertainty sampling."""
    import app.labels as labels

    tag_id = make_tag(app_db, "mode_uncertain")
    labeled = [make_image(app_db, f"lab{i}.jpg", unit_vec(DIM, i % DIM), mtime=float(i))
               for i in range(10)]
    for iid in labeled:
        labels.record(iid, tag_id, 1, source="detail")
    candidate = make_image(app_db, "cand.jpg", unit_vec(DIM, 1), mtime=100.0)
    app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                   (candidate, tag_id, 0.5))

    result = classifiers.labeling_queue_with_mode(tag_id, limit=10)

    assert result["mode"] == classifiers.QUEUE_MODE_UNCERTAIN


def test_queue_endpoint_reports_mode(api_client, app_db):
    tag_id = make_tag(app_db, "mode_api")
    make_image(app_db, "api0.jpg", unit_vec(DIM, 0), mtime=1.0)

    body = api_client.get(f"/api/tags/{tag_id}/queue").json()

    assert body["mode"] == classifiers.QUEUE_MODE_RECENT
    assert isinstance(body["items"], list)


def test_labeling_queue_still_returns_a_bare_list(app_db):
    """Existing callers (and S4 tests) rely on labeling_queue returning a bare list."""
    tag_id = make_tag(app_db, "mode_compat")
    make_image(app_db, "compat0.jpg", unit_vec(DIM, 0), mtime=1.0)

    assert isinstance(classifiers.labeling_queue(tag_id, limit=5), list)
