"""Matching-photo counts on /api/tags (n_matching / n_matching_threshold).

This count covers photos only: video-frame scores are computed at query time and
are not stored in the scores table. "Not scored yet" must return null rather than
0 -- the two may look similar in the UI, but they mean very different things.
"""
from conftest import make_image, make_tag, unit_vec

import app.search as search


def _tag(body, name):
    return next(t for t in body if t["name"] == name)


def _score(app_db, image_id, tag_id, value):
    app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                   (image_id, tag_id, value))


def _ready_gate(app_db, tag_id: int, threshold: float) -> None:
    """A usable calibrated gate row.

    Every check performed by ``classifiers._gate_row_is_usable()`` must match;
    if any item is missing, ``gate_threshold()`` silently returns None and the
    test falls back to the generic threshold while appearing to pass. Schema,
    status, CLIP model, and DINO model key must match, and coef/scaler lengths
    must equal ``FEATURE_NAMES``. ``coef``/``intercept`` are legacy NOT NULL
    columns kept purely for storage compatibility (see db.py schema comments),
    so any valid placeholder values work.
    """
    import numpy as np

    import app.classifiers as classifiers
    import app.models as models
    import app.visual_model as visual_model

    width = len(classifiers.FEATURE_NAMES)
    blob = np.zeros(width, dtype=np.float32).tobytes()
    app_db.execute(
        "INSERT INTO classifiers(tag_id, coef, intercept, model, trained_at, "
        "n_pos, n_neg, cv_score, feature_schema, feature_mean, feature_std, "
        "dino_model_key, gate_threshold, gate_status) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (tag_id, blob, 0.0, models.primary_model(), app_db.now(), 5, 5, 0.9,
         classifiers.FEATURE_SCHEMA, blob, np.ones(width, dtype=np.float32).tobytes(),
         visual_model.active_key(), threshold, "ready"))
    # Fail fast if the precondition breaks instead of silently falling back to the generic threshold.
    assert classifiers.gate_threshold(tag_id) == threshold


def test_counts_photos_at_or_above_the_threshold(api_client, app_db):
    tag_id = make_tag(app_db, "counted")
    app_db.set_setting("match_threshold", "0.5")
    above = make_image(app_db, "hi.jpg", unit_vec(4, 0))
    exact = make_image(app_db, "eq.jpg", unit_vec(4, 1))
    below = make_image(app_db, "lo.jpg", unit_vec(4, 2))
    _score(app_db, above, tag_id, 0.9)
    _score(app_db, exact, tag_id, 0.5)      # scores equal to the threshold are included
    _score(app_db, below, tag_id, 0.49)

    t = _tag(api_client.get("/api/tags").json(), "counted")

    assert t["n_matching"] == 2
    assert t["n_matching_threshold"] == 0.5


def test_null_when_the_tag_has_no_scores_at_all(api_client, app_db):
    """Not yet scored is distinct from zero matching photos."""
    make_tag(app_db, "unscored")
    make_image(app_db, "any.jpg", unit_vec(4, 0))

    t = _tag(api_client.get("/api/tags").json(), "unscored")

    assert t["n_matching"] is None
    assert t["n_matching_threshold"] is None


def test_zero_is_reported_when_scored_but_nothing_matches(api_client, app_db):
    tag_id = make_tag(app_db, "all_below")
    app_db.set_setting("match_threshold", "0.8")
    image_id = make_image(app_db, "weak.jpg", unit_vec(4, 0))
    _score(app_db, image_id, tag_id, 0.1)

    t = _tag(api_client.get("/api/tags").json(), "all_below")

    assert t["n_matching"] == 0


def test_default_threshold_is_the_search_default(api_client, app_db):
    """Without a configured match_threshold, reuse the /api/search default."""
    tag_id = make_tag(app_db, "default_thr")
    image_id = make_image(app_db, "d.jpg", unit_vec(4, 0))
    _score(app_db, image_id, tag_id, 1.0)

    t = _tag(api_client.get("/api/tags").json(), "default_thr")

    assert t["n_matching_threshold"] == search.DEFAULT_THRESHOLD


def test_calibrated_gate_threshold_wins_over_the_setting(api_client, app_db):
    """A calibrated gate threshold overrides the global setting."""
    tag_id = make_tag(app_db, "gated")
    _ready_gate(app_db, tag_id, threshold=0.9)
    app_db.set_setting("match_threshold", "0.1")
    hi = make_image(app_db, "g_hi.jpg", unit_vec(4, 0))
    lo = make_image(app_db, "g_lo.jpg", unit_vec(4, 1))
    _score(app_db, hi, tag_id, 0.95)
    _score(app_db, lo, tag_id, 0.5)

    t = _tag(api_client.get("/api/tags").json(), "gated")

    assert t["n_matching_threshold"] == 0.9
    assert t["n_matching"] == 1     # 0.5 falls below the calibrated gate threshold
