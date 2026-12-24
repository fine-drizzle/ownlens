import json

import numpy as np

from app import classifiers, search
from conftest import make_image, make_tag, unit_vec


def _score(app_db, image_id, tag_id, value):
    app_db.execute(
        "INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
        (image_id, tag_id, value))


def test_strict_and_explore_are_distinct(app_db):
    tag_id = make_tag(app_db, "strict-tag")
    strong = make_image(app_db, "strong.jpg", unit_vec(4, 0))
    borderline = make_image(app_db, "borderline.jpg", unit_vec(4, 1))
    _score(app_db, strong, tag_id, 0.8)
    _score(app_db, borderline, tag_id, 0.3)

    strict = search.search(media="photo", require=[tag_id], threshold=0.5,
                           match_mode="strict")
    explore = search.search(media="photo", require=[tag_id], threshold=0.5,
                            match_mode="explore")

    assert [x["id"] for x in strict["items"]] == [strong]
    assert {x["id"] for x in explore["items"]} == {strong, borderline}
    assert next(x for x in explore["items"] if x["id"] == borderline)["explain"]["low_confidence"]


def test_explore_is_the_default_search_contract(app_db):
    tag_id = make_tag(app_db, "default-explore")
    borderline = make_image(app_db, "default-borderline.jpg", unit_vec(4, 0))
    _score(app_db, borderline, tag_id, 0.3)

    result = search.search(media="photo", require=[tag_id], threshold=0.5)

    assert result["match_mode"] == "explore"
    assert [item["id"] for item in result["items"]] == [borderline]


def test_and_ranking_uses_weakest_required_tag(app_db):
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    balanced = make_image(app_db, "balanced.jpg", unit_vec(4, 0))
    lopsided = make_image(app_db, "lopsided.jpg", unit_vec(4, 1))
    for image_id, sa, sb in [(balanced, 0.7, 0.7), (lopsided, 0.99, 0.51)]:
        _score(app_db, image_id, a, sa)
        _score(app_db, image_id, b, sb)

    result = search.search(media="photo", require=[a, b], threshold=0.5,
                           match_mode="strict")
    assert [x["id"] for x in result["items"]] == [balanced, lopsided]


def test_same_dimension_different_model_classifier_is_ignored(app_db):
    tag_id = make_tag(app_db, "model-bound")
    matrix = np.vstack([unit_vec(4, 0), unit_vec(4, 1)])
    app_db.execute(
        """INSERT INTO classifiers
           (tag_id, coef, intercept, model, n_pos, n_neg, trained_at)
           VALUES (?,?,?,?,?,?,?)""",
        (tag_id, unit_vec(4, 0).tobytes(), 0.0, "ViT-B-32", 2, 2, app_db.now()))

    assert classifiers.score_semantic_vectors(tag_id, "SigLIP2-B16", matrix) is None


def test_video_and_image_use_same_multiprompt_scorer(app_db, monkeypatch):
    tag_id = make_tag(app_db, "multi")
    app_db.execute("UPDATE tags SET prompts=? WHERE id=?",
                   (json.dumps(["first", "second"]), tag_id))
    vecs = {"first": unit_vec(4, 0), "second": unit_vec(4, 1)}
    monkeypatch.setattr(classifiers.models, "embed_text", lambda model, text: vecs[text])
    matrix = np.vstack([unit_vec(4, 0), unit_vec(4, 1), unit_vec(4, 2)])

    image_scores = classifiers.score_semantic_vectors(tag_id, "SigLIP2-B16", matrix)
    frame_scores = search._video_frame_tag_scores("SigLIP2-B16", matrix, tag_id)
    assert np.allclose(image_scores, frame_scores)
