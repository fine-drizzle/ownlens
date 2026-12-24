"""Search inputs stay fresh between requests and are reused across media branches."""
import numpy as np
import pytest

from app import classifiers, composition, models, search, search_context
from conftest import PRIMARY_MODEL, make_image, make_tag, make_video, make_video_frame, unit_vec


def test_fully_stored_tag_scores_skip_inference_but_keep_label_overrides(app_db, monkeypatch):
    tag = make_tag(app_db, "parent")
    child = make_tag(app_db, "child")
    app_db.execute("UPDATE tags SET parent_id=? WHERE id=?", (tag, child))
    ids = [make_image(app_db, f"{i}.jpg", unit_vec(8, i)) for i in range(3)]
    for t, scores in ((tag, [0.8, 0.6, 0.4]), (child, [0.2, 0.1, 0.3])):
        app_db.executemany("INSERT INTO scores(image_id,tag_id,score) VALUES (?,?,?)",
                           [(i, t, s) for i, s in zip(ids, scores)])
    app_db.execute("INSERT INTO labels(image_id,tag_id,value,labeled_at) VALUES (?,?,-1,?)",
                   (ids[0], tag, app_db.now()))
    app_db.execute("INSERT INTO labels(image_id,tag_id,value,labeled_at) VALUES (?,?,1,?)",
                   (ids[2], child, app_db.now()))

    def unexpected(*args, **kwargs):
        pytest.fail("Complete stored scores must not load or run the encoder")

    monkeypatch.setattr(classifiers, "score_semantic_vectors", unexpected)
    _, matrix = search.embedding_matrix(PRIMARY_MODEL)
    np.testing.assert_allclose(search._tag_score_vector(ids, tag, PRIMARY_MODEL, matrix),
                               [0.2, 0.6, 1.0])


def test_partial_scores_keep_the_whole_library_distribution(app_db, monkeypatch):
    tag = make_tag(app_db, "tag")
    ids = [make_image(app_db, f"{i}.jpg", unit_vec(8, i)) for i in range(3)]
    app_db.execute("INSERT INTO scores(image_id,tag_id,score) VALUES (?,?,?)", (ids[0], tag, 0.9))
    calls = []

    def fallback(t, key, matrix, entity_ids):
        calls.append((t, list(entity_ids), matrix.shape))
        return np.array([0.1, 0.5, 0.8])

    monkeypatch.setattr(classifiers, "score_semantic_vectors", fallback)
    _, matrix = search.embedding_matrix(PRIMARY_MODEL)
    np.testing.assert_allclose(search._tag_score_vector(ids, tag, PRIMARY_MODEL, matrix),
                               [0.9, 0.5, 0.8])
    assert calls == [(tag, ids, (3, 8))]


@pytest.mark.parametrize("mode", ["ordinary", "combined", "library"])
def test_text_clauses_encoded_once_across_photos_videos_and_candidate_selection(app_db, monkeypatch, mode):
    app_db.set_setting("videos_enabled", "1")
    ref = make_image(app_db, "ref.jpg", unit_vec(8, 0))
    make_image(app_db, "other.jpg", unit_vec(8, 1))
    vid = make_video(app_db, "movie.mp4")
    make_video_frame(app_db, vid, 2.0, unit_vec(8, 0))
    calls = []

    def encode(key, text):
        calls.append((key, text))
        return unit_vec(8, 0 if text == "red" else 1)

    monkeypatch.setattr(models, "embed_text", encode)
    if mode == "library":
        composition.library_candidates([{"q": "red, red, blue"}] * 2)
    else:
        result = search.search(q="red, red, blue", similar_to=ref if mode == "combined" else None)
        assert result["total"] >= 1
    assert calls == [(PRIMARY_MODEL, "red"), (PRIMARY_MODEL, "blue")]
    search.search(q="red", media="photo")
    assert calls[-1] == (PRIMARY_MODEL, "red") and len(calls) == 3


def test_gate_state_loaded_once_per_tag_and_refreshed_on_next_page(app_db, monkeypatch):
    app_db.set_setting("videos_enabled", "1")
    tag = make_tag(app_db, "tag")
    ids = [make_image(app_db, f"{i}.jpg", unit_vec(8, i)) for i in range(3)]
    app_db.executemany("INSERT INTO scores(image_id,tag_id,score) VALUES (?,?,?)",
                       [(i, tag, 0.8) for i in ids])
    vid = make_video(app_db, "movie.mp4")
    make_video_frame(app_db, vid, 1.0, unit_vec(8, 0))
    monkeypatch.setattr(classifiers, "score_semantic_vectors",
                        lambda t, key, matrix, **kw: np.full(len(matrix), 0.8))
    real = classifiers.gate_info
    calls = []
    reason = ["first request"]

    def info(t):
        calls.append(t)
        return {**real(t), "reason": reason[0]}

    monkeypatch.setattr(classifiers, "gate_info", info)
    first = search.search(require=[tag], limit=2)
    assert calls == [tag]
    assert all(it["explain"]["gate_reason"] == "first request" for it in first["items"])
    reason[0] = "next page"
    second = search.search(require=[tag], offset=2, limit=2)
    assert calls == [tag, tag]
    photos = [it for it in second["items"] if it["type"] == "image"]
    assert photos and all(it["explain"]["gate_reason"] == "next page" for it in photos)


def test_video_cover_keeps_the_first_indexed_frame(app_db, monkeypatch):
    app_db.set_setting("videos_enabled", "1")
    expected = {}
    for i in range(4):
        vid = make_video(app_db, f"{i}.mp4")
        for ts in (9.0, 2.0, 5.0):
            make_video_frame(app_db, vid, ts, unit_vec(8, i))
        expected[vid] = 2.0

    def no_full_scan(*args, **kwargs):
        pytest.fail("Browsing must not rescan all frames for each video")

    monkeypatch.setattr(search.np, "argmax", no_full_scan)
    result = search.search(media="video")
    assert {it["video_id"]: it["rep_ts"] for it in result["items"]} == expected


def test_text_input_scope_is_bounded_isolated_and_resets_after_errors(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "embed_text", lambda k, t: calls.append((k, t)) or unit_vec(4, 0))
    with pytest.raises(RuntimeError), search_context.reuse_inputs():
        first = search_context.embed_text("model-a", "same")
        first[:] = 0
        assert search_context.embed_text("model-a", "same")[0] == 1
        search_context.embed_text("model-b", "same")
        with search_context.reuse_inputs():
            search_context.embed_text("model-a", "same")
        for i in range(search_context._MAX_TEXT_VECTORS):
            search_context.embed_text("model-a", str(i))
        assert len(search_context._inputs.get()["text"]) == search_context._MAX_TEXT_VECTORS
        raise RuntimeError("aborted search")
    assert search_context._inputs.get() is None
    search_context.embed_text("model-a", "same")
    assert calls.count(("model-a", "same")) == 2
