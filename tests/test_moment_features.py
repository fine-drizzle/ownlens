"""A moment's preference feature is its own searchable frame (video_bookmarks.moment_feature)."""
import numpy as np

from app import lucky, models, search, taste_sources, video_bookmarks
from conftest import make_image, make_video_frame, unit_vec
from test_video_bookmarks import make_original_video


def _moment_settings(collection_ids=()):
    return {"collection_ids": list(collection_ids), "tag_ids": [],
            "ratings_enabled": False, "views_enabled": False, "moments_enabled": True}


def _item(video_id, bookmark_id):
    return next(item for item in video_bookmarks.list_bookmarks(video_id)["items"]
                if item["id"] == bookmark_id)


def _save_moment(video_id, ts):
    return video_bookmarks.save(video_id, ts)


def _opt_in(api_client, video_id, bookmark_id):
    item = _item(video_id, bookmark_id)
    response = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}",
        json={"use_for_recommendation": True, "revision": item["revision"]},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _seed_frame(db, video_id, ts, vector, model_id=None):
    """A searchable frame at ts, as moment_sync (or the sampler) would leave it."""
    make_video_frame(db, video_id, ts, vector, model=model_id or models.primary_model())
    search.invalidate_video_cache()


def test_opted_in_moment_uses_its_own_searchable_frame_and_nothing_farther(
        app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=60)
    bookmark = _save_moment(video_id, 42.3)
    item = _item(video_id, bookmark["id"])
    assert item["use_for_recommendation"] is False
    assert item["preference_status"] == "saved_only"

    model_id = models.primary_model()
    _seed_frame(app_db, video_id, 42.0, unit_vec(4, 0), model_id)
    taste_sources.update_sources(_moment_settings())
    signals, _views = lucky._collect_signals()
    # A saved bookmark is not a preference source until the user opts in.
    assert [signal["bookmark_id"] for signal in signals if signal["kind"] == "moment"] == []

    assignment = _opt_in(api_client, video_id, bookmark["id"])
    assert assignment["revision"] > item["revision"]
    pending = _item(video_id, bookmark["id"])
    assert pending["preference_status"] == "pending"

    # The sampled frame 0.3 s away is not this moment, and a reference-only frame at
    # the moment (a temporary search slot) is not searchable: still pending.
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video_id, 42.3, app_db.now()))
    _seed_frame(app_db, video_id, 42.3, unit_vec(4, 3), model_id)
    assert _item(video_id, bookmark["id"])["preference_status"] == "pending"
    signals, _views = lucky._collect_signals()
    assert [signal["bookmark_id"] for signal in signals if signal["kind"] == "moment"] == [bookmark["id"]]
    vectors, _weights, _descriptors = lucky._signal_vectors(signals, model_id)
    assert vectors == []

    # moment_sync promotes it to a searchable moment frame: now it is the feature.
    app_db.execute("DELETE FROM reference_frames WHERE video_id=? AND ts=?", (video_id, 42.3))
    search.invalidate_video_cache()
    ready = _item(video_id, bookmark["id"])
    assert ready["preference_status"] == "ready"
    assert ready["actual_ts"] == 42.3 and ready["model_id"] == model_id
    vectors, _weights, _descriptors = lucky._signal_vectors(signals, model_id)
    assert len(vectors) == 1
    np.testing.assert_array_equal(vectors[0], unit_vec(4, 3))


def test_replaced_original_turns_the_moment_stale_and_drops_its_signal(
        app_db, api_client, tmp_path):
    video_id, source = make_original_video(app_db, tmp_path, duration=60)
    bookmark = _save_moment(video_id, 8.5)
    _opt_in(api_client, video_id, bookmark["id"])
    _seed_frame(app_db, video_id, 8.5, unit_vec(4, 1))
    assert _item(video_id, bookmark["id"])["preference_status"] == "ready"

    source.write_bytes(b"replaced original")
    after = _item(video_id, bookmark["id"])
    assert after["stale"] is True
    assert after["preference_status"] == "stale"
    taste_sources.update_sources(_moment_settings())
    signals, _views = lucky._collect_signals()
    assert [signal for signal in signals if signal["kind"] == "moment"] == []


def test_close_moments_keep_separate_vectors_alongside_equal_weight_album_signal(
        app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=60)
    first = _save_moment(video_id, 10.0)
    second = _save_moment(video_id, 11.0)
    for bookmark in (first, second):
        assignment = _opt_in(api_client, video_id, bookmark["id"])
        assert assignment["revision"] > bookmark["revision"]

    model_id = models.primary_model()
    _seed_frame(app_db, video_id, 10.0, unit_vec(4, 1), model_id)
    _seed_frame(app_db, video_id, 11.0, unit_vec(4, 2), model_id)

    collection_id = app_db.execute(
        "INSERT INTO collections(name,created_at) VALUES (?,?)", ("Selected album", app_db.now()))
    app_db.execute(
        "INSERT INTO collection_video_items(collection_id,video_id,added_at,evidence_ts,evidence_source) "
        "VALUES (?,?,?,?,?)", (collection_id, video_id, app_db.now(), 5.0, "test"))
    make_video_frame(app_db, video_id, 5.0, unit_vec(4, 0), model=model_id)
    search.invalidate_video_cache()
    taste_sources.update_sources(_moment_settings([collection_id]))

    signals, _views = lucky._collect_signals()
    album_signals = [signal for signal in signals if signal["kind"] == "collection"]
    moment_signals = [signal for signal in signals if signal["kind"] == "moment"]
    assert len(album_signals) == 1
    assert album_signals[0]["id"] == video_id
    assert album_signals[0]["weight"] == lucky.SOURCE_WEIGHTS["collection"]
    assert album_signals[0]["weight"] == lucky.SOURCE_WEIGHTS["moment"]
    assert {signal["bookmark_id"] for signal in moment_signals} == {first["id"], second["id"]}
    assert {signal["ts"] for signal in moment_signals} == {10.0, 11.0}
    assert all(signal["id"] == video_id for signal in moment_signals)
    assert sum(signal["weight"] for signal in moment_signals) <= 1.0

    vectors, weights, _descriptors = lucky._signal_vectors(signals, model_id)
    assert len(vectors) == len(weights) == 3
    by_bookmark = {
        signal["bookmark_id"]: vector
        for signal, vector in zip(signals, vectors)
        if signal["kind"] == "moment"
    }
    assert set(by_bookmark) == {first["id"], second["id"]}
    np.testing.assert_array_equal(by_bookmark[first["id"]], unit_vec(4, 1))
    np.testing.assert_array_equal(by_bookmark[second["id"]], unit_vec(4, 2))


def test_corrupt_moment_vector_with_wrong_dimension_is_skipped(app_db, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark = _save_moment(video_id, 5.0)
    enabled = video_bookmarks.update(
        video_id, bookmark["id"], revision=bookmark["revision"],
        use_for_recommendation=True)
    _seed_frame(app_db, video_id, 5.0, unit_vec(3, 0))
    image_id = make_image(app_db, "C:/synthetic/rating.jpg", unit_vec(4, 1),
                          model=models.primary_model())
    search.invalidate_embedding_cache()

    # The moment's frame was embedded by a different model (wrong dimension).
    signals = [
        {"media": "video", "id": video_id, "kind": "moment", "bookmark_id": bookmark["id"],
         "revision": enabled["revision"], "ts": 5.0, "weight": 1.0, "name": "", "repeat": False},
        {"media": "image", "id": image_id, "kind": "rating", "weight": 0.8,
         "name": None, "repeat": False},
    ]
    vectors, weights, descriptors = lucky._signal_vectors(signals, models.primary_model())
    assert len(vectors) == 1
    assert len(weights) == len(descriptors) == 1
    assert weights == [0.8]
    np.testing.assert_array_equal(vectors[0], unit_vec(4, 1))
