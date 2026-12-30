"""Synthetic taste selection tests: no private library or model loads."""
import json

import numpy as np
import pytest

from app import lucky, search, taste_sources
from conftest import make_image, make_tag, make_video, make_video_frame, unit_vec


def collection(db, name):
    return db.execute("INSERT INTO collections(name, created_at) VALUES (?,?)", (name, db.now()))


def collect(db, collection_id, image_id):
    db.execute("INSERT INTO collection_items(collection_id, image_id, added_at) VALUES (?,?,?)",
               (collection_id, image_id, db.now()))


def label(db, image_id, tag_id, value=1):
    db.execute("INSERT INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,?,?)",
               (image_id, tag_id, value, db.now()))


def settings(collections=(), tags=(), ratings=False, views=False, moments=False):
    return {"collection_ids": list(collections), "tag_ids": list(tags),
            "ratings_enabled": ratings, "views_enabled": views, "moments_enabled": moments}


def test_defaults_preserve_legacy_behavior_and_explain_first_save(app_db):
    album = collection(app_db, "archive")
    tag = make_tag(app_db, "taxonomy")
    data = taste_sources.get_sources()
    assert data["configured"] is False
    assert data["policy"] == "legacy_all"
    assert data["settings"] == settings([album], [tag], ratings=True, views=True, moments=True)
    assert data["collections"][0]["enabled"] is True
    assert data["tags"][0]["enabled"] is True
    assert "整理歸檔不一定代表喜歡" in data["explanation"]
    assert app_db.get_setting(taste_sources.SETTING_KEY) is None  # reading never opts in


def test_selection_persists_and_new_sources_require_opt_in(app_db):
    album = collection(app_db, "liked")
    tag = make_tag(app_db, "liked tag")
    saved = taste_sources.update_sources(settings([album], [tag], ratings=True))
    assert saved["configured"] is True
    assert json.loads(app_db.get_setting(taste_sources.SETTING_KEY)) == saved["settings"]
    new_album = collection(app_db, "new archive")
    new_tag = make_tag(app_db, "new taxonomy")
    lucky.invalidate_profile_cache()
    loaded = taste_sources.get_sources()
    assert loaded["settings"] == saved["settings"]
    assert next(row for row in loaded["collections"] if row["id"] == new_album)["enabled"] is False
    assert next(row for row in loaded["tags"] if row["id"] == new_tag)["enabled"] is False


def test_collection_choice_changes_actual_profile_vectors(app_db):
    a, b = collection(app_db, "taste A"), collection(app_db, "archive B")
    for axis, album in ((0, a), (7, b)):
        for i in range(3):
            image = make_image(app_db, f"C:/vectors/{axis}/{i}.jpg", unit_vec(8, axis))
            collect(app_db, album, image)
    taste_sources.update_sources(settings([a]))
    first = lucky.build_profile()
    assert first["ready"] and first["signal_counts"] == {"collection": 3}
    np.testing.assert_allclose(first["centroids"], unit_vec(8, 0)[None, :])
    taste_sources.update_sources(settings([b]))
    second = lucky.build_profile()
    np.testing.assert_allclose(second["centroids"], unit_vec(8, 7)[None, :])
    assert "archive B" in second["clusters"][0]["label"]


def test_tag_choice_includes_video_positive_frames_and_ignores_negative_labels(app_db):
    good, taxonomy = make_tag(app_db, "good"), make_tag(app_db, "taxonomy")
    good_image = make_image(app_db, "C:/tag/good.jpg", unit_vec(8, 0))
    other_image = make_image(app_db, "C:/tag/other.jpg", unit_vec(8, 7))
    negative = make_image(app_db, "C:/tag/negative.jpg", unit_vec(8, 7))
    label(app_db, good_image, good)
    label(app_db, other_image, taxonomy)
    label(app_db, negative, good, -1)
    video = make_video(app_db, "C:/tag/video.mp4")
    make_video_frame(app_db, video, 1, unit_vec(8, 0))
    for ts in (1, 2):
        app_db.execute("INSERT INTO frame_labels(video_id,ts,tag_id,value,source,labeled_at) VALUES (?,?,?,?,?,?)",
                       (video, ts, good, 1, "batch", app_db.now()))
    taste_sources.update_sources(settings(tags=[good]))
    signals, _ = lucky._collect_signals()
    assert {(s["media"], s["id"]) for s in signals} == {("image", good_image), ("video", video)}
    profile = lucky.build_profile()
    assert profile["usable_signals"] == 2
    data = taste_sources.get_sources()
    row = next(row for row in data["tags"] if row["id"] == good)
    assert (row["image_count"], row["video_count"]) == (1, 1)


def test_rating_and_view_switches_control_only_their_signals(app_db):
    rated = make_image(app_db, "C:/switch/rated.jpg", unit_vec(8, 0))
    viewed = make_image(app_db, "C:/switch/viewed.jpg", unit_vec(8, 1))
    app_db.execute("UPDATE images SET rating=2 WHERE id=?", (rated,))
    app_db.execute("INSERT INTO media_views(media,media_id,source,created_at) VALUES ('image',?,'test',?)",
                   (viewed, app_db.now()))
    taste_sources.update_sources(settings(ratings=True))
    signals, _ = lucky._collect_signals()
    assert [(s["id"], s["kind"]) for s in signals] == [(rated, "rating")]
    taste_sources.update_sources(settings(views=True))
    signals, _ = lucky._collect_signals()
    assert [(s["id"], s["kind"]) for s in signals] == [(viewed, "view")]


def test_disabled_sources_never_resurrect_known_content_even_old_views(app_db, monkeypatch):
    album, tag = collection(app_db, "archive"), make_tag(app_db, "taxonomy")
    ids = [make_image(app_db, f"C:/known/{i}.jpg", unit_vec(12, i)) for i in range(8)]
    collect(app_db, album, ids[0])
    label(app_db, ids[1], tag)
    label(app_db, ids[2], tag, -1)
    label(app_db, ids[3], tag, 0)
    app_db.execute("UPDATE images SET rating=1 WHERE id=?", (ids[4],))
    app_db.execute("UPDATE images SET rating=-1 WHERE id=?", (ids[5],))
    for image, date in ((ids[6], "2020-01-01"), (ids[7], "2026-10-04")):
        app_db.execute("INSERT INTO media_views(media,media_id,source,created_at) VALUES ('image',?,'test',?)",
                       (image, date))
    video = make_video(app_db, "C:/known/video.mp4")
    make_video_frame(app_db, video, 0, unit_vec(12, 8))
    app_db.execute("INSERT INTO collection_video_items(collection_id,video_id,added_at) VALUES (?,?,?)",
                   (album, video, app_db.now()))
    fresh = make_image(app_db, "C:/fresh.jpg", unit_vec(12, 9))
    monkeypatch.setattr(lucky, "RECENT_VIEW_LIMIT", 1)
    taste_sources.update_sources(settings())
    page = lucky.lucky_page(limit=12, seed=3)
    assert page["profile"]["ready"] is False
    assert [(item["type"], item["id"]) for item in page["items"]] == [("image", fresh)]


def test_cache_tracks_source_provenance_rename_and_video_evidence(app_db):
    a, b = collection(app_db, "A"), collection(app_db, "B")
    for i in range(3):
        image = make_image(app_db, f"C:/reason/{i}.jpg", unit_vec(8, 0))
        collect(app_db, a, image)
        collect(app_db, b, image)
    taste_sources.update_sources(settings([a]))
    first = lucky.build_profile()
    assert lucky.build_profile() is first
    # Direct settings writes also invalidate via signature, without explicit cache clear.
    app_db.set_setting(taste_sources.SETTING_KEY, json.dumps(settings([b])))
    second = lucky.build_profile()
    assert second is not first and "B" in second["clusters"][0]["label"]
    app_db.execute("UPDATE collections SET name='Renamed' WHERE id=?", (b,))
    renamed = lucky.build_profile()
    assert renamed is not second and "Renamed" in renamed["clusters"][0]["label"]
    video = make_video(app_db, "C:/reason/v.mp4")
    make_video_frame(app_db, video, 0, unit_vec(8, 0))
    make_video_frame(app_db, video, 5, unit_vec(8, 7))
    app_db.execute("INSERT INTO collection_video_items(collection_id,video_id,evidence_ts,added_at) VALUES (?,?,?,?)",
                   (b, video, 0, app_db.now()))
    search.invalidate_video_cache()
    before = lucky.build_profile()
    app_db.execute("UPDATE collection_video_items SET evidence_ts=5 WHERE video_id=?", (video,))
    after = lucky.build_profile()
    assert after is not before
    assert not np.allclose(after["centroids"], before["centroids"])


def test_cache_tracks_new_exclusions_with_every_source_disabled(app_db):
    image = make_image(app_db, "C:/excluded/new.jpg", unit_vec(8, 0))
    tag = make_tag(app_db, "classification")
    taste_sources.update_sources(settings())
    before = lucky.build_profile()
    label(app_db, image, tag, -1)
    after = lucky.build_profile()
    assert after is not before
    assert ("image", image) in after["excluded"]


@pytest.mark.parametrize("patch", [
    {"collection_ids": [999]}, {"tag_ids": [True]}, {"tag_ids": ["1"]},
    {"collection_ids": [-1]}, {"collection_ids": [2**63]},
    {"ratings_enabled": "false"}, {"views_enabled": 1}, {"moments_enabled": "yes"}, {"extra": True},
])
def test_invalid_settings_do_not_mutate_saved_selection(app_db, patch):
    taste_sources.update_sources(settings())
    saved = app_db.get_setting(taste_sources.SETTING_KEY)
    with pytest.raises(ValueError):
        taste_sources.update_sources({**settings(), **patch})
    assert app_db.get_setting(taste_sources.SETTING_KEY) == saved


def test_corrupt_explicit_setting_does_not_restore_archival_inputs(app_db):
    collection(app_db, "archive")
    app_db.set_setting(taste_sources.SETTING_KEY, "not json")
    assert taste_sources.get_selection() == settings()
    assert taste_sources.get_sources()["configured"] is True


def test_source_settings_api_roundtrip(api_client, app_db):
    album = collection(app_db, "A")
    response = api_client.get("/api/lucky/sources")
    assert response.status_code == 200, response.text
    assert response.json()["configured"] is False
    payload = settings([album], ratings=True)
    saved = api_client.put("/api/lucky/sources", json=payload)
    assert saved.status_code == 200, saved.text
    assert saved.json()["settings"] == payload
    assert api_client.get("/api/lucky/sources").json()["settings"] == payload
    assert api_client.put("/api/lucky/sources", json={**payload, "views_enabled": "false"}).status_code == 400


def test_saved_selection_from_before_moments_keeps_them_off(app_db):
    """Allowlist semantics: a selection saved before moments existed must not turn them on."""
    old = {"collection_ids": [], "tag_ids": [], "ratings_enabled": True, "views_enabled": False}
    app_db.set_setting(taste_sources.SETTING_KEY, json.dumps(old))
    assert taste_sources.get_selection() == settings(ratings=True)
    # Older clients that PUT without the field are still accepted.
    assert taste_sources.update_sources(old)["settings"]["moments_enabled"] is False


def test_moments_are_taste_signals_with_their_exact_time(app_db, tmp_path):
    from app import video_bookmarks
    source = tmp_path / "m.mp4"
    source.write_bytes(b"original")
    vid = make_video(app_db, str(source))
    stat = source.stat()
    app_db.execute("UPDATE videos SET size=?, mtime=?, duration=60 WHERE id=?", (stat.st_size, stat.st_mtime, vid))
    first = video_bookmarks.save(vid, 12.5)
    second = video_bookmarks.save(vid, 40.25)
    for item in (first, second):
        video_bookmarks.update(vid, item["id"], revision=1, use_for_recommendation=True)
    taste_sources.update_sources(settings(moments=True))
    signals, _views = lucky._collect_signals()
    assert [(s["media"], s["id"], s["kind"], s["ts"]) for s in signals] == [
        ("video", vid, "moment", 12.5), ("video", vid, "moment", 40.25)]
    taste_sources.update_sources(settings())
    assert lucky._collect_signals()[0] == []
    # A replaced original no longer counts.
    taste_sources.update_sources(settings(moments=True))
    source.write_bytes(b"replaced with something else")
    assert lucky._collect_signals()[0] == []
