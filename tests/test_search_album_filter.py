"""Search's album filter: ``collections=1,2`` scopes photos *and* videos to the
union of the albums (smart albums by their rule); ``collection_id`` is the old
single-album spelling."""

import app.collections as collections
from app import search, smart_albums
from conftest import make_image, make_video, make_video_frame, unit_vec


def _setup(app_db):
    app_db.set_setting("videos_enabled", "1")
    a = make_image(app_db, "trip/a.jpg", unit_vec(8, 0))
    b = make_image(app_db, "trip/b.jpg", unit_vec(8, 1))
    c = make_image(app_db, "home/c.jpg", unit_vec(8, 2))
    v_in = make_video(app_db, "C:/media/in.mp4")
    v_out = make_video(app_db, "C:/media/out.mp4")
    make_video_frame(app_db, v_in, 1.0, unit_vec(8, 3))
    make_video_frame(app_db, v_out, 1.0, unit_vec(8, 4))
    search.invalidate_video_cache()
    first = collections.create_collection("第一本")
    second = collections.create_collection("第二本")
    collections.add_to_collection(first, [a])
    collections.add_videos_to_collection(first, [v_in])
    collections.add_to_collection(second, [b])
    return {"a": a, "b": b, "c": c, "v_in": v_in, "v_out": v_out,
            "first": first, "second": second}


def _refs(result):
    return {("video", it["video_id"]) if it["type"] == "video" else ("image", it["id"])
            for it in result["items"]}


def test_album_filter_keeps_album_videos(app_db):
    s = _setup(app_db)
    got = _refs(search.search(collection_ids=[s["first"]]))
    assert got == {("image", s["a"]), ("video", s["v_in"])}


def test_multiple_albums_are_a_union(app_db):
    s = _setup(app_db)
    got = _refs(search.search(collection_ids=[s["first"], s["second"]], media="photo"))
    assert got == {("image", s["a"]), ("image", s["b"])}


def test_album_without_videos_shows_no_videos(app_db):
    s = _setup(app_db)
    got = _refs(search.search(collection_ids=[s["second"]]))
    assert got == {("image", s["b"])}


def test_legacy_collection_id_merges_with_collections(app_db, api_client):
    s = _setup(app_db)
    got = _refs(api_client.get(
        f"/api/search?collection_id={s['first']}&collections={s['second']}&media=photo").json())
    assert got == {("image", s["a"]), ("image", s["b"])}


def test_smart_album_scopes_by_rule(app_db, api_client):
    s = _setup(app_db)
    smart = collections.create_collection("旅行", smart_albums.parse_rule({"name": "trip/"}))
    got = _refs(api_client.get(f"/api/search?collections={smart}&media=photo").json())
    assert got == {("image", s["a"]), ("image", s["b"])}


def test_smart_album_scope_is_not_capped_by_the_card_limit(app_db, monkeypatch):
    # MAX_MEMBERS caps rendered cards; as a search scope only IDs are fetched, so all members count.
    s = _setup(app_db)
    smart = collections.create_collection("旅行", smart_albums.parse_rule({"name": "trip/"}))
    monkeypatch.setattr(smart_albums, "MAX_MEMBERS", 1)
    result = search.search(collection_ids=[smart], media="photo")
    assert {it["id"] for it in result["items"]} == {s["a"], s["b"]}
    assert result["warnings"] == []
