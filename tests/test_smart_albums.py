"""Smart albums (legacy/docs/WORK-2026-09-UI-V2.md D-6): a collection whose members
are a saved rule, evaluated on every read."""

import datetime as dt

import pytest

import app.collections as collections
from app import nudenet_index as ni, smart_albums
from conftest import make_image, unit_vec
from tests.test_search_exposure_filter import NUDE, DRESSED, _verdict
from tests.test_search_person_count import _add_people


@pytest.fixture
def library(app_db):
    this_year = dt.date.today().year
    beach = make_image(app_db, "trip/beach.jpg", unit_vec(6, 0), mtime=100)
    beach2 = make_image(app_db, "trip/beach-2.jpg", unit_vec(6, 1), mtime=300)
    old = make_image(app_db, "old/beach-1999.jpg", unit_vec(6, 2), mtime=200)
    nude = make_image(app_db, "private/nude.jpg", unit_vec(6, 3))
    app_db.execute("UPDATE images SET taken_at=? WHERE id=?", (f"{this_year}-03-01T10:00:00", beach))
    app_db.execute("UPDATE images SET taken_at=? WHERE id=?", (f"{this_year}-06-01T10:00:00", beach2))
    app_db.execute("UPDATE images SET taken_at=? WHERE id=?", ("1999-06-01T10:00:00", old))
    for image_id in (beach, nude):
        _add_people(app_db, image_id, 1)
    _verdict(app_db, ni.SCOPE_IMAGE, beach, DRESSED)
    _verdict(app_db, ni.SCOPE_IMAGE, nude, NUDE)
    return {"beach": beach, "beach2": beach2, "old": old, "nude": nude}


def _ids(items):
    return [it["id"] for it in items]


def test_rule_validation():
    with pytest.raises(smart_albums.RuleError, match="至少要有一個條件"):
        smart_albums.parse_rule({})
    with pytest.raises(smart_albums.RuleError, match="至少要有一個條件"):
        smart_albums.parse_rule({"media": "video"})          # a view, not an album
    with pytest.raises(smart_albums.RuleError):
        smart_albums.parse_rule({"q": "sunset"})             # ranking, not selecting
    with pytest.raises(smart_albums.RuleError):
        smart_albums.parse_rule({"nudity": ["naked"]})
    with pytest.raises(smart_albums.RuleError):
        smart_albums.parse_rule({"date": {"mode": "range", "from": "not a date"}})
    rule = smart_albums.parse_rule('{"name": "  beach ", "tags": [3, 3, 4]}')
    assert rule.name == "beach" and rule.tags == [3, 4]


def test_this_year_is_relative_to_today():
    rule = smart_albums.parse_rule({"date": {"mode": "this_year"}})
    assert rule.date_bounds(dt.date(2031, 2, 3)) == ("2031-01-01", None)
    rule = smart_albums.parse_rule({"date": {"mode": "last_days", "days": 10}})
    assert rule.date_bounds(dt.date(2031, 2, 3)) == ("2031-01-24", None)
    rule = smart_albums.parse_rule({"date": {"mode": "range", "from": "2020-01-01", "to": "2020-12-31"}})
    assert rule.date_bounds() == ("2020-01-01", "2020-12-31T23:59:59")


def test_smart_album_members_follow_the_rule_newest_first(app_db, library):
    L = library
    rule = smart_albums.parse_rule({"name": "beach", "date": {"mode": "this_year"}})
    album = collections.create_collection("今年的海邊", rule)
    assert _ids(collections.collection_items(album)) == [L["beach2"], L["beach"]]

    # A photo that starts matching joins without anyone touching the album.
    app_db.execute("UPDATE images SET taken_at=? WHERE id=?",
                   (f"{dt.date.today().year}-01-02T00:00:00", L["old"]))
    assert _ids(collections.collection_items(album)) == [L["beach2"], L["beach"], L["old"]]

    row = next(c for c in collections.list_collections() if c["id"] == album)
    assert row["smart"] is True and row["count"] == 3
    assert [c["id"] for c in row["covers"]] == [L["beach2"], L["beach"], L["old"]]
    assert row["rule_text"] == "今年 AND 檔名含「beach」"
    assert row["recommendations_enabled"] is False


def test_nudity_and_person_rules(app_db, library):
    L = library
    safe = collections.create_collection("安全", smart_albums.parse_rule({"nudity": ["none"]}))
    assert _ids(collections.collection_items(safe)) == [L["beach"]]
    people = collections.create_collection("一個人", smart_albums.parse_rule({"person_count": "1"}))
    assert set(_ids(collections.collection_items(people))) == {L["beach"], L["nude"]}


def test_library_search_scopes_to_a_smart_album(app_db, library):
    from app import search
    L = library
    album = collections.create_collection("海邊", smart_albums.parse_rule({"name": "beach"}))
    got = {it["id"] for it in search.search(collection_id=album, media="photo")["items"]}
    assert got == {L["beach"], L["beach2"], L["old"]}


def test_manual_albums_are_unchanged(app_db, library):
    L = library
    album = collections.create_collection("手動")
    collections.add_to_collection(album, [L["old"]])
    row = next(c for c in collections.list_collections() if c["id"] == album)
    assert row["smart"] is False and row["count"] == 1
    assert _ids(collections.collection_items(album)) == [L["old"]]


def test_api_smart_album_lifecycle(api_client, app_db, library):
    L = library
    preview = api_client.post("/api/smart-albums/preview", json={"rule": {"name": "beach"}})
    assert preview.status_code == 200 and preview.json()["count"] == 3
    assert api_client.post("/api/smart-albums/preview", json={"rule": {}}).status_code == 400

    created = api_client.post("/api/collections", json={"name": "海邊", "rule": {"name": "beach"}})
    assert created.status_code == 200 and created.json()["smart"] is True
    album = created.json()["id"]

    detail = api_client.get(f"/api/collections/{album}/items").json()
    assert detail["smart"] is True and detail["total"] == 3 and detail["recommendation"] is None
    assert detail["rule"]["name"] == "beach"

    # Contents come from the rule: adding, removing and recommendations refuse.
    assert api_client.post(f"/api/collections/{album}/add", json={"image_ids": [L["nude"]]}).status_code == 409
    assert api_client.post(f"/api/collections/{album}/remove", json={"image_ids": [L["beach"]]}).status_code == 409
    assert api_client.patch(f"/api/collections/{album}/recommendation-settings",
                            json={"enabled": True}).status_code == 409

    # Editing the rule changes the members.
    changed = api_client.put(f"/api/collections/{album}/rule",
                             json={"rule": {"name": "beach", "date": {"mode": "this_year"}}})
    assert changed.status_code == 200
    assert api_client.get(f"/api/collections/{album}/items").json()["total"] == 2

    # The add-to-album menu only offers manual albums.
    manual = api_client.post("/api/collections", json={"name": "手動"}).json()["id"]
    menu = api_client.post("/api/collections/membership", json={"image_ids": [L["beach"]]}).json()
    assert [c["id"] for c in menu["collections"]] == [manual]
    assert api_client.put(f"/api/collections/{manual}/rule", json={"rule": {"name": "x"}}).status_code == 409
