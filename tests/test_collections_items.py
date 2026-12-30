"""GET /api/collections/{id}/items — album browsing endpoint."""
from conftest import make_image, unit_vec


def test_collection_items_roundtrip(app_db, api_client):
    cid = api_client.post("/api/collections", json={"name": "測試相簿"}).json()["id"]
    a = make_image(app_db, "a.jpg", unit_vec(8, 0))
    b = make_image(app_db, "b.jpg", unit_vec(8, 1))
    api_client.post(f"/api/collections/{cid}/add", json={"image_ids": [a, b]})

    got = api_client.get(f"/api/collections/{cid}/items").json()
    assert got["name"] == "測試相簿"
    assert {it["id"] for it in got["items"]} == {a, b}

    api_client.post(f"/api/collections/{cid}/remove", json={"image_ids": [a]})
    got = api_client.get(f"/api/collections/{cid}/items").json()
    assert [it["id"] for it in got["items"]] == [b]

    # missing images are excluded from the album view
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (b,))
    assert api_client.get(f"/api/collections/{cid}/items").json()["items"] == []

    assert api_client.get("/api/collections/9999/items").status_code == 404


def test_collection_rename(app_db, api_client):
    cid = api_client.post("/api/collections", json={"name": "舊名稱"}).json()["id"]
    res = api_client.patch(f"/api/collections/{cid}/rename", json={"name": "新名稱"})
    assert res.status_code == 200
    assert res.json()["name"] == "新名稱"

    items = api_client.get(f"/api/collections/{cid}/items").json()
    assert items["name"] == "新名稱"

    # Empty name fails with 400
    bad = api_client.patch(f"/api/collections/{cid}/rename", json={"name": "   "})
    assert bad.status_code == 400

    # Colliding with another album name returns 409 (not 500) and keeps the original name.
    api_client.post("/api/collections", json={"name": "另一本"})
    clash = api_client.patch(f"/api/collections/{cid}/rename", json={"name": "另一本"})
    assert clash.status_code == 409
    assert api_client.get(f"/api/collections/{cid}/items").json()["name"] == "新名稱"


def test_membership_menu_does_not_evaluate_smart_albums(app_db, api_client, monkeypatch):
    """The Add to Album menu lists only manual albums, so it must not evaluate smart-album rules just to skip them."""
    from app import smart_albums
    manual = api_client.post("/api/collections", json={"name": "手動"}).json()["id"]
    api_client.post("/api/collections", json={"name": "智慧", "rule": {"name": "x"}})

    def boom(*_a, **_k):
        raise AssertionError("smart album evaluated")
    monkeypatch.setattr(smart_albums, "covers", boom)
    body = api_client.post("/api/collections/membership", json={"image_ids": []}).json()
    assert [c["id"] for c in body["collections"]] == [manual]

