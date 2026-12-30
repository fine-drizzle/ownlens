"""GET /api/tags/{id}/examples (Organize > tag detail "labeled examples" panel)
and single-row filtering on /api/tags/quality?tag_id=."""
from conftest import make_image, make_tag, unit_vec

import app.labels as labels

DIM = 8


def test_examples_split_by_value_newest_first(api_client, app_db):
    tag = make_tag(app_db, "旗袍")
    a = make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    b = make_image(app_db, "sub/b.jpg", unit_vec(DIM, 1))
    c = make_image(app_db, "c.jpg", unit_vec(DIM, 2))
    labels.record(a, tag, 1, source="detail")
    labels.batch_record([b], tag, 1, source="seed")
    labels.record(c, tag, -1, source="exclusive")

    r = api_client.get(f"/api/tags/{tag}/examples")
    assert r.status_code == 200, r.text
    body = r.json()
    pos_ids = [x["image_id"] for x in body["positive"]]
    assert set(pos_ids) == {a, b}
    assert pos_ids[0] == b          # ties within the same second sort by larger image_id (newer label) first
    assert {x["name"] for x in body["positive"]} == {"a.jpg", "b.jpg"}
    assert [x["image_id"] for x in body["negative"]] == [c]
    assert body["negative"][0]["source"] == "exclusive"


def test_examples_skip_missing_and_cleared(api_client, app_db):
    tag = make_tag(app_db, "制服")
    gone = make_image(app_db, "gone.jpg", unit_vec(DIM, 0))
    cleared = make_image(app_db, "cleared.jpg", unit_vec(DIM, 1))
    labels.record(gone, tag, 1, source="detail")
    labels.record(cleared, tag, 1, source="detail")
    labels.clear(cleared, tag, source="detail_clear")
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (gone,))

    body = api_client.get(f"/api/tags/{tag}/examples").json()
    assert body == {"positive": [], "negative": []}


def test_examples_respects_limit_and_404(api_client, app_db):
    tag = make_tag(app_db, "戶外")
    ids = [make_image(app_db, f"{i}.jpg", unit_vec(DIM, i % DIM)) for i in range(5)]
    labels.batch_record(ids, tag, 1, source="batch")

    assert len(api_client.get(f"/api/tags/{tag}/examples?limit=3").json()["positive"]) == 3
    assert api_client.get("/api/tags/99999/examples").status_code == 404


def test_quality_tag_id_filter(api_client, app_db):
    one = make_tag(app_db, "一")
    make_tag(app_db, "二")

    rows = api_client.get(f"/api/tags/quality?tag_id={one}").json()
    assert [r["id"] for r in rows] == [one]
    assert len(api_client.get("/api/tags/quality").json()) == 2
