"""PATCH /api/tags/{id}, rename-group, filter-presets."""
from conftest import make_tag


def test_patch_tag_rename_and_move_group(app_db, api_client, monkeypatch):
    import app.classifiers as classifiers
    calls = []
    monkeypatch.setattr(classifiers.jobs, "enqueue",
                        lambda kind, payload=None: calls.append(kind))
    import app.main as main
    monkeypatch.setattr(main.jobs, "enqueue",
                        lambda kind, payload=None: calls.append(kind))
    tag_id = make_tag(app_db, "舊名")

    r = api_client.patch(f"/api/tags/{tag_id}", json={"name": "新名", "group": "衣著"})

    assert r.status_code == 200
    row = app_db.query("SELECT name, group_name FROM tags WHERE id=?", (tag_id,))[0]
    assert row["name"] == "新名" and row["group_name"] == "衣著"
    assert "rescore_all" in calls   # rename shifts the zero-shot prior

    r2 = api_client.patch(f"/api/tags/{tag_id}", json={"group": ""})
    assert r2.status_code == 200
    assert app_db.query("SELECT group_name FROM tags WHERE id=?", (tag_id,))[0]["group_name"] is None


def test_patch_tag_404_and_empty_name(app_db, api_client):
    assert api_client.patch("/api/tags/9999", json={"name": "x"}).status_code == 404
    tag_id = make_tag(app_db, "t")
    assert api_client.patch(f"/api/tags/{tag_id}", json={"name": "  "}).status_code == 400


def test_create_tag_rejects_non_semantic_feature_space(app_db, api_client):
    r = api_client.post("/api/tags", json={"name": "姿態測試", "feature_space": "pose"})
    assert r.status_code == 400
    assert r.json()["detail"] == "feature_space must be 'semantic'"
    assert app_db.query("SELECT 1 FROM tags WHERE name=?", ("姿態測試",)) == []


def test_rename_group_moves_all_tags(app_db, api_client):
    a = make_tag(app_db, "a")
    b = make_tag(app_db, "b")
    app_db.execute("UPDATE tags SET group_name='衣著' WHERE id IN (?,?)", (a, b))

    r = api_client.post("/api/tags/rename-group", json={"old": "衣著", "new": "服裝"})

    assert r.status_code == 200 and r.json()["count"] == 2
    rows = app_db.query("SELECT group_name FROM tags WHERE id IN (?,?)", (a, b))
    assert all(x["group_name"] == "服裝" for x in rows)


def test_filter_presets_roundtrip(app_db, api_client):
    cfg = {"filters": {"3": "and"}, "threshold": 0.5, "alpha": 0.7, "media": "photo"}
    assert api_client.post("/api/filter-presets",
                           json={"name": "角色A", "config": cfg}).status_code == 200
    got = api_client.get("/api/filter-presets").json()
    assert got == [{"name": "角色A", "config": cfg}]
    # same-name save replaces
    api_client.post("/api/filter-presets", json={"name": "角色A", "config": {"media": "all"}})
    assert len(api_client.get("/api/filter-presets").json()) == 1
    assert api_client.delete("/api/filter-presets/%E8%A7%92%E8%89%B2A").status_code == 200
    assert api_client.get("/api/filter-presets").json() == []
