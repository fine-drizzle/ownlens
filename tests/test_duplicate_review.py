"""Conservative duplicate cleanup classification."""
from app import duplicate_review


def _add_image(db, path, content_hash, size=100, width=100, height=100):
    return db.execute(
        "INSERT INTO images(path, size, mtime, width, height, indexed_at, "
        "content_hash, missing) VALUES (?,?,?,?,?,?,?,0)",
        (path, size, 0.0, width, height, db.now(), content_hash))


def test_same_hash_cluster_is_exact_and_hash_is_not_returned(app_db, monkeypatch):
    first = _add_image(app_db, "missing-first.jpg", "same-file-hash", size=200)
    second = _add_image(app_db, "missing-second.jpg", "same-file-hash", size=100)
    monkeypatch.setattr(duplicate_review.search, "duplicate_groups",
                        lambda: [[first, second]])

    result = duplicate_review.list_groups()

    assert result["groups"] == [{
        "classification": "exact",
        "items": [
            {"id": first, "path": "missing-first.jpg", "name": "missing-first.jpg",
             "width": 100, "height": 100, "size": 200},
            {"id": second, "path": "missing-second.jpg", "name": "missing-second.jpg",
             "width": 100, "height": 100, "size": 100},
        ],
        "exact_clusters": [[first, second]],
    }]
    assert "content_hash" not in result["groups"][0]["items"][0]


def test_duplicate_review_api_returns_structured_groups(api_client, app_db, monkeypatch):
    first = _add_image(app_db, "api-a.jpg", "api-exact")
    second = _add_image(app_db, "api-b.jpg", "api-exact")
    monkeypatch.setattr(duplicate_review.search, "duplicate_groups",
                        lambda: [[first, second]])

    response = api_client.get("/api/duplicate-review")

    assert response.status_code == 200
    group = response.json()["groups"][0]
    assert group["classification"] == "exact"
    assert group["exact_clusters"] == [[first, second]]
    assert [item["id"] for item in group["items"]] == [first, second]


def test_visual_group_with_variants_only_exposes_exact_subcluster(app_db, monkeypatch):
    exact_a = _add_image(app_db, "a.jpg", "hash-a", size=300)
    exact_b = _add_image(app_db, "b.jpg", "hash-a", size=200)
    edited = _add_image(app_db, "edited.jpg", "hash-edited", size=400)
    unhashed = _add_image(app_db, "not-yet-hashed.jpg", None, size=500)
    # Search's ordering puts its recommended keeper first. The review service
    # preserves that ordering inside the exact cluster for the UI default.
    monkeypatch.setattr(duplicate_review.search, "duplicate_groups",
                        lambda: [[edited, exact_a, exact_b, unhashed]])

    group = duplicate_review.list_groups()["groups"][0]

    assert group["classification"] == "similar"
    assert [item["id"] for item in group["items"]] == [edited, exact_a, exact_b, unhashed]
    assert group["exact_clusters"] == [[exact_a, exact_b]]


def test_unhashed_visual_matches_are_never_exact_candidates(app_db, monkeypatch):
    first = _add_image(app_db, "same-size-a.jpg", None)
    second = _add_image(app_db, "same-size-b.jpg", "")
    monkeypatch.setattr(duplicate_review.search, "duplicate_groups",
                        lambda: [[first, second]])

    group = duplicate_review.list_groups()["groups"][0]

    assert group["classification"] == "similar"
    assert group["exact_clusters"] == []


def test_stale_stored_hash_does_not_trash_changed_copy(app_db, tmp_path):
    keeper_path = tmp_path / "keeper.bin"
    copy_path = tmp_path / "changed.bin"
    keeper_path.write_bytes(b"original keeper bytes")
    copy_path.write_bytes(b"externally edited copy")
    keeper = _add_image(app_db, str(keeper_path), "stale-same-hash")
    copy = _add_image(app_db, str(copy_path), "stale-same-hash")

    result = duplicate_review.trash_exact_copies([
        {"keeper_id": keeper, "copy_ids": [copy]},
    ])

    assert result["requested"] == [copy]
    assert result["trashed"] == []
    assert result["failed"] == [{
        "id": copy,
        "error": "檔案內容目前與保留項目不同，未移除",
    }]
    assert keeper_path.is_file()
    assert copy_path.is_file()


def test_exact_copy_endpoint_protects_selected_keeper(app_db, tmp_path):
    keeper_path = tmp_path / "keeper.bin"
    keeper_path.write_bytes(b"same current bytes")
    keeper = _add_image(app_db, str(keeper_path), "stored-hash")

    result = duplicate_review.trash_exact_copies([
        {"keeper_id": keeper, "copy_ids": [keeper]},
    ])

    assert result["trashed"] == []
    assert result["failed"] == [{
        "id": keeper,
        "error": "此項目目前是保留項目，未移除",
    }]
    assert keeper_path.is_file()


def test_exact_copy_api_uses_fresh_hash_validation(api_client, app_db, tmp_path):
    keeper_path = tmp_path / "api-keeper.bin"
    copy_path = tmp_path / "api-copy.bin"
    keeper_path.write_bytes(b"current keeper bytes")
    copy_path.write_bytes(b"stale indexed copy bytes")
    keeper = _add_image(app_db, str(keeper_path), "same-stored-hash")
    copy = _add_image(app_db, str(copy_path), "same-stored-hash")

    response = api_client.post("/api/duplicate-review/trash-exact", json={
        "groups": [{"keeper_id": keeper, "copy_ids": [copy]}],
    })

    assert response.status_code == 200
    assert response.json()["requested"] == [copy]
    assert response.json()["trashed"] == []
    assert response.json()["failed"][0]["id"] == copy
    assert copy_path.is_file()


def test_exact_copy_endpoint_reports_partial_revalidation_and_trash(app_db, tmp_path):
    keeper_path = tmp_path / "keeper.bin"
    matching_path = tmp_path / "matching.bin"
    changed_path = tmp_path / "changed.bin"
    keeper_path.write_bytes(b"same current bytes")
    matching_path.write_bytes(b"same current bytes")
    changed_path.write_bytes(b"different current bytes")
    keeper = _add_image(app_db, str(keeper_path), "stale-same-hash")
    matching = _add_image(app_db, str(matching_path), "stale-same-hash")
    changed = _add_image(app_db, str(changed_path), "stale-same-hash")

    result = duplicate_review.trash_exact_copies([
        {"keeper_id": keeper, "copy_ids": [matching, changed]},
    ])

    assert result["requested"] == [matching, changed]
    assert result["requested_count"] == 2
    assert result["trashed"] == [matching]
    assert result["failed"] == [{
        "id": changed,
        "error": "檔案內容目前與保留項目不同，未移除",
    }]
    assert keeper_path.is_file()
    assert not matching_path.exists()
    assert changed_path.is_file()
