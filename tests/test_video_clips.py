"""Clip bookmarks extend saved moments without coupling them to sampled frames."""
import pytest

from test_video_bookmarks import make_original_video
from app import models, video, video_bookmarks
from conftest import make_video_frame, unit_vec


def _create_bookmark(api_client, video_id, ts=5.0, label="bookmark"):
    response = api_client.post(f"/api/videos/{video_id}/bookmarks", json={
        "ts": ts, "label": label,
    })
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _get_item(api_client, video_id, bookmark_id):
    response = api_client.get(f"/api/videos/{video_id}/bookmarks")
    assert response.status_code == 200, response.text
    return next(item for item in response.json()["items"] if item["id"] == bookmark_id)


def _patch_clip(api_client, video_id, bookmark_id, *, start_ms, end_ms,
                revision, **fields):
    return api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}",
        json={"start_ms": start_ms, "end_ms": end_ms,
              "revision": revision, **fields},
    )


def _assert_range_fields(item, *, anchor_ms, start_ms, end_ms, kind):
    assert item["anchor_ms"] == anchor_ms
    assert item["ts_ms"] == anchor_ms
    assert item["start_ms"] == start_ms
    assert item["end_ms"] == end_ms
    assert item["kind"] == kind
    assert isinstance(item["revision"], int)
    assert item["revision"] >= 1
    assert isinstance(item["use_for_recommendation"], bool)
    assert item["preference_status"] in {"saved_only", "pending", "ready", "stale"}


def test_point_compatibility_clip_round_trip_and_no_side_effect_rows(
        app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id, ts=5.0, label="jump")

    item = _get_item(api_client, video_id, bookmark_id)
    _assert_range_fields(item, anchor_ms=5000, start_ms=None, end_ms=None, kind="point")
    assert item["revision"] == 1
    assert item["use_for_recommendation"] is False
    assert item["preference_status"] == "saved_only"

    # Existing callers may continue to rename or nudge moments without a revision.
    path = f"/api/videos/{video_id}/bookmarks/{bookmark_id}"
    initial_revision = item["revision"]
    renamed = api_client.patch(path, json={"label": "peak"})
    assert renamed.status_code == 200, renamed.text
    after_rename = _get_item(api_client, video_id, bookmark_id)
    assert after_rename["revision"] > initial_revision
    moved = api_client.patch(path, json={"ts": 5.25})
    assert moved.status_code == 200, moved.text
    item = _get_item(api_client, video_id, bookmark_id)
    assert item["label"] == "peak"
    _assert_range_fields(item, anchor_ms=5250, start_ms=None, end_ms=None, kind="point")
    assert item["revision"] > after_rename["revision"]

    before_clip_revision = item["revision"]
    clip = _patch_clip(api_client, video_id, bookmark_id,
                       start_ms=3000, end_ms=8000, revision=item["revision"],
                       use_for_recommendation=True)
    assert clip.status_code == 200, clip.text
    item = _get_item(api_client, video_id, bookmark_id)
    _assert_range_fields(item, anchor_ms=5250, start_ms=3000, end_ms=8000, kind="clip")
    assert item["revision"] > before_clip_revision
    assert item["use_for_recommendation"] is True
    assert item["preference_status"] == "pending"

    # The library-wide view carries the same clip metadata.
    global_response = api_client.get("/api/video-bookmarks")
    assert global_response.status_code == 200, global_response.text
    global_item = next(row for row in global_response.json()["items"]
                       if row["id"] == bookmark_id)
    for key in ("anchor_ms", "ts_ms", "start_ms", "end_ms", "kind", "revision",
                "use_for_recommendation", "preference_status"):
        assert global_item[key] == item[key]

    # These choices are stored as bookmarks; they do not synthesize other signals.
    for table in ("frame_labels", "collection_video_items", "media_views"):
        assert not app_db.query(f"SELECT * FROM {table}")


def test_clip_range_can_be_cleared_with_both_nulls(app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id)
    item = _get_item(api_client, video_id, bookmark_id)
    response = _patch_clip(api_client, video_id, bookmark_id,
                           start_ms=1000, end_ms=9000, revision=item["revision"])
    assert response.status_code == 200, response.text

    item = _get_item(api_client, video_id, bookmark_id)
    clear = _patch_clip(api_client, video_id, bookmark_id,
                        start_ms=None, end_ms=None, revision=item["revision"],
                        use_for_recommendation=False)
    assert clear.status_code == 200, clear.text
    item = _get_item(api_client, video_id, bookmark_id)
    _assert_range_fields(item, anchor_ms=5000, start_ms=None, end_ms=None, kind="point")
    assert item["use_for_recommendation"] is False
    assert item["preference_status"] == "saved_only"


@pytest.mark.parametrize("range_patch, expected_status", [
    ({"start_ms": -1, "end_ms": 6000}, 400),       # before the video
    ({"start_ms": 4000, "end_ms": 30001}, 400),    # after its duration
    ({"start_ms": 6000, "end_ms": 7000}, 400),     # starts after the anchor
    ({"start_ms": 3000, "end_ms": 4000}, 400),     # ends before the anchor
    ({"start_ms": 5000, "end_ms": 5000}, 400),     # zero length
    ({"start_ms": 4000}, 400),                      # unpaired endpoint
    ({"start_ms": None, "end_ms": 6000}, 400),     # partial clear
    ({"start_ms": 2000.5, "end_ms": 7000}, 422),   # strict integer milliseconds
])
def test_invalid_clip_ranges_are_rejected_without_mutation(
        app_db, api_client, tmp_path, range_patch, expected_status):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id)
    before = _get_item(api_client, video_id, bookmark_id)
    response = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}",
        json={**range_patch, "revision": before["revision"]},
    )
    assert response.status_code == expected_status, response.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["start_ms"] is None and after["end_ms"] is None
    assert after["revision"] == before["revision"]


def test_new_clip_fields_require_revision_but_legacy_point_patch_does_not(
        app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id)
    path = f"/api/videos/{video_id}/bookmarks/{bookmark_id}"

    missing_revision = api_client.patch(path, json={"start_ms": 2000, "end_ms": 8000})
    assert missing_revision.status_code == 409, missing_revision.text
    missing_opt_in_revision = api_client.patch(path, json={"use_for_recommendation": True})
    assert missing_opt_in_revision.status_code == 409, missing_opt_in_revision.text
    legacy = api_client.patch(path, json={"label": "legacy rename", "ts": 5.1})
    assert legacy.status_code == 200, legacy.text
    item = _get_item(api_client, video_id, bookmark_id)
    assert item["label"] == "legacy rename" and item["anchor_ms"] == 5100


def test_stale_concurrent_clip_editor_gets_conflict(app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id)
    revision = _get_item(api_client, video_id, bookmark_id)["revision"]

    first = _patch_clip(api_client, video_id, bookmark_id,
                        start_ms=3000, end_ms=7000, revision=revision)
    assert first.status_code == 200, first.text
    second = _patch_clip(api_client, video_id, bookmark_id,
                         start_ms=2000, end_ms=8000, revision=revision)
    assert second.status_code == 409, second.text

    item = _get_item(api_client, video_id, bookmark_id)
    assert item["start_ms"] == 3000 and item["end_ms"] == 7000
    assert item["revision"] > revision


def test_unknown_duration_rejects_clip_range(app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=None)
    bookmark_id = _create_bookmark(api_client, video_id)
    item = _get_item(api_client, video_id, bookmark_id)
    response = _patch_clip(api_client, video_id, bookmark_id,
                           start_ms=1000, end_ms=9000, revision=item["revision"])
    assert response.status_code == 400, response.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["kind"] == "point" and after["start_ms"] is None and after["end_ms"] is None


def test_overlapping_clips_keep_distinct_bookmark_ids(app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    other_video_id, _other_source = make_original_video(
        app_db, tmp_path, name="other.mp4", duration=30)
    first_id = _create_bookmark(api_client, video_id, ts=5.0, label="first")
    second_id = _create_bookmark(api_client, video_id, ts=6.0, label="second")
    first_revision = _get_item(api_client, video_id, first_id)["revision"]
    second_revision = _get_item(api_client, video_id, second_id)["revision"]

    first = _patch_clip(api_client, video_id, first_id,
                        start_ms=3000, end_ms=7000, revision=first_revision)
    second = _patch_clip(api_client, video_id, second_id,
                         start_ms=4000, end_ms=8000, revision=second_revision)
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    items = video_bookmarks.list_bookmarks(video_id)["items"]
    by_id = {item["id"]: item for item in items}
    assert by_id[first_id]["kind"] == by_id[second_id]["kind"] == "clip"
    assert (by_id[first_id]["start_ms"], by_id[first_id]["end_ms"]) == (3000, 7000)
    assert (by_id[second_id]["start_ms"], by_id[second_id]["end_ms"]) == (4000, 8000)
    wrong_video_delete = api_client.delete(
        f"/api/videos/{other_video_id}/bookmarks/{first_id}")
    assert wrong_video_delete.status_code == 404
    assert any(item["id"] == first_id for item in video_bookmarks.list_bookmarks(video_id)["items"])


def test_source_replacement_rejects_clip_edit_and_preserves_saved_fields(
        app_db, api_client, tmp_path):
    video_id, source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id)
    item = _get_item(api_client, video_id, bookmark_id)
    saved = _patch_clip(api_client, video_id, bookmark_id,
                        start_ms=2000, end_ms=9000, revision=item["revision"],
                        use_for_recommendation=True)
    assert saved.status_code == 200, saved.text
    before = _get_item(api_client, video_id, bookmark_id)
    source.write_bytes(b"replacement original with a different fingerprint")

    rejected = _patch_clip(api_client, video_id, bookmark_id,
                           start_ms=2500, end_ms=8500, revision=before["revision"])
    assert rejected.status_code == 409, rejected.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["stale"] is True
    assert after["start_ms"] == before["start_ms"] == 2000
    assert after["end_ms"] == before["end_ms"] == 9000
    assert after["revision"] == before["revision"]
    assert after["use_for_recommendation"] is True
    assert after["preference_status"] == "stale"


def test_rebind_confirmation_rejects_source_changed_after_preview(
        app_db, api_client, tmp_path, monkeypatch):
    video_id, source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id, label="keep this")
    item = _get_item(api_client, video_id, bookmark_id)
    clip = _patch_clip(api_client, video_id, bookmark_id,
                       start_ms=3000, end_ms=8000, revision=item["revision"],
                       use_for_recommendation=True)
    assert clip.status_code == 200, clip.text
    _seed_moment_feature(app_db, bookmark_id)
    before = _get_item(api_client, video_id, bookmark_id)
    source.write_bytes(b"first replacement source")
    monkeypatch.setattr(video, "probe", lambda _path: {"duration": 30})

    preview = api_client.get(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}/source-preview")
    assert preview.status_code == 200, preview.text
    preview_data = preview.json()
    assert preview_data["revision"] == before["revision"]
    assert preview_data["source_signature"] != before["source_signature"]

    # A second replacement after the user inspected the preview must require a
    # fresh preview; the old clip and opt-in remain untouched.
    source.write_bytes(b"second replacement has a different fingerprint")
    response = api_client.post(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}/rebind",
        json={"revision": preview_data["revision"],
              "source_signature": preview_data["source_signature"]},
    )
    assert response.status_code == 409, response.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["revision"] == before["revision"]
    assert after["start_ms"] == 3000 and after["end_ms"] == 8000
    assert after["use_for_recommendation"] is True
    assert after["label"] == "keep this" and after["anchor_ms"] == 5000


def test_confirmed_rebind_previews_current_source_and_resets_clip_intent(
        app_db, api_client, tmp_path, monkeypatch):
    video_id, source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id, label="preserve label")
    item = _get_item(api_client, video_id, bookmark_id)
    clip = _patch_clip(api_client, video_id, bookmark_id,
                       start_ms=2500, end_ms=9000, revision=item["revision"],
                       use_for_recommendation=True)
    assert clip.status_code == 200, clip.text
    _seed_moment_feature(app_db, bookmark_id)
    before = _get_item(api_client, video_id, bookmark_id)
    source.write_bytes(b"replacement to confirm")

    probes = []
    monkeypatch.setattr(video, "probe", lambda path: probes.append(path) or {"duration": 30})
    extracted = []

    def fake_extract(path, ts, max_side, quality):
        extracted.append((path, ts, max_side, quality))
        return b"synthetic-jpeg"

    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", fake_extract)
    base = f"/api/videos/{video_id}/bookmarks/{bookmark_id}"
    preview = api_client.get(f"{base}/source-preview")
    assert preview.status_code == 200, preview.text
    preview_data = preview.json()
    image = api_client.get(preview_data["preview_url"])
    assert image.status_code == 200 and image.content == b"synthetic-jpeg"
    assert image.headers["cache-control"] == "private, no-store"
    assert extracted == [(str(source), 5.0, 640, 3)]
    assert probes

    confirmed = api_client.post(f"{base}/rebind", json={
        "revision": preview_data["revision"],
        "source_signature": preview_data["source_signature"],
    })
    assert confirmed.status_code == 200, confirmed.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["id"] == bookmark_id
    assert after["label"] == "preserve label" and after["anchor_ms"] == 5000
    assert after["start_ms"] is None and after["end_ms"] is None
    assert after["use_for_recommendation"] is False
    assert after["preference_status"] == "saved_only"
    assert after["revision"] == before["revision"] + 1
    assert after["source_signature"] == preview_data["source_signature"]
    assert after["stale"] is False
    # Rebinding clears the opt-in, so the moment's frame no longer counts as a preference.
    assert video_bookmarks.moment_feature(bookmark_id) is None


def test_rebind_preview_rejects_anchor_beyond_replacement_duration(
        app_db, api_client, tmp_path, monkeypatch):
    video_id, source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id, label="keep anchor")
    item = _get_item(api_client, video_id, bookmark_id)
    clip = _patch_clip(api_client, video_id, bookmark_id,
                       start_ms=2000, end_ms=9000, revision=item["revision"],
                       use_for_recommendation=True)
    assert clip.status_code == 200, clip.text
    before = _get_item(api_client, video_id, bookmark_id)
    source.write_bytes(b"replacement shorter than saved anchor")
    monkeypatch.setattr(video, "probe", lambda _path: {"duration": 4.999})

    base = f"/api/videos/{video_id}/bookmarks/{bookmark_id}"
    preview = api_client.get(f"{base}/source-preview")
    assert preview.status_code == 400, preview.text
    rejected = api_client.post(f"{base}/rebind", json={
        "revision": before["revision"], "source_signature": before["source_signature"],
    })
    assert rejected.status_code == 400, rejected.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["revision"] == before["revision"]
    assert after["anchor_ms"] == 5000
    assert after["start_ms"] == 2000 and after["end_ms"] == 9000
    assert after["use_for_recommendation"] is True


def test_rebind_preview_handles_missing_original_without_losing_moment(
        app_db, api_client, tmp_path, monkeypatch):
    video_id, source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id, label="orphaned moment")
    before = _get_item(api_client, video_id, bookmark_id)
    source.unlink()
    monkeypatch.setattr(video, "probe", lambda _path: pytest.fail("missing source must not be probed"))

    base = f"/api/videos/{video_id}/bookmarks/{bookmark_id}"
    preview = api_client.get(f"{base}/source-preview")
    assert preview.status_code == 400, preview.text
    rejected = api_client.post(f"{base}/rebind", json={
        "revision": before["revision"], "source_signature": before["source_signature"],
    })
    assert rejected.status_code == 400, rejected.text
    after = _get_item(api_client, video_id, bookmark_id)
    assert after["id"] == bookmark_id and after["label"] == "orphaned moment"
    assert after["anchor_ms"] == before["anchor_ms"]
    assert after["revision"] == before["revision"]
    assert after["stale"] is True and after["unavailable"] is True


def _seed_moment_feature(db, bookmark_id):
    """The searchable frame moment_sync would build at the moment's time."""
    row = db.query("SELECT video_id, ts_ms FROM video_bookmarks WHERE id=?", (bookmark_id,))[0]
    make_video_frame(db, row["video_id"], row["ts_ms"] / 1000.0, unit_vec(4, 0),
                     model=models.primary_model())


def test_moment_feature_follows_its_frame_and_the_opt_in(app_db, api_client, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark_id = _create_bookmark(api_client, video_id)
    item = _get_item(api_client, video_id, bookmark_id)
    enabled = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}",
        json={"use_for_recommendation": True, "revision": item["revision"]},
    )
    assert enabled.status_code == 200, enabled.text
    assert _get_item(api_client, video_id, bookmark_id)["preference_status"] == "pending"

    _seed_moment_feature(app_db, bookmark_id)
    ready = _get_item(api_client, video_id, bookmark_id)
    assert ready["preference_status"] == "ready" and ready["actual_ts"] == 5.0

    # Moved away from that frame: pending again until the background pass builds one,
    # never a farther frame standing in for the moment.
    moved = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}", json={"ts": 6.0})
    assert moved.status_code == 200, moved.text
    after_move = _get_item(api_client, video_id, bookmark_id)
    assert after_move["preference_status"] == "pending"
    assert video_bookmarks.moment_feature(bookmark_id) is None

    opted_out = api_client.patch(
        f"/api/videos/{video_id}/bookmarks/{bookmark_id}",
        json={"use_for_recommendation": False, "revision": after_move["revision"]},
    )
    assert opted_out.status_code == 200, opted_out.text
    after_opt_out = _get_item(api_client, video_id, bookmark_id)
    assert after_opt_out["use_for_recommendation"] is False
    assert after_opt_out["preference_status"] == "saved_only"
    assert video_bookmarks.moment_feature(bookmark_id) is None
