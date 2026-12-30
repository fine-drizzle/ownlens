"""Browse-only sorting on /api/search (sort=taken|added).

What matters is not just the order, but that the response honestly reports which sort
was actually used: whenever a search signal is active it overrides the user's chosen
sort, and the frontend relies on the returned "sort" field to disable the dropdown.
A wrong "sort" value is harder to notice than a wrong ordering.
"""
import pytest

from conftest import make_image, make_tag, unit_vec

import app.search as search


def _set_times(app_db, image_id, *, taken=None, indexed=None):
    app_db.execute("UPDATE images SET taken_at=?, indexed_at=? WHERE id=?",
                   (taken, indexed, image_id))


def test_default_browse_is_file_time(app_db):
    old = make_image(app_db, "old.jpg", unit_vec(4, 0), mtime=100.0)
    new = make_image(app_db, "new.jpg", unit_vec(4, 1), mtime=200.0)

    result = search.search(media="photo")

    assert [i["id"] for i in result["items"]] == [new, old]
    assert result["sort"] == "file"


def test_sort_by_taken_at(app_db):
    # File mtime is intentionally reversed relative to taken_at so only sorting by taken_at passes.
    a = make_image(app_db, "a.jpg", unit_vec(4, 0), mtime=100.0)
    b = make_image(app_db, "b.jpg", unit_vec(4, 1), mtime=200.0)
    _set_times(app_db, a, taken="2024-05-01T10:00:00", indexed="2020-01-01T00:00:00+00:00")
    _set_times(app_db, b, taken="2001-05-01T10:00:00", indexed="2020-01-02T00:00:00+00:00")

    result = search.search(media="photo", sort="taken")

    assert [i["id"] for i in result["items"]] == [a, b]
    assert result["sort"] == "taken"


def test_taken_falls_back_to_mtime_when_exif_is_missing(app_db):
    """Photos without EXIF (screenshots, scans) fall back to file time instead of sinking to the bottom."""
    no_exif_new = make_image(app_db, "shot.png", unit_vec(4, 0), mtime=2_000_000_000.0)
    exif_old = make_image(app_db, "cam.jpg", unit_vec(4, 1), mtime=0.0)
    _set_times(app_db, exif_old, taken="1990-01-01T00:00:00")

    result = search.search(media="photo", sort="taken")

    assert [i["id"] for i in result["items"]] == [no_exif_new, exif_old]


def test_sort_by_added(app_db):
    first = make_image(app_db, "first.jpg", unit_vec(4, 0), mtime=999.0)
    second = make_image(app_db, "second.jpg", unit_vec(4, 1), mtime=1.0)
    _set_times(app_db, first, indexed="2024-01-01T00:00:00+00:00")
    _set_times(app_db, second, indexed="2024-06-01T00:00:00+00:00")

    result = search.search(media="photo", sort="added")

    assert [i["id"] for i in result["items"]] == [second, first]
    assert result["sort"] == "added"


def test_added_falls_back_to_mtime_without_indexed_at(app_db):
    unindexed = make_image(app_db, "u.jpg", unit_vec(4, 0), mtime=5_000_000_000.0,
                           indexed=False)
    indexed = make_image(app_db, "i.jpg", unit_vec(4, 1), mtime=0.0)
    _set_times(app_db, indexed, indexed="1971-01-01T00:00:00+00:00")

    result = search.search(media="photo", sort="added")

    assert [i["id"] for i in result["items"]] == [unindexed, indexed]


def test_sort_is_ignored_when_a_query_ranks_the_results(app_db, monkeypatch):
    import numpy as np

    a = make_image(app_db, "q_a.jpg", unit_vec(4, 0), mtime=1.0)
    b = make_image(app_db, "q_b.jpg", unit_vec(4, 1), mtime=2.0)
    _set_times(app_db, a, taken="2030-01-01T00:00:00")   # would come first if sorted by taken
    # b's vector aligns with the query vector → relevance should put b ahead
    monkeypatch.setattr(search, "_semantic_scores",
                        lambda model, matrix, q: matrix @ np.array(
                            [0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    result = search.search(q="anything", media="photo", sort="taken")

    assert result["sort"] == "relevance"
    assert [i["id"] for i in result["items"]] == [b, a]


def test_sort_is_ignored_when_a_tag_ranks_the_results(app_db):
    tag_id = make_tag(app_db, "ranker")
    a = make_image(app_db, "t_a.jpg", unit_vec(4, 0), mtime=1.0)
    b = make_image(app_db, "t_b.jpg", unit_vec(4, 1), mtime=2.0)
    for image_id, score in ((a, 0.9), (b, 0.1)):
        app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                       (image_id, tag_id, score))
    _set_times(app_db, b, taken="2030-01-01T00:00:00")

    result = search.search(media="photo", require=[tag_id], threshold=0.5, sort="taken")

    assert result["sort"] == "relevance"
    assert result["items"][0]["id"] == a


def test_exclude_only_still_counts_as_browsing(app_db):
    """Exclusions only shrink the result set without affecting order — the chosen sort still applies."""
    tag_id = make_tag(app_db, "excluded")
    a = make_image(app_db, "x_a.jpg", unit_vec(4, 0), mtime=1.0)
    b = make_image(app_db, "x_b.jpg", unit_vec(4, 1), mtime=2.0)
    _set_times(app_db, a, taken="2030-01-01T00:00:00")
    _set_times(app_db, b, taken="1990-01-01T00:00:00")

    result = search.search(media="photo", exclude=[tag_id], sort="taken")

    assert result["sort"] == "taken"
    assert [i["id"] for i in result["items"]] == [a, b]


def test_videos_sort_by_indexed_at_and_fall_back_for_taken(app_db):
    """Videos lack EXIF, so sort="taken" falls back to file mtime while "added" uses its
    own column. Both media types share the same list, so the scale must match (epoch seconds)."""
    from conftest import make_video, make_video_frame

    app_db.set_setting("videos_enabled", "1")
    photo = make_image(app_db, "mix.jpg", unit_vec(4, 0), mtime=100.0)
    _set_times(app_db, photo, indexed="2024-01-01T00:00:00+00:00")
    video_id = make_video(app_db, "mix.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 1))
    app_db.execute("UPDATE videos SET mtime=?, indexed_at=? WHERE id=?",
                   (50.0, "2024-06-01T00:00:00+00:00", video_id))

    by_added = search.search(sort="added")
    assert [i.get("id") or i["video_id"] for i in by_added["items"]] == [video_id, photo]

    # taken: video falls back to mtime (50) < photo mtime (100), reversing the order
    by_taken = search.search(sort="taken")
    assert [i.get("id") or i["video_id"] for i in by_taken["items"]] == [photo, video_id]


def test_tag_only_search_ranks_videos_by_tag_confidence_not_mtime(app_db, monkeypatch):
    """In tag-only search, videos must not use mtime (epoch seconds) as a score: that scale
    is ten orders of magnitude larger than photo tag confidence (0–1), which would pin a
    video ahead of every photo and put the same video first under every explore tag."""
    import numpy as np
    from conftest import make_video, make_video_frame

    app_db.set_setting("videos_enabled", "1")
    tag_id = make_tag(app_db, "ranker_v")
    photo = make_image(app_db, "tv.jpg", unit_vec(4, 0), mtime=1.0)
    app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                   (photo, tag_id, 0.9))
    video_id = make_video(app_db, "tv.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 1))
    app_db.execute("UPDATE videos SET mtime=? WHERE id=?", (2_000_000_000.0, video_id))
    monkeypatch.setattr(search, "_video_frame_tag_scores",
                        lambda *a, **k: np.array([0.6]))

    result = search.search(require=[tag_id], threshold=0.5)

    # Photo IDs and video IDs are independent sequences and may collide, so compare with type.
    keys = [(i["type"], i.get("id") or i["video_id"]) for i in result["items"]]
    assert keys == [("image", photo), ("video", video_id)]


# ---------- API ----------

def test_api_rejects_an_unknown_sort(api_client, app_db):
    assert api_client.get("/api/search?sort=nonsense").status_code == 400


@pytest.mark.parametrize("value", ["taken", "added"])
def test_api_accepts_the_documented_sorts(api_client, app_db, value):
    body = api_client.get(f"/api/search?sort={value}&media=photo").json()
    assert body["sort"] == value


def test_complete_timeline_is_available_on_first_page_and_can_seek(app_db):
    newest = make_image(app_db, "newest.jpg", unit_vec(4, 0))
    oldest = make_image(app_db, "oldest.jpg", unit_vec(4, 1))
    excluded = make_image(app_db, "outside.png", unit_vec(4, 2))
    _set_times(app_db, newest, taken="2026-10-01T12:00:00")
    _set_times(app_db, oldest, taken="2017-07-01T12:00:00")
    _set_times(app_db, excluded, taken="2010-01-01T12:00:00")
    first = search.search(media="photo", sort="taken", name_like=".jpg", limit=1)
    assert [m["month"] for m in first["timeline"]] == ["2026-10", "2017-7"]
    assert first["next_offset"] == 1
    anchor = first["timeline"][-1]
    last = search.search(media="photo", sort="taken", name_like=".jpg",
                         limit=1, offset=anchor["offset"])
    assert last["items"][0]["id"] == oldest
    assert last["timeline"] == first["timeline"]
    assert last["next_offset"] == last["total"]


def test_timeline_includes_video_month_for_taken_and_added(app_db):
    from conftest import make_video, make_video_frame
    from datetime import datetime
    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "older.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 1))
    stamp = datetime(2017, 7, 15, 12).timestamp()
    app_db.execute("UPDATE videos SET mtime=?, indexed_at=? WHERE id=?",
                   (stamp, "2024-06-15T12:00:00+00:00", video_id))
    assert search.search(sort="taken")["timeline"][0]["month"] == "2017-7"
    added = search.search(sort="added")
    assert added["timeline"][0]["month"] == "2024-6"
    assert added["items"][0]["indexed_at"] == "2024-06-15T12:00:00+00:00"


def test_added_sort_exposes_indexed_at_and_timeline_for_images(app_db):
    first = make_image(app_db, "first.jpg", unit_vec(4, 0), mtime=999.0)
    second = make_image(app_db, "second.jpg", unit_vec(4, 1), mtime=1.0)
    _set_times(app_db, first, indexed="2024-01-10T12:00:00+00:00")
    _set_times(app_db, second, indexed="2024-06-20T12:00:00+00:00")

    result = search.search(media="photo", sort="added")

    assert [i["id"] for i in result["items"]] == [second, first]
    assert [i["indexed_at"] for i in result["items"]] == [
        "2024-06-20T12:00:00+00:00",
        "2024-01-10T12:00:00+00:00",
    ]
    assert [m["month"] for m in result["timeline"]] == ["2024-6", "2024-1"]
    assert result["timeline"][1]["offset"] == 1


def test_taken_at_and_mtime_share_local_clock_and_timeline_month(app_db):
    from datetime import datetime
    nov_exif = make_image(app_db, "nov_exif.jpg", unit_vec(4, 0), mtime=10.0)
    dec_mtime = make_image(app_db, "dec_mtime.png", unit_vec(4, 1),
                           mtime=datetime(2025, 12, 1, 1, 0).timestamp())
    dec_exif = make_image(app_db, "dec_exif.jpg", unit_vec(4, 2), mtime=10.0)
    _set_times(app_db, nov_exif, taken="2025-11-30T23:30:00")
    _set_times(app_db, dec_exif, taken="2025-12-01T02:00:00")

    result = search.search(media="photo", sort="taken")

    assert [i["id"] for i in result["items"]] == [dec_exif, dec_mtime, nov_exif]
    assert [m["month"] for m in result["timeline"]] == ["2025-12", "2025-11"]
    assert result["timeline"][1]["offset"] == 2
