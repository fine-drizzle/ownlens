"""Moments-only search filter (/api/search?moments=1) and visual content search on the moments page (content=1)."""
import numpy as np
import pytest

from app import main, models, search, video, video_bookmarks
from conftest import make_image, make_video_frame, unit_vec
from test_video_bookmarks import make_original_video

DIM = 8
TEXT = {"beach": unit_vec(DIM, 0), "forest": unit_vec(DIM, 1), "city": unit_vec(DIM, 2)}


def leaning(axis: int, away: int, amount: float) -> np.ndarray:
    """Along `axis`, tilted slightly away from `away` to avoid percentile ties in a tiny library."""
    v = unit_vec(DIM, axis) - amount * unit_vec(DIM, away)
    return v / np.linalg.norm(v)


@pytest.fixture
def library(app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    monkeypatch.setattr(models, "embed_text", lambda model, text: TEXT[text])
    a, _ = make_original_video(app_db, tmp_path, "a.mp4")
    b, _ = make_original_video(app_db, tmp_path, "b.mp4")
    c, _ = make_original_video(app_db, tmp_path, "c.mp4")
    for vid in (a, b, c):
        app_db.execute("UPDATE videos SET indexed_at=? WHERE id=?", (app_db.now(), vid))
    # a: beach at 0/10s, forest at 5s (bookmarked); b: unbookmarked forest; c: city bookmarked as "forest".
    make_video_frame(app_db, a, 0, leaning(0, 1, 0.2))
    make_video_frame(app_db, a, 5, unit_vec(DIM, 1))
    make_video_frame(app_db, a, 10, leaning(0, 1, 0.2))
    make_video_frame(app_db, b, 0, unit_vec(DIM, 1))
    make_video_frame(app_db, c, 3, leaning(2, 1, 0.5))
    photo = make_image(app_db, "forest.jpg", unit_vec(DIM, 1))
    for i in range(12):     # background distribution so z-scores are meaningful
        make_image(app_db, f"filler{i}.jpg", unit_vec(DIM, 3 + i % 5))
    video_bookmarks.save(a, 5.0)
    video_bookmarks.save(c, 3.0, "forest walk")
    search.invalidate_video_cache()
    return {"a": a, "b": b, "c": c, "photo": photo}


def _keys(result):
    return [(it.get("type", "image"), it.get("video_id") or it.get("id")) for it in result["items"]]


def test_moment_mask_marks_only_bookmarked_frames(library):
    vids, ts, _ = search.video_frame_matrix()
    mask = search._moment_frame_mask(vids, ts)
    marked = {(int(v), float(t)) for v, t, m in zip(vids, ts, mask) if m}
    assert marked == {(library["a"], 5.0), (library["c"], 3.0)}


def test_moments_only_text_search_hits_the_bookmarked_frame(library):
    everything = search.search(q="forest")
    kinds = {k for k, _ in _keys(everything)}
    assert "image" in kinds and ("video", library["b"]) in _keys(everything)

    result = search.search(q="forest", moments_only=True)
    assert _keys(result) == [("video", library["a"])]
    assert result["items"][0]["rep_ts"] == 5.0
    assert [s["rep_ts"] for s in result["items"][0]["segments"]] == [5.0]


def test_moments_only_ignores_unbookmarked_frames_of_the_same_video(library):
    # a's beach frames are not bookmarked, so moments_only must not match a.
    # (c's city frame happens to pass the percentile threshold in this 5-frame library.)
    keys = _keys(search.search(q="beach", moments_only=True))
    assert ("video", library["a"]) not in keys
    assert ("video", library["a"]) in _keys(search.search(q="beach"))


def test_moments_only_browse_lists_videos_with_moments(library):
    result = search.search(moments_only=True)
    assert sorted(_keys(result)) == sorted([("video", library["a"]), ("video", library["c"])])
    rep = {it["video_id"]: it["rep_ts"] for it in result["items"]}
    assert rep[library["a"]] == 5.0


def test_moments_query_key_reaches_search(library, api_client):
    data = api_client.get("/api/search?q=forest&moments=1").json()
    assert _keys(data) == [("video", library["a"])]
    # Saved/composite searches share the same query-string parser.
    assert main._search_kwargs_from_query("q=forest&moments=1")["moments_only"] is True
    assert main._search_kwargs_from_query("q=forest")["moments_only"] is False


def test_moments_only_frame_similarity(library, api_client):
    data = api_client.get(f"/api/similar-frame/{library['b']}/0?moments=1").json()
    assert [it["video_id"] for it in data["items"]] == [library["a"]]
    assert all(it.get("type") == "video" for it in data["items"])


def test_moments_page_content_search_puts_name_matches_first(library, api_client):
    data = api_client.get("/api/video-bookmarks?q=forest&content=1").json()
    assert data["sort"] == "relevance"
    assert [(it["video_id"], it["ts"]) for it in data["items"]] == [
        (library["c"], 3.0),        # name match first
        (library["a"], 5.0),        # visual forest match
    ]
    assert data["items"][0]["match"]["name"] and not data["items"][0]["match"]["picture"]
    assert data["items"][1]["match"]["picture"] and not data["items"][1]["match"]["name"]
    # Without content=1, match name/filename only.
    plain = api_client.get("/api/video-bookmarks?q=forest").json()
    assert [it["video_id"] for it in plain["items"]] == [library["c"]]


def test_moments_page_content_search_paging_and_no_match(library, api_client):
    page = api_client.get("/api/video-bookmarks?q=forest&content=1&limit=1&offset=1").json()
    assert page["total"] == 2 and [it["video_id"] for it in page["items"]] == [library["a"]]
    assert api_client.get("/api/video-bookmarks?q=beach&content=1").json()["total"] == 0


def test_moments_page_content_search_survives_model_failure(library, api_client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model not loaded")
    monkeypatch.setattr(models, "embed_text", boom)
    data = api_client.get("/api/video-bookmarks?q=forest&content=1").json()
    assert [it["video_id"] for it in data["items"]] == [library["c"]]
    assert data["warnings"]


def test_moments_page_picture_cutoff_prefers_clear_matches(library, monkeypatch):
    a, c = library["a"], library["c"]
    video_bookmarks.save(a, 10.0)
    # When a clear match exists (z>=3), hide weak matches (2<=z<3); fall back to z>=2 only if none exist.
    monkeypatch.setattr(search, "moment_frame_z",
                        lambda q: {(a, 5.0): 4.0, (a, 10.0): 2.5, (c, 3.0): 0.0})
    clear = video_bookmarks.list_all(q="sea", content=True)
    assert [(it["video_id"], it["ts"]) for it in clear["items"]] == [(a, 5.0)]
    monkeypatch.setattr(search, "moment_frame_z",
                        lambda q: {(a, 5.0): 2.4, (a, 10.0): 2.6, (c, 3.0): 0.0})
    weak = video_bookmarks.list_all(q="sea", content=True)
    assert [(it["video_id"], it["ts"]) for it in weak["items"]] == [(a, 10.0), (a, 5.0)]
    assert all(it["match"]["picture"] for it in weak["items"])
