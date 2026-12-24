"""「只搜時刻收藏」篩選(/api/search?moments=1)與時刻收藏頁的畫面搜尋(content=1)。"""
import numpy as np
import pytest

from app import main, models, search, video, video_bookmarks
from conftest import make_image, make_video_frame, unit_vec
from test_video_bookmarks import make_original_video

DIM = 8
TEXT = {"beach": unit_vec(DIM, 0), "forest": unit_vec(DIM, 1), "city": unit_vec(DIM, 2)}


def leaning(axis: int, away: int, amount: float) -> np.ndarray:
    """主軸 axis,往 away 軸負方向偏一點:排名百分位在小測試庫裡才不會打平。"""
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
    # a:海邊在 0、10 秒,森林在 5 秒(收藏的那一刻);b:沒有收藏的森林;c:收藏名叫 forest 的城市。
    make_video_frame(app_db, a, 0, leaning(0, 1, 0.2))
    make_video_frame(app_db, a, 5, unit_vec(DIM, 1))
    make_video_frame(app_db, a, 10, leaning(0, 1, 0.2))
    make_video_frame(app_db, b, 0, unit_vec(DIM, 1))
    make_video_frame(app_db, c, 3, leaning(2, 1, 0.5))
    photo = make_image(app_db, "forest.jpg", unit_vec(DIM, 1))
    for i in range(12):     # 讓全庫分布有個底,z 才有意義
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
    # a 的海邊幀不是收藏 —— 只搜收藏時它不該讓 a 命中。
    # (c 的城市幀在五幀的小庫裡百分位剛好過門檻,不是這裡要測的。)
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
    # 組合搜尋的圖庫條件走同一組查詢字串。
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
        (library["c"], 3.0),        # 名稱對上的先
        (library["a"], 5.0),        # 畫面是森林
    ]
    assert data["items"][0]["match"]["name"] and not data["items"][0]["match"]["picture"]
    assert data["items"][1]["match"]["picture"] and not data["items"][1]["match"]["name"]
    # 不開 content 時照舊只比名稱/檔名。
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
    # 有一張明顯對上(z≥3)時,只像一點點的(2≤z<3)不列;一張都沒有才退回 z≥2。
    monkeypatch.setattr(search, "moment_frame_z",
                        lambda q: {(a, 5.0): 4.0, (a, 10.0): 2.5, (c, 3.0): 0.0})
    clear = video_bookmarks.list_all(q="sea", content=True)
    assert [(it["video_id"], it["ts"]) for it in clear["items"]] == [(a, 5.0)]
    monkeypatch.setattr(search, "moment_frame_z",
                        lambda q: {(a, 5.0): 2.4, (a, 10.0): 2.6, (c, 3.0): 0.0})
    weak = video_bookmarks.list_all(q="sea", content=True)
    assert [(it["video_id"], it["ts"]) for it in weak["items"]] == [(a, 10.0), (a, 5.0)]
    assert all(it["match"]["picture"] for it in weak["items"])
