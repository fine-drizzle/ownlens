"""Text in images (OCR) — pre/post-processing in app/ocr.py and indexing/search in
app/ocr_index.py, without model weights.

Pinned down here: (1) the pieces of the pipeline that are pure numpy — DB
unclip, reading order, CTC decoding, the size bounds; (2) the FTS index stays
in sync with ocr_texts through insert, re-read and image deletion; (3) the
matching rules — AND over whitespace terms, NFKC + casefold, whitespace inside
a line ignored, no match across lines, two-character terms and LIKE wildcards;
(4) what the job treats as pending and how it stores failures; (5) the search
integration: filter, ranking, explain, photos-only warning, and the API.
"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

import app.ocr as ocr
import app.ocr_index as oi
from tests.conftest import make_image, make_video, make_video_frame, unit_vec


def _ctx(progress=None, checkpoint=None):
    return SimpleNamespace(job_id=1, payload={}, report_progress=progress or (lambda _v: None),
                           checkpoint=checkpoint or (lambda: None))


def _line(text, score=0.95):
    return {"text": text, "score": score, "box": [[0, 0], [1, 0], [1, 1], [0, 1]]}


def _store(db, image_id, *texts, score=0.95):
    row = db.query("SELECT size, mtime FROM images WHERE id=?", (image_id,))[0]
    oi.store(image_id, oi.source_sig(row["size"], row["mtime"]), [_line(t, score) for t in texts], None)


# ---------- (1) pipeline pieces ----------

def test_unclip_grows_every_side_by_the_db_offset_distance():
    rect = ((100.0, 50.0), (80.0, 20.0), 0.0)
    distance = 80 * 20 * ocr.DET_UNCLIP_RATIO / (2 * (80 + 20))
    (cx, cy), (w, h), _ = cv2.minAreaRect(ocr._unclip_rect(rect))
    assert (cx, cy) == pytest.approx((100, 50), abs=1e-3)
    assert sorted((w, h)) == pytest.approx(sorted((80 + 2 * distance, 20 + 2 * distance)), abs=1e-3)


def test_db_postprocess_finds_one_box_per_text_blob_in_source_pixels():
    pred = np.zeros((64, 128), dtype=np.float32)
    pred[10:20, 10:60] = 0.9
    pred[40:50, 70:120] = 0.9
    boxes = ocr.db_postprocess(pred, 128, 256)          # source is twice the map size
    assert len(boxes) == 2
    for box, score in boxes:
        # The mean over the contour's min-area box, which the 2×2 dilation
        # widened by a pixel of zeros — upstream scores it the same way.
        assert ocr.DET_BOX_THRESH < score < 0.9
        assert box.shape == (4, 2)
    xs = sorted(int(b[:, 0].min()) for b, _ in boxes)
    # Blob edges at map x=10 / 70 → source 20 / 140, each grown outward by the
    # unclip distance 50·10·1.6 / (2·60) ≈ 6.7 map px ≈ 13 source px.
    assert 0 <= xs[0] < 20 and 120 < xs[1] < 140


def test_weak_blobs_are_dropped():
    pred = np.zeros((64, 64), dtype=np.float32)
    pred[10:20, 10:50] = 0.4                             # above the 0.3 mask, below the 0.5 box score
    assert ocr.db_postprocess(pred, 64, 64) == []


def test_reading_order_is_lines_then_left_to_right():
    def box(x, y):
        return (np.array([[x, y], [x + 10, y], [x + 10, y + 5], [x, y + 5]], dtype=np.float32), 0.9)
    items = [box(50, 3), box(0, 40), box(0, 0), box(80, 42)]
    order = [(int(b[0, 0]), int(b[0, 1])) for b, _ in ocr.sort_boxes(items)]
    assert order == [(0, 0), (50, 3), (0, 40), (80, 42)]


def test_ctc_decode_collapses_repeats_and_drops_blanks():
    charset = ["blank", "臺", "北", "a", " "]
    steps = [1, 1, 0, 2, 2, 0, 0, 3, 0, 3]              # 1 1 _ 2 2 _ _ 3 _ 3 (0 is blank; repeats collapse)
    pred = np.full((1, len(steps), len(charset)), 0.01, dtype=np.float32)
    for t, c in enumerate(steps):
        pred[0, t, c] = 0.9
    text, score = ocr.ctc_decode(pred, charset)[0]
    assert text == "臺北aa" and score == pytest.approx(0.9)


def test_bound_image_shrinks_and_reports_the_way_back():
    img = np.zeros((1000, 4000, 3), dtype=np.uint8)
    out, rh, rw = ocr.bound_image(img)
    assert max(out.shape[:2]) <= ocr.MAX_SIDE + 16 and out.shape[0] % 32 == 0 and out.shape[1] % 32 == 0
    assert out.shape[0] * rh == pytest.approx(1000) and out.shape[1] * rw == pytest.approx(4000)


def test_read_text_maps_boxes_back_to_the_source_and_filters_weak_lines(monkeypatch):
    monkeypatch.setattr(ocr, "load", lambda: None)
    box = np.array([[10, 10], [110, 10], [110, 30], [10, 30]], dtype=np.float32)
    monkeypatch.setattr(ocr, "detect", lambda img: [(box, 0.9), (box, 0.8), (box, 0.7)])
    monkeypatch.setattr(ocr, "recognize", lambda crops: [("出口", 0.97), ("雜訊", 0.3), ("  ", 0.9)])
    lines = ocr.read_text(Image.new("RGB", (200, 100)))
    assert [line["text"] for line in lines] == ["出口"]
    assert lines[0]["box"][0] == [0.05, 0.1] and lines[0]["box"][2] == [0.55, 0.3]


# ---------- (2) storage & FTS sync ----------

def test_fts_follows_rereads_and_image_deletion(app_db):
    a = make_image(app_db, "a.jpg", unit_vec(8, 0))
    _store(app_db, a, "舊招牌")
    assert set(oi.match("舊招牌")) == {a}
    _store(app_db, a, "新招牌")                        # a re-read replaces, never accumulates
    assert oi.match("舊招牌") == {}
    assert set(oi.match("新招牌")) == {a}
    app_db.execute("DELETE FROM images WHERE id=?", (a,))
    assert oi.match("新招牌") == {}
    assert app_db.query("SELECT COUNT(*) n FROM ocr_texts")[0]["n"] == 0


# ---------- (3) matching rules ----------

@pytest.fixture
def library(app_db):
    ids = {name: make_image(app_db, f"{name}.jpg", unit_vec(8, i))
           for i, name in enumerate(("station", "menu", "shop", "blank"))}
    _store(app_db, ids["station"], "臺北 車站", "Taipei Main Station", score=0.99)
    _store(app_db, ids["menu"], "營業時間 10:00~22:00", "價格：ＮＴ＄３５０", score=0.8)
    _store(app_db, ids["shop"], "車站前", "北門 100%", score=0.6)
    _store(app_db, ids["blank"])
    return ids


def test_all_terms_must_appear(library):
    assert set(oi.match("車站")) == {library["station"], library["shop"]}
    assert set(oi.match("車站 taipei")) == {library["station"]}
    assert oi.match("車站 不存在") == {}


def test_whitespace_inside_a_line_is_ignored_on_both_sides(library):
    assert set(oi.match("臺北車站")) == {library["station"]}
    assert set(oi.match("MAIN station")) == {library["station"]}


def test_fullwidth_and_case_fold(library):
    assert set(oi.match("nt$350")) == {library["menu"]}


def test_no_match_across_two_lines(library):
    # "…Station" ends line 2 of the station photo; the next line does not start with the CJK station suffix.
    assert oi.match("車站taipei") == {}


def test_like_wildcards_are_literal(library):
    assert set(oi.match("100%")) == {library["shop"]}
    assert oi.match("1_0") == {}


def test_empty_query_is_no_filter(library):
    assert oi.match("   ") is None and oi.match(None) is None


def test_match_reports_the_weakest_term_and_the_lines(library):
    hit = oi.match("車站 taipei")[library["station"]]
    assert hit["score"] == 0.99 and hit["lines"] == ["臺北 車站", "Taipei Main Station"]


# ---------- (4) the job ----------

def test_pending_tracks_new_changed_and_other_model(app_db, library):
    extra = make_image(app_db, "new.jpg", unit_vec(8, 5))
    assert [r["id"] for r in oi.pending_images()] == [extra]
    app_db.execute("UPDATE images SET mtime=99 WHERE id=?", (library["menu"],))
    app_db.execute("UPDATE ocr_texts SET model='old' WHERE image_id=?", (library["shop"],))
    assert {r["id"] for r in oi.pending_images()} == {extra, library["menu"], library["shop"]}
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (extra,))
    assert {r["id"] for r in oi.pending_images()} == {library["menu"], library["shop"]}


def test_job_reads_pending_photos_and_records_failures(app_db, tmp_path, monkeypatch):
    for name in ("good.png", "plain.png"):
        Image.new("RGB", (40, 30), "white").save(tmp_path / name)
    a = make_image(app_db, str(tmp_path / "good.png"), unit_vec(8, 0))
    b = make_image(app_db, str(tmp_path / "missing-on-disk.png"), unit_vec(8, 1))
    c = make_image(app_db, str(tmp_path / "plain.png"), unit_vec(8, 2))
    monkeypatch.setattr(ocr, "is_downloaded", lambda: True)
    monkeypatch.setattr(ocr, "load", lambda: None)
    reads = iter([[_line("出口")], []])
    monkeypatch.setattr(ocr, "read_text", lambda rgb: next(reads))
    seen = []
    oi.run_index_job(_ctx(seen.append))
    assert seen[-1]["phase"] == "done" and seen[-1]["done"] == 3 and seen[-1]["with_text"] == 1
    rows = {r["image_id"]: dict(r) for r in app_db.query("SELECT * FROM ocr_texts")}
    assert rows[a]["search_text"] == "出口" and rows[a]["error"] is None
    assert rows[b]["error"] and rows[b]["search_text"] == ""
    assert rows[c]["search_text"] == "" and rows[c]["error"] is None    # read, nothing found
    assert oi.pending_images() == []                                     # failures are not retried forever
    oi.run_index_job(_ctx(seen.append))
    assert seen[-1] == {**seen[-1], "phase": "done", "total": 0}


def test_start_index_refuses_a_second_job(app_db):
    assert oi.start_index() is not None
    assert oi.start_index() is None


# ---------- (5) search & API ----------

def test_search_text_filters_and_ranks_by_confidence(app_db, library):
    from app import search
    res = search.search(text="車站")
    assert [item["id"] for item in res["items"]] == [library["station"], library["shop"]]
    assert res["items"][0]["explain"]["ocr"]["lines"] == ["臺北 車站"]
    assert res["items"][0]["score"] == 0.99 and res["sort"] == "relevance"


def test_search_text_composes_with_other_filters(app_db, library):
    from app import search
    res = search.search(text="車站", name_like="shop")
    assert [item["id"] for item in res["items"]] == [library["shop"]]


@pytest.fixture
def clip(app_db, monkeypatch):
    """One video with four sampled frames; the sign shows on 2.0s and 3.0s
    (one segment) and again on 30.0s (another)."""
    from app import video
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    vid = make_video(app_db, "clip.mp4")
    for i, ts in enumerate((1.0, 2.0, 3.0, 30.0)):
        make_video_frame(app_db, vid, ts, unit_vec(8, i))
    for ts, text, score in ((2.0, "臺北車站", 0.7), (3.0, "臺北車站", 0.9), (30.0, "車站出口", 0.8)):
        oi.store_frame(vid, ts, [_line(text, score)], None)
    oi.store_frame(vid, 1.0, [], None)
    return vid


def test_search_text_finds_videos_by_frame_and_cuts_segments(app_db, library, clip):
    from app import search
    res = search.search(text="車站")
    videos = [item for item in res["items"] if item["type"] == "video"]
    assert [v["video_id"] for v in videos] == [clip]
    seg = videos[0]["segments"]
    assert [s["rep_ts"] for s in seg] == [3.0, 30.0]                  # best first; 2s+3s are one
    assert seg[0]["start"] == 2.0 and seg[0]["score"] == 0.9
    assert videos[0]["rep_ts"] == 3.0 and videos[0]["explain"]["ocr"]["ts"] == 3.0
    assert res["sort"] == "relevance"


def test_search_text_only_reads_the_frames_it_should(app_db, library, clip):
    from app import search
    assert oi.match_frames("入口") == {}
    assert set(oi.match_frames("車站")) == {(clip, 2.0), (clip, 3.0), (clip, 30.0)}
    # A reference-only frame is not a search candidate; neither is a frame the sampler dropped.
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)", (clip, 3.0, "x"))
    app_db.execute("DELETE FROM video_frames WHERE video_id=? AND ts=30.0", (clip,))
    assert set(oi.match_frames("車站")) == {(clip, 2.0)}
    assert [i["type"] for i in search.search(text="車站", media="video")["items"]] == ["video"]
    assert search.search(text="車站", media="photo")["items"][0]["type"] == "image"


def test_search_warns_about_unread_frames(app_db, library, clip):
    from app import search
    app_db.execute("DELETE FROM ocr_frame_texts WHERE ts=1.0")
    assert any("1 個影片幀沒跑文字辨識" in w for w in search.search(text="車站")["warnings"])


def test_frame_rows_follow_video_deletion(app_db, clip):
    assert oi.match_frames("車站")
    app_db.execute("DELETE FROM videos WHERE id=?", (clip,))
    assert app_db.query("SELECT COUNT(*) n FROM ocr_frame_texts")[0]["n"] == 0
    assert app_db.query("SELECT COUNT(*) n FROM ocr_frame_fts WHERE search_text LIKE '%車站%'")[0]["n"] == 0


def test_job_reads_pending_frames_after_photos(app_db, clip, monkeypatch):
    from app import video
    app_db.execute("DELETE FROM ocr_frame_texts")
    assert [(r["video_id"], r["ts"]) for r in oi.pending_frames()] == [(clip, t) for t in (1.0, 2.0, 3.0, 30.0)]
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)", (clip, 30.0, "x"))
    monkeypatch.setattr(ocr, "is_downloaded", lambda: True)
    monkeypatch.setattr(ocr, "load", lambda: None)
    extracted = []
    monkeypatch.setattr(video, "extract_frame_at",
                        lambda path, ts, side: extracted.append((ts, side)) or Image.new("RGB", (40, 30)))
    monkeypatch.setattr(ocr, "read_text", lambda rgb: [_line("出口")] if len(extracted) == 2 else [])
    seen = []
    oi.run_index_job(_ctx(seen.append))
    assert extracted == [(1.0, oi.FRAME_MAX_SIDE), (2.0, oi.FRAME_MAX_SIDE), (3.0, oi.FRAME_MAX_SIDE)]
    assert seen[-1]["phase"] == "done" and seen[-1]["frames"] == 3 and seen[-1]["with_text"] == 1
    assert oi.pending_frames() == []
    assert set(oi.match_frames("出口")) == {(clip, 2.0)}
    # frames=False leaves them alone
    app_db.execute("UPDATE ocr_frame_texts SET model='old'")
    ctx = _ctx(seen.append)
    ctx.payload = {"frames": False}
    oi.run_index_job(ctx)
    assert len(oi.pending_frames()) == 3


def test_new_media_is_read_automatically_once_the_model_is_on_disk(app_db, library, monkeypatch):
    make_image(app_db, "fresh.jpg", unit_vec(8, 6))
    monkeypatch.setattr(ocr, "is_downloaded", lambda: False)
    assert oi.enqueue_if_auto() is None                      # never downloads on its own
    monkeypatch.setattr(ocr, "is_downloaded", lambda: True)
    oi.set_auto(False)
    assert oi.enqueue_if_auto() is None
    oi.set_auto(True)
    assert oi.enqueue_if_auto() is not None
    assert oi.enqueue_if_auto() is None                      # already queued


def test_nothing_to_read_enqueues_nothing(app_db, library, monkeypatch):
    monkeypatch.setattr(ocr, "is_downloaded", lambda: True)
    assert oi.enqueue_if_auto() is None


def test_search_warns_about_unread_photos(app_db, library):
    from app import search
    make_image(app_db, "unread.jpg", unit_vec(8, 6))
    assert any("1 張照片沒跑文字辨識" in w for w in search.search(text="車站")["warnings"])


def test_api(api_client, app_db, library, monkeypatch):
    # ocr.MODEL_DIR is fixed at import time rather than following the test DB; without
    # pinning it, downloaded would be True on machines that have already fetched the model.
    monkeypatch.setattr(ocr, "is_downloaded", lambda: False)
    status = api_client.get("/api/ocr/status").json()
    assert status["images"] == {"eligible": 4, "done": 4, "pending": 0, "with_text": 3, "errors": 0}
    assert status["license"]["label"] == "Apache-2.0" and status["downloaded"] is False
    res = api_client.get("/api/search", params={"text": "臺北車站"}).json()
    assert [item["id"] for item in res["items"]] == [library["station"]]
    body = api_client.get(f"/api/ocr/images/{library['menu']}").json()
    assert [line["text"] for line in body["lines"]] == ["營業時間 10:00~22:00", "價格：ＮＴ＄３５０"]
    assert api_client.get("/api/ocr/images/999").status_code == 404
    assert api_client.post("/api/ocr/index").status_code == 200
    assert api_client.post("/api/ocr/index").status_code == 409
