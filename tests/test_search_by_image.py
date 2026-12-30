"""Screenshot → source: querying with an image from outside the library.

The real CLIP/DINO models are never loaded (same discipline as the other
retrieval tests): `models.embed_images` is stubbed to return the query vector
the test wants, and library vectors are inserted directly. What is exercised
here is the routing, the CLIP+DINO rank fusion, the frame → segment collapse,
and the upload endpoint's validation — not the encoders.
"""
import asyncio
import io
import threading

import numpy as np
import pytest
from PIL import Image

from app import search, video, visual_model
from tests.conftest import (PRIMARY_MODEL, make_image, make_video,
                            make_video_frame, unit_vec)

DIM = 512
VDIM = 384
VKEY = visual_model.DEFAULT_VISUAL_MODEL


@pytest.fixture
def clip_query(monkeypatch):
    """Make models.embed_images return a chosen vector for the query image."""
    def _set(vector):
        from app import models
        monkeypatch.setattr(
            models, "embed_images",
            lambda key, images: np.asarray([vector], dtype=np.float32))
    return _set


def _png_bytes(color=(10, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, "PNG")
    return buf.getvalue()


def _query_image():
    return Image.new("RGB", (8, 8), (10, 120, 200))


def test_upload_library_filter_does_not_block_other_requests(api_client, monkeypatch):
    import httpx
    from app import main

    started, release = threading.Event(), threading.Event()
    workers = []

    def candidates(lanes):
        workers.append(threading.get_ident())
        started.set()
        assert release.wait(3), "The event loop could not release the worker"
        return search.CandidateScope(set(), set())

    monkeypatch.setattr(main.composition, "library_candidates", candidates)
    monkeypatch.setattr(search, "search_by_image", lambda image, **kw: {"items": []})

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://testserver",
                                     cookies=api_client.cookies) as client:
            task = asyncio.create_task(client.post(
                "/api/search/by-image?library=name_like%3Dphoto", content=_png_bytes(),
                headers={"content-type": "image/png"}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert len(workers) == 1 and workers[0] != threading.get_ident()
                # This request must finish while the image search is still held.
                response = await asyncio.wait_for(client.get("/api/auth/status"), 1)
                assert response.status_code == 200 and not task.done()
            finally:
                release.set()
                uploaded = await task
            assert uploaded.status_code == 200

    asyncio.run(check())


def test_ranks_images_by_clip_when_dino_is_off(app_db, clip_query, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    target = make_image(db, "target.jpg", unit_vec(DIM, 0))
    other = make_image(db, "other.jpg", unit_vec(DIM, 1))
    search.invalidate_embedding_cache()
    clip_query(unit_vec(DIM, 0))

    res = search.search_by_image(_query_image(), media="photo")
    ids = [it["id"] for it in res["items"]]
    assert ids == [target, other]
    assert res["items"][0]["explain"]["space"] == "by_image"
    assert res["items"][0]["explain"]["clip_cosine"] == 1.0
    assert res["items"][0]["explain"]["fusion"] == "single_route"
    assert res["source"]["reranked"] is False


def test_dino_rerank_overrides_clip_order(app_db, clip_query, monkeypatch):
    """The point of the DINO pass: CLIP can rate a merely *semantically*
    similar photo as highly as the true near-duplicate; DINO separates them."""
    db = app_db
    clip_near = 0.99
    semantic = make_image(db, "semantic.jpg", unit_vec(DIM, 0))          # CLIP 1.00
    duplicate = make_image(db, "duplicate.jpg",
                           np.asarray([clip_near, np.sqrt(1 - clip_near ** 2)]
                                      + [0.0] * (DIM - 2), dtype=np.float32))
    # DINO: the duplicate is the near-identical one, the semantic match is far.
    db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
               (duplicate, VKEY, unit_vec(VDIM, 0).tobytes()))
    db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
               (semantic, VKEY, unit_vec(VDIM, 5).tobytes()))
    search.invalidate_embedding_cache()

    clip_query(unit_vec(DIM, 0))
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda images, key=None: np.asarray([unit_vec(VDIM, 0)],
                                                            dtype=np.float32))

    res = search.search_by_image(_query_image(), media="photo")
    ids = [it["id"] for it in res["items"]]
    assert ids == [duplicate, semantic]         # DINO's 0.55 outweighs CLIP's 0.45
    top = res["items"][0]["explain"]
    assert top["fusion"] == "weighted_rrf"
    assert top["dino_cosine"] == 1.0 and top["dino_rank"] == 1
    assert top["clip_rank"] == 2                # …it was second on CLIP alone
    assert res["source"]["reranked"] is True


def test_finds_the_source_video_and_timestamp(app_db, clip_query, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    vid = make_video(db, "movie.mp4")
    other = make_video(db, "other.mp4")
    make_video_frame(db, vid, 12.0, unit_vec(DIM, 3))
    make_video_frame(db, vid, 5003.5, unit_vec(DIM, 0))      # the hit: 01:23:23.5
    make_video_frame(db, other, 3.0, unit_vec(DIM, 4))
    search.invalidate_video_cache()
    clip_query(unit_vec(DIM, 0))

    res = search.search_by_image(_query_image(), media="video")
    assert res["items"], res
    hit = res["items"][0]
    assert hit["type"] == "video" and hit["video_id"] == vid
    assert hit["rep_ts"] == pytest.approx(5003.5)
    assert hit["segments"][0]["rep_ts"] == pytest.approx(5003.5)
    # one card per video even though the same video contributed two frames
    assert [it["video_id"] for it in res["items"]].count(vid) == 1


def test_frame_reranking_is_batched_without_truncating_candidates(app_db, clip_query, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: VKEY)
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    monkeypatch.setattr(search, "BY_IMAGE_FRAME_BATCH", 2)
    vids = [make_video(app_db, f"{i}.mp4") for i in range(5)]
    for vid in vids:
        make_video_frame(app_db, vid, 1.0, unit_vec(DIM, 0))
    clip_query(unit_vec(DIM, 0))
    opened, batches = [], []

    def thumb(vid, ts):
        img = Image.new("RGB", (8, 8), (vid, 0, 0))
        opened.append(img)
        return img

    def encode(images, key=None):
        batches.append(len(images))
        if key is None:
            return np.asarray([unit_vec(VDIM, 0)])
        vectors = []
        for img in images:
            cosine = img.getpixel((0, 0))[0] / 6.0
            vectors.append(cosine * unit_vec(VDIM, 0)
                           + np.sqrt(1 - cosine ** 2) * unit_vec(VDIM, 1))
        return np.asarray(vectors, dtype=np.float32)

    monkeypatch.setattr(search, "_frame_thumbnail", thumb)
    monkeypatch.setattr(visual_model, "embed_images", encode)
    result = search.search_by_image(_query_image(), media="video", limit=5)
    assert batches == [1, 2, 2, 1]   # query, then every candidate in bounded batches
    assert {it["video_id"] for it in result["items"]} == set(vids)
    assert result["source"]["reranked"] is True
    monkeypatch.setattr(search, "BY_IMAGE_FRAME_BATCH", 200)
    assert result == search.search_by_image(_query_image(), media="video", limit=5)
    for img in opened:
        with pytest.raises(ValueError):
            img.getpixel((0, 0))


def test_photo_and_video_compete_in_one_ranking(app_db, clip_query, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(video, "is_enabled", lambda: True)
    photo = make_image(db, "photo.jpg", unit_vec(DIM, 1))
    vid = make_video(db, "movie.mp4")
    make_video_frame(db, vid, 42.0, unit_vec(DIM, 0))
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()
    clip_query(unit_vec(DIM, 0))

    res = search.search_by_image(_query_image(), media="all")
    kinds = [it["type"] for it in res["items"]]
    assert kinds[0] == "video"                  # the frame is the better match
    assert set(kinds) == {"video", "image"}
    assert res["items"][1]["id"] == photo


def test_empty_library_explains_itself(app_db, clip_query, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    clip_query(unit_vec(DIM, 0))
    res = search.search_by_image(_query_image(), media="photo")
    assert res["total"] == 0 and "照片向量" in res["message"]


def test_endpoint_accepts_raw_image_body(api_client, app_db, monkeypatch):
    db = app_db
    from app import models
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(
        models, "embed_images",
        lambda key, images: np.asarray([unit_vec(DIM, 0)], dtype=np.float32))
    target = make_image(db, "target.jpg", unit_vec(DIM, 0))
    search.invalidate_embedding_cache()

    r = api_client.post("/api/search/by-image?media=photo",
                        content=_png_bytes(), headers={"content-type": "image/png"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [it["id"] for it in body["items"]] == [target]
    assert body["source"]["kind"] == "upload"


def test_endpoint_rejects_non_image_and_empty_bodies(api_client):
    r = api_client.post("/api/search/by-image", content=b"{}",
                        headers={"content-type": "application/json"})
    assert r.status_code == 400 and "圖片檔" in r.json()["detail"]

    r = api_client.post("/api/search/by-image", content=b"",
                        headers={"content-type": "image/png"})
    assert r.status_code == 400

    r = api_client.post("/api/search/by-image", content=b"not really a png",
                        headers={"content-type": "image/png"})
    assert r.status_code == 400 and "無法讀取" in r.json()["detail"]


def test_endpoint_rejects_oversized_upload(api_client):
    r = api_client.post(
        "/api/search/by-image", content=b"x" * 16,
        headers={"content-type": "image/png",
                 "content-length": str(30 * 1024 * 1024)})
    assert r.status_code == 413


def test_endpoint_stops_chunked_upload_at_the_size_limit(api_client, monkeypatch):
    from app import main
    monkeypatch.setattr(main, "MAX_QUERY_IMAGE_BYTES", 10)

    r = api_client.post(
        "/api/search/by-image", content=iter([b"123456", b"78901"]),
        headers={"content-type": "image/png"})

    assert r.status_code == 413


def test_library_scope_filters_before_the_rerank_pool(app_db, clip_query, monkeypatch):
    """Library filters narrow candidates only: the closest match is excluded if outside
    the scope, and the rerank pool is drawn from the filtered candidates so matches
    outside CLIP's top N can still be ranked."""
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(search, "BY_IMAGE_RERANK_MIN", 1)
    monkeypatch.setattr(search, "BY_IMAGE_RERANK_MAX", 1)
    best = make_image(db, "best.jpg", unit_vec(DIM, 0))
    near = make_image(db, "near.jpg", unit_vec(DIM, 0) * 0.8 + unit_vec(DIM, 1) * 0.6)
    far = make_image(db, "far.jpg", unit_vec(DIM, 1))
    search.invalidate_embedding_cache()
    clip_query(unit_vec(DIM, 0))

    res = search.search_by_image(_query_image(), media="photo", limit=1,
                                 library=({near, far}, set()))
    assert [it["id"] for it in res["items"]] == [near]
    assert best not in {it["id"] for it in res["items"]}


def test_library_scope_that_matches_nothing_explains_itself(app_db, clip_query, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    search.invalidate_embedding_cache()
    clip_query(unit_vec(DIM, 0))
    res = search.search_by_image(_query_image(), media="photo", library=(set(), set()))
    assert res["total"] == 0 and "圖庫條件" in res["message"]


def test_endpoint_takes_library_query_strings(api_client, app_db, monkeypatch):
    """library= uses the same repeatable query param as /api/search, unioned together."""
    db = app_db
    from app import models
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(
        models, "embed_images",
        lambda key, images: np.asarray([unit_vec(DIM, 0)], dtype=np.float32))
    make_image(db, "trip/best.jpg", unit_vec(DIM, 0))
    cat = make_image(db, "home/cat.jpg", unit_vec(DIM, 1))
    dog = make_image(db, "home/dog.jpg", unit_vec(DIM, 2))
    search.invalidate_embedding_cache()

    r = api_client.post("/api/search/by-image?media=photo&library=name%3Dcat&library=name%3Ddog",
                        content=_png_bytes(), headers={"content-type": "image/png"})
    assert r.status_code == 200, r.text
    assert {it["id"] for it in r.json()["items"]} == {cat, dog}

    r = api_client.post("/api/search/by-image?library=match_mode%3Dbogus",
                        content=_png_bytes(), headers={"content-type": "image/png"})
    assert r.status_code == 400

def test_library_soft_candidates_rank_after_clear_ones(app_db, clip_query, monkeypatch):
    db = app_db
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(search, "BY_IMAGE_RERANK_MIN", 1)
    monkeypatch.setattr(search, "BY_IMAGE_RERANK_MAX", 1)
    maybe = make_image(db, "maybe.jpg", unit_vec(DIM, 0))          # most similar, but text is only loosely related
    clear = make_image(db, "clear.jpg", unit_vec(DIM, 0) * 0.6 + unit_vec(DIM, 1) * 0.8)
    search.invalidate_embedding_cache()
    clip_query(unit_vec(DIM, 0))

    scope = search.CandidateScope({clear}, set(), {maybe}, set())
    res = search.search_by_image(_query_image(), media="photo", limit=1, library=scope)
    # The rerank pool only holds 1 slot: the strong text match takes it instead of the closer "maybe" match.
    assert [it["id"] for it in res["items"]] == [clear]
    assert res["items"][0]["explain"]["low_confidence"] is False

    monkeypatch.setattr(search, "BY_IMAGE_RERANK_MAX", 10)
    res = search.search_by_image(_query_image(), media="photo", limit=10, library=scope)
    assert [it["id"] for it in res["items"]] == [clear, maybe]
    assert res["items"][1]["explain"]["low_confidence"] is True
