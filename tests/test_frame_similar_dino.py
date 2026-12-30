"""DINO fusion for frame-based similarity search.

Vectors are written directly to embeddings / video_frames (DINO is a second row
at the same timestamp) without loading real models. For unit query _simvec(1.0),
the cosine similarity of _simvec(c) is exactly c, making rank assertions simple."""
import numpy as np
import pytest
from PIL import Image

from app import auth, model_residency, models, search, video, visual_model
from conftest import PRIMARY_MODEL, make_image, make_video, make_video_frame

DKEY = visual_model.DEFAULT_VISUAL_MODEL


def _simvec(value: float) -> np.ndarray:
    return np.array([value, np.sqrt(max(0.0, 1.0 - value * value))], dtype=np.float32)


def _photo(db, name, clip, dino=None):
    image_id = make_image(db, name, _simvec(clip))
    if dino is not None:
        db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, DKEY, _simvec(dino).tobytes()))
    return image_id


def _frame(db, video_id, ts, clip, dino=None):
    make_video_frame(db, video_id, ts, _simvec(clip))
    if dino is not None:
        make_video_frame(db, video_id, ts, _simvec(dino), model=DKEY)


def _invalidate():
    search.invalidate_embedding_cache()
    search.invalidate_video_cache()


@pytest.fixture
def source(app_db):
    """Source video with one sampled frame at 3.0s; both CLIP and DINO are _simvec(1.0)."""
    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "C:/media/source.mp4")
    _frame(app_db, video_id, 3.0, 1.0, 1.0)
    return video_id


def test_weights_favour_dino(app_db):
    assert (search.SIMILAR_CLIP_WEIGHT, search.SIMILAR_DINO_WEIGHT) == (0.35, 0.65)
    qid = _photo(app_db, "q.jpg", 1.0, 1.0)
    _photo(app_db, "a.jpg", 0.9, 0.9)
    _invalidate()
    explain = search.search(similar_to=qid, media="photo")["items"][0]["explain"]
    assert explain["clip_weight"] == 0.35 and explain["dino_weight"] == 0.65


def test_frame_similar_photos_follow_dino_consensus(app_db, source):
    clip_first = _photo(app_db, "clip-first.jpg", 0.99, 0.10)
    consensus = _photo(app_db, "consensus.jpg", 0.90, 0.99)
    _photo(app_db, "middle.jpg", 0.50, 0.50)
    _invalidate()

    result = search.similar_from_video_frame(source, 3.0, media="photo")

    assert [it["id"] for it in result["items"]][:2] == [consensus, clip_first]
    assert result["items"][0]["explain"]["fusion"] == "weighted_rrf"
    assert result["source"]["visual_model"] == DKEY
    assert result["warnings"] == []


def test_frame_similar_videos_follow_dino_consensus(app_db, source):
    clip_first = make_video(app_db, "C:/media/clip-first.mp4")
    consensus = make_video(app_db, "C:/media/consensus.mp4")
    decoy = make_video(app_db, "C:/media/decoy.mp4")
    _frame(app_db, clip_first, 1.0, 0.99, 0.10)
    _frame(app_db, consensus, 1.0, 0.90, 0.99)
    _frame(app_db, decoy, 1.0, 0.10, 0.20)
    _invalidate()

    items = search.similar_from_video_frame(source, 3.0, media="video")["items"]

    assert items[0]["video_id"] == consensus
    assert items[0]["explain"]["fusion"] == "weighted_rrf"
    assert all(it["video_id"] != source for it in items)


def test_frame_without_dino_row_falls_back_to_clip(app_db):
    app_db.set_setting("videos_enabled", "1")
    source_id = make_video(app_db, "C:/media/source.mp4")
    _frame(app_db, source_id, 3.0, 1.0)            # no DINO second row
    clip_first = _photo(app_db, "clip-first.jpg", 0.99, 0.10)
    _photo(app_db, "consensus.jpg", 0.90, 0.99)
    _invalidate()

    result = search.similar_from_video_frame(source_id, 3.0, media="photo")

    assert result["items"][0]["id"] == clip_first
    assert result["items"][0]["explain"]["fusion"] == "clip_only"
    assert result["source"]["visual_model"] is None
    assert result["warnings"]


def test_partial_dino_coverage_keeps_candidates_and_warns(app_db, source):
    consensus = _photo(app_db, "consensus.jpg", 0.90, 0.99)
    unindexed = _photo(app_db, "no-dino.jpg", 0.95)   # backfill has not reached this yet
    _photo(app_db, "middle.jpg", 0.50, 0.50)
    _invalidate()

    result = search.similar_from_video_frame(source, 3.0, media="photo")

    ids = [it["id"] for it in result["items"]]
    assert consensus in ids and unindexed in ids
    assert result["items"][0]["explain"]["fusion"] == "weighted_rrf"
    assert any("補建" in w for w in result["warnings"])


def test_dino_disabled_is_plain_clip(app_db, source, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    clip_first = _photo(app_db, "clip-first.jpg", 0.99, 0.10)
    _photo(app_db, "consensus.jpg", 0.90, 0.99)
    _invalidate()

    result = search.similar_from_video_frame(source, 3.0, media="photo")

    assert result["items"][0]["id"] == clip_first
    assert result["warnings"] == []


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(video, "extract_frame_at",
                        lambda path, ts, max_side: Image.new("RGB", (16, 16)))
    monkeypatch.setattr(models, "embed_images",
                        lambda key, images: np.asarray([_simvec(1.0)], dtype=np.float32))
    warmed = []
    monkeypatch.setattr(model_residency, "request_warm", warmed.append)
    return warmed


def test_live_with_dino_loaded_embeds_the_exact_frame(app_db, live, monkeypatch):
    source_id = make_video(app_db, "C:/media/source.mp4")
    _photo(app_db, "clip-first.jpg", 0.99, 0.10)
    consensus = _photo(app_db, "consensus.jpg", 0.90, 0.99)
    _invalidate()
    seen = []
    monkeypatch.setattr(visual_model, "is_loaded", lambda key=None: True)
    monkeypatch.setattr(visual_model, "embed_images",
                        lambda images, key=None: seen.append(key) or
                        np.asarray([_simvec(1.0)], dtype=np.float32))

    result = search.similar_from_video_frame(source_id, 2.75, media="photo", live=True)

    assert seen == [DKEY]
    assert result["items"][0]["id"] == consensus
    assert result["warnings"] == [] and live == []


def test_live_without_dino_loaded_uses_nearby_sampled_frame(app_db, live):
    source_id = make_video(app_db, "C:/media/source.mp4")
    _frame(app_db, source_id, 3.0, 0.2, 1.0)          # sampled frame 0.25s away
    _photo(app_db, "clip-first.jpg", 0.99, 0.10)
    consensus = _photo(app_db, "consensus.jpg", 0.90, 0.99)
    _invalidate()

    result = search.similar_from_video_frame(source_id, 2.75, media="photo", live=True)

    assert live == ["dino"]                          # warm in background for next exact-frame query
    assert result["items"][0]["id"] == consensus
    assert result["items"][0]["explain"]["fusion"] == "weighted_rrf"
    assert any("3.0" in w for w in result["warnings"])


def test_live_without_dino_and_no_nearby_frame_is_clip_only(app_db, live):
    source_id = make_video(app_db, "C:/media/source.mp4")
    _frame(app_db, source_id, 9.0, 0.2, 1.0)          # 6s away: too far to substitute
    clip_first = _photo(app_db, "clip-first.jpg", 0.99, 0.10)
    _photo(app_db, "consensus.jpg", 0.90, 0.99)
    _invalidate()

    result = search.similar_from_video_frame(source_id, 3.0, media="photo", live=True)

    assert live == ["dino"]
    assert result["items"][0]["id"] == clip_first
    assert result["items"][0]["explain"]["fusion"] == "clip_only"
    assert result["warnings"]


def test_photo_similar_video_side_is_fused_too(app_db):
    app_db.set_setting("videos_enabled", "1")
    qid = _photo(app_db, "q.jpg", 1.0, 1.0)
    clip_first = make_video(app_db, "C:/media/clip-first.mp4")
    consensus = make_video(app_db, "C:/media/consensus.mp4")
    decoy = make_video(app_db, "C:/media/decoy.mp4")
    _frame(app_db, clip_first, 1.0, 0.99, 0.10)
    _frame(app_db, consensus, 1.0, 0.90, 0.99)
    _frame(app_db, decoy, 1.0, 0.10, 0.20)
    _invalidate()

    items = search.search(similar_to=qid, media="video")["items"]

    assert items[0]["video_id"] == consensus


def test_idle_dino_frame_matrix_is_released_but_clip_kept(app_db, source):
    _invalidate()
    search.video_frame_matrix(PRIMARY_MODEL)
    search.video_frame_matrix(DKEY)
    generation = search.cache_generation()

    assert search.release_idle_visual_frames(60, now=search.time.monotonic() + 30) == []
    released = search.release_idle_visual_frames(60, now=search.time.monotonic() + 61)

    assert released == [DKEY]
    assert DKEY not in search._video_cache and PRIMARY_MODEL in search._video_cache
    assert search.cache_generation() == generation    # data unchanged; pagination snapshot stays valid
    assert search.video_frame_matrix(DKEY)[2].shape[0] == 1   # reloaded transparently on demand


def test_request_warm_loads_a_lazy_slot_once(app_db, monkeypatch):
    auth.set_password("test-pass-only")
    model_residency._reset_for_tests()
    monkeypatch.setattr(model_residency, "hardware", lambda: {"device": "cpu", "ram_gb": 12.0})
    monkeypatch.setattr(models, "primary_model", lambda: PRIMARY_MODEL)
    monkeypatch.setattr(visual_model, "active_key", lambda: DKEY)
    loaded: set[str] = set()
    monkeypatch.setattr(model_residency, "_is_loaded", lambda slot: slot in loaded)
    monkeypatch.setattr(model_residency, "_load", loaded.add)
    monkeypatch.setattr(models, "unload_idle", lambda *a, **k: [])
    monkeypatch.setattr(visual_model, "unload_idle", lambda *a, **k: False)
    try:
        model_residency.tick(now=1000.0)
        assert "dino" not in loaded                  # DINO defaults to lazy on 12GB CPU
        model_residency.request_warm("dino")
        model_residency.tick(now=1005.0)
        assert "dino" in loaded
    finally:
        model_residency._reset_for_tests()
