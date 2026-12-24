"""DINOv2 visual-similarity space (legacy/docs/PLAN-VISUAL-SIMILARITY.md).

These exercise the pure image-image path without loading the real DINOv2
model: vectors are inserted directly under VISUAL_MODEL_KEY, exactly as the
scan/backfill would, so we test ranking + routing + the not-indexed prompts
deterministically. Loading the actual model is covered by a manual run, not
the unit suite (same discipline as the CLIP path, see no_network_model)."""
import numpy as np
import pytest
from PIL import Image

from app import indexer, search, visual_model
from tests.conftest import make_image

VKEY = visual_model.DEFAULT_VISUAL_MODEL
_REAL_EMBED_MASKED = visual_model.embed_masked_images


class _IndexerContext:
    def __init__(self, payload, report_progress):
        self.payload = payload
        self._report_progress = report_progress

    def report_progress(self, progress):
        self._report_progress(progress)

    def checkpoint(self):
        return None


def test_masked_dino_pool_ignores_occluding_patches(monkeypatch):
    patches = np.zeros((1, 2, 2, 3), dtype=np.float32)
    patches[0, 0, 0] = (1, 0, 0)      # garment
    patches[0, 0, 1] = (1, 0, 0)      # garment
    patches[0, 1, :] = (0, 8, 0)      # skin/background would dominate a mean
    geometry = {"grid": (2, 2), "pixel_hw": (4, 4), "crop_hw": (4, 4),
                "do_resize": False, "do_center_crop": False,
                "shortest_edge": None, "resize_hw": (4, 4)}
    monkeypatch.setattr(
        visual_model, "embed_images_with_patches",
        lambda images, key=None: (np.zeros((1, 3), dtype=np.float32), patches, geometry))
    mask = np.zeros((4, 4), dtype=bool)
    mask[:2] = True
    vector = _REAL_EMBED_MASKED([Image.new("RGB", (4, 4))], [mask], key=VKEY)[0]
    assert vector is not None
    assert vector[0] == pytest.approx(1.0)
    assert vector[1] == pytest.approx(0.0)


def _vimg(db, path, vector, mtime=0.0):
    """An indexed image with a DINOv2 vector under the visual model key."""
    return make_image(db, path, vector, mtime=mtime, model=VKEY)


def test_similar_visual_ranks_by_cosine(app_db):
    db = app_db
    dim = 384
    a = np.zeros(dim, dtype=np.float32); a[0] = 1.0
    near = a.copy(); near[1] = 0.05
    near /= np.linalg.norm(near)
    far = np.zeros(dim, dtype=np.float32); far[2] = 1.0

    qid = _vimg(db, "q.jpg", a)
    near_id = _vimg(db, "near.jpg", near)
    far_id = _vimg(db, "far.jpg", far)
    search.invalidate_embedding_cache()

    res = search.similar_visual(qid, limit=10)
    ids = [it["id"] for it in res["items"]]
    assert qid not in ids                       # query itself excluded
    assert ids == [near_id, far_id]             # nearer cosine first
    assert res["items"][0]["explain"]["space"] == "visual"
    assert res["items"][0]["score"] >= res["items"][1]["score"]


def test_similar_visual_not_indexed_messages(app_db):
    db = app_db
    # empty visual space -> library-level prompt
    res = search.similar_visual(1, limit=10)
    assert res["total"] == 0 and "視覺相似索引" in res["message"]

    # space has other images but not this query image -> per-image prompt
    other = _vimg(db, "other.jpg", np.eye(384, dtype=np.float32)[0])
    search.invalidate_embedding_cache()
    ghost = make_image(db, "ghost.jpg", np.eye(384, dtype=np.float32)[1], model="SigLIP2-B16")
    res = search.similar_visual(ghost, limit=10)
    assert res["total"] == 0 and "還沒有視覺相似向量" in res["message"]


def test_similar_endpoint_routes_visual(api_client, app_db):
    db = app_db
    a = np.eye(384, dtype=np.float32)[0]
    b = np.eye(384, dtype=np.float32)[1]
    qid = _vimg(db, "a.jpg", a)
    _vimg(db, "b.jpg", b)
    search.invalidate_embedding_cache()

    r = api_client.get(f"/api/similar/{qid}?space=visual")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total"] == 1
    assert body["items"][0]["explain"]["space"] == "visual"


def test_visual_status_lists_supported_model(api_client, app_db):
    db = app_db
    _vimg(db, "x.jpg", _simvec(1))
    missing = _vimg(db, "missing.jpg", _simvec(1))
    db.execute("UPDATE images SET missing=1 WHERE id=?", (missing,))
    r = api_client.get("/api/visual/status")
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["active"] == VKEY and st["total"] == 1
    by_key = {m["key"]: m for m in st["models"]}
    assert set(by_key) == {"dinov2-base"}
    assert by_key[VKEY]["indexed"] == 1 and by_key[VKEY]["active"]


def test_visual_switch_retains_previous_vectors(api_client, app_db):
    db = app_db
    make_image(db, "s.jpg", _simvec(1), model="dinov2-small")
    db.set_setting("visual_model", "dinov2-small")
    assert visual_model.active_key() == "dinov2-base"
    missing = _vimg(db, "missing-base.jpg", _simvec(1))
    db.execute("UPDATE images SET missing=1 WHERE id=?", (missing,))
    r = api_client.post("/api/visual/model", json={"key": "dinov2-base"})
    assert r.status_code == 200, r.text
    assert r.json()["active"] == "dinov2-base"
    assert r.json()["job_id"] is not None
    assert visual_model.active_key() == "dinov2-base"
    # An upgraded library retains its old vectors separately from the base space.
    assert visual_model.indexed_count("dinov2-small") == 1
    r2 = api_client.post("/api/visual/model", json={"key": "dinov2-small"})
    assert r2.status_code == 404
    assert visual_model.active_key() == "dinov2-base"


def _simvec(value: float) -> np.ndarray:
    return np.array([value, np.sqrt(max(0.0, 1.0 - value * value))], dtype=np.float32)


def test_fused_similarity_uses_weighted_rrf_consensus(app_db):
    db = app_db
    qid = make_image(db, "q.jpg", _simvec(1.0), model="SigLIP2-B16")
    clip_first = make_image(db, "clip-first.jpg", _simvec(0.99), model="SigLIP2-B16")
    consensus = make_image(db, "consensus.jpg", _simvec(0.90), model="SigLIP2-B16")
    other = make_image(db, "other-middle.jpg", _simvec(0.50), model="SigLIP2-B16")
    dino_first = make_image(db, "dino-first.jpg", _simvec(0.10), model="SigLIP2-B16")
    for image_id, cosine in [(qid, 1.0), (clip_first, 0.10),
                             (consensus, 0.90), (other, 0.50),
                             (dino_first, 0.99)]:
        db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, _simvec(cosine).tobytes()))
    search.invalidate_embedding_cache()

    result = search.search(similar_to=qid, media="photo", model="SigLIP2-B16")

    assert result["items"][0]["id"] == consensus
    assert result["items"][0]["explain"]["fusion"] == "weighted_rrf"
    assert result["items"][0]["explain"]["clip_rank"] == 2
    assert result["items"][0]["explain"]["dino_rank"] == 2


def test_visual_off_is_rejected_and_legacy_off_uses_base(api_client, app_db):
    db = app_db
    qid = make_image(db, "q-off.jpg", _simvec(1.0), model="SigLIP2-B16")
    near = make_image(db, "near-off.jpg", _simvec(0.95), model="SigLIP2-B16")
    for image_id in (qid, near):
        db.execute("INSERT INTO embeddings(image_id, model, vector) VALUES (?,?,?)",
                   (image_id, VKEY, _simvec(0.5).tobytes()))
    search.invalidate_embedding_cache()

    db.set_setting("visual_model", "off")
    assert visual_model.active_key() == "dinov2-base"
    response = api_client.post("/api/visual/model", json={"key": "off"})
    assert response.status_code == 404
    assert visual_model.active_key() == "dinov2-base"
    assert visual_model.indexed_count(VKEY) == 2

    result = search.search(similar_to=qid, media="photo", model="SigLIP2-B16")
    assert result["items"][0]["id"] == near
    assert result["items"][0]["explain"]["fusion"] == "weighted_rrf"


def test_visual_backfill_model_error_marks_job_failed(app_db, monkeypatch):
    make_image(app_db, "will-not-open.jpg", _simvec(1.0), model="SigLIP2-B16")
    monkeypatch.setattr(
        visual_model, "load_with_progress",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("weights unavailable")))
    updates = []

    with pytest.raises(RuntimeError, match="weights unavailable"):
        indexer.run_visual_backfill_job(
            _IndexerContext({"model": VKEY},
                            lambda p: updates.append(dict(p))))

    assert updates[-1]["errors"]
    assert "load failed" in updates[-1]["errors"][-1]
