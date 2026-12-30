"""Native-resolution scan batches obey a decoded-pixel budget."""
from types import SimpleNamespace

import pytest
from PIL import Image

from app import classifiers, collection_recommender, face, indexer, models, ocr_index, pose, video, visual_model


def test_scan_flushes_by_pixels_without_resizing_or_losing_images(app_db, tmp_path, monkeypatch):
    source = tmp_path / "photos"
    source.mkdir()
    sizes = [(8, 8), (8, 8), (24, 24), (8, 8), (8, 8)]
    for i, size in enumerate(sizes):
        Image.new("RGB", size, (i, 40, 60)).save(source / f"{i}.png")
    app_db.execute("INSERT INTO directories(path,added_at) VALUES (?,?)", (str(source), app_db.now()))
    monkeypatch.setattr(indexer, "PIPELINE_MAX_PIXELS", 128)
    monkeypatch.setattr(models, "enabled_models", lambda: [])
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(video, "is_enabled", lambda: False)
    monkeypatch.setattr(pose, "config", lambda: {"auto_index": False})
    monkeypatch.setattr(face, "is_enabled", lambda: False)
    monkeypatch.setattr(ocr_index, "enqueue_if_auto", lambda: None)
    monkeypatch.setattr(classifiers, "rescore_all", lambda **kw: None)
    monkeypatch.setattr(collection_recommender, "reconcile_all", lambda **kw: None)
    batches, opened = [], []

    def embed(batch, enabled, visual, progress, *args):
        batches.append([(p.name, img.size) for _, p, img, _ in batch])
        opened.extend(img for _, _, img, _ in batch)
        progress["done"] += len(batch)

    monkeypatch.setattr(indexer, "_embed_batch_all_models", embed)
    progress = []
    context = SimpleNamespace(checkpoint=lambda: None,
                              report_progress=lambda p: progress.append(dict(p)))
    indexer.run_scan_job(context)
    assert sorted(item for batch in batches for item in batch) == [(f"{i}.png", s) for i, s in enumerate(sizes)]
    assert all(sum(w * h for _, (w, h) in batch) <= 128 or len(batch) == 1 for batch in batches)
    assert progress[-1]["done"] == progress[-1]["total"] == 5
    for img in opened:
        with pytest.raises(ValueError):
            img.getpixel((0, 0))


def test_batch_pixels_are_released_when_inference_is_cancelled(app_db, monkeypatch):
    # app_db: the batch reads settings, which must come from a throwaway
    # database rather than whatever data/ happens to exist in the checkout.
    from app import jobs

    images = [Image.new("RGB", (8, 8)) for _ in range(2)]

    def cancelled(*args):
        raise jobs.JobCancelled()

    monkeypatch.setattr(indexer, "_embed_batch_all_models", cancelled)
    with pytest.raises(jobs.JobCancelled):
        indexer._embed_scan_batch([(i, None, img, "sig") for i, img in enumerate(images)],
                                  [], None, {}, None, None)
    for img in images:
        with pytest.raises(ValueError):
            img.getpixel((0, 0))
