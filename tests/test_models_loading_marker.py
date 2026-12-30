"""/api/models/loading must report which model is currently blocking search during load."""
import threading

from app import models


def test_loading_marker_tracks_nested_and_concurrent_loads():
    assert models.loading_now() == []
    with models.loading_marker("SigLIP2-B16"):
        with models.loading_marker("SigLIP2-B16"):
            assert models.loading_now() == ["SigLIP2-B16"]
        # Another thread is still loading the same model; do not clear early.
        assert models.loading_now() == ["SigLIP2-B16"]
    assert models.loading_now() == []


def test_loading_marker_clears_on_error():
    try:
        with models.loading_marker("broken"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert models.loading_now() == []


def test_loading_now_not_blocked_by_model_lock():
    # _load holds _lock while reading weights; queries must still return immediately.
    seen = []
    with models._lock:
        with models.loading_marker("ViT-L-14"):
            t = threading.Thread(target=lambda: seen.append(models.loading_now()))
            t.start()
            t.join(timeout=2)
    assert seen == [["ViT-L-14"]]
