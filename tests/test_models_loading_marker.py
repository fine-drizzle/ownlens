"""搜尋卡在載入模型時，/api/models/loading 要報得出是哪個模型。"""
import threading

from app import models


def test_loading_marker_tracks_nested_and_concurrent_loads():
    assert models.loading_now() == []
    with models.loading_marker("SigLIP2-B16"):
        with models.loading_marker("SigLIP2-B16"):
            assert models.loading_now() == ["SigLIP2-B16"]
        # 另一條執行緒還在讀同一個模型，不能提早清掉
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
    # _load 讀權重時一直握著 _lock;查詢要能照常回來。
    seen = []
    with models._lock:
        with models.loading_marker("ViT-L-14"):
            t = threading.Thread(target=lambda: seen.append(models.loading_now()))
            t.start()
            t.join(timeout=2)
    assert seen == [["ViT-L-14"]]
