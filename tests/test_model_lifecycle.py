"""Model warm-up and idle eviction behavior."""

from app import models

_REAL_EMBED_TEXT = models.embed_text


class _Cuda:
    @staticmethod
    def is_available():
        return False


class _Torch:
    cuda = _Cuda()


def test_unload_idle_skips_active_and_recent_models(monkeypatch):
    monkeypatch.setattr(models, "_loaded", {
        "SigLIP2-B16": {"torch": _Torch()},
        "ViT-B-32": {"torch": _Torch()},
        "ViT-L-14": {"torch": _Torch()},
    })
    monkeypatch.setattr(
        models, "_load_order", ["SigLIP2-B16", "ViT-B-32", "ViT-L-14"])
    monkeypatch.setattr(models, "_last_used", {
        "SigLIP2-B16": 10.0,
        "ViT-B-32": 10.0,
        "ViT-L-14": 95.0,
    })
    monkeypatch.setattr(models, "_active", {"ViT-B-32": 1})

    assert models.unload_idle(20, now=100.0) == ["SigLIP2-B16"]
    assert set(models._loaded) == {"ViT-B-32", "ViT-L-14"}


def test_embed_text_caches_results_and_returns_defensive_copies(monkeypatch):
    import numpy as np
    import torch

    calls = []

    class _FakeModel:
        def encode_text(self, tokens):
            calls.append(tokens)
            return torch.tensor([[3.0, 4.0]], dtype=torch.float32)

    monkeypatch.setattr(models, "embed_text", _REAL_EMBED_TEXT)
    monkeypatch.setattr(models, "_acquire", lambda key: {
        "torch": torch,
        "device": "cpu",
        "tokenizer": lambda texts: torch.tensor([[len(texts[0])]]),
        "model": _FakeModel(),
    })
    monkeypatch.setattr(models, "_release", lambda key: None)
    models.clear_text_cache()
    try:
        v1 = models.embed_text("SigLIP2-B16", "絲襪")
        assert len(calls) == 1
        v1[0] = -999.0  # mutating returned vector must not corrupt cached entry

        v2 = models.embed_text("SigLIP2-B16", "絲襪")
        assert len(calls) == 1
        np.testing.assert_allclose(v2, [0.6, 0.8], atol=1e-6)

        models.embed_text("SigLIP2-B16", "黑絲")
        assert len(calls) == 2

        models.clear_text_cache()
        models.embed_text("SigLIP2-B16", "絲襪")
        assert len(calls) == 3
    finally:
        models.clear_text_cache()
