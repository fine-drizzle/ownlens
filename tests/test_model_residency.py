"""Model residency settings: hardware defaults, startup preload, and idle unloading."""
import pytest

from app import auth
from app import model_residency as mr
from app import models, visual_model


@pytest.fixture
def residency(app_db, monkeypatch):
    auth.set_password("test-pass-only")
    mr._reset_for_tests()
    monkeypatch.delenv("LIS_MODEL_IDLE_SECONDS", raising=False)
    monkeypatch.setattr(mr, "hardware", lambda: {"device": "cpu", "ram_gb": 12.0})
    monkeypatch.setattr(models, "primary_model", lambda: "SigLIP2-B16")
    monkeypatch.setattr(visual_model, "active_key", lambda: visual_model.DEFAULT_VISUAL_MODEL)
    loaded: set[str] = set()
    calls: list = []
    monkeypatch.setattr(mr, "_is_loaded", lambda slot: slot in loaded)

    def fake_load(slot):
        calls.append(("load", slot))
        loaded.add(slot)
    monkeypatch.setattr(mr, "_load", fake_load)
    monkeypatch.setattr(models, "unload_idle",
                        lambda secs, keep=frozenset(), now=None: calls.append(("clip_idle", secs, set(keep))) or [])
    monkeypatch.setattr(visual_model, "unload_idle",
                        lambda secs, now=None: calls.append(("dino_idle", secs)) or False)
    yield {"loaded": loaded, "calls": calls}
    mr._reset_for_tests()


@pytest.mark.parametrize("hw, clip, dino", [
    ({"device": "cuda", "ram_gb": 8.0}, ("keep", 30), ("idle", 30)),
    ({"device": "cpu", "ram_gb": 32.0}, ("keep", 30), ("idle", 30)),
    ({"device": "cpu", "ram_gb": 12.0}, ("idle", 30), ("lazy", 10)),
    ({"device": "cpu", "ram_gb": None}, ("idle", 30), ("lazy", 10)),
    ({"device": "cpu", "ram_gb": 4.0}, ("idle", 10), ("lazy", 5)),
])
def test_default_policy_follows_hardware(monkeypatch, hw, clip, dino):
    monkeypatch.delenv("LIS_MODEL_IDLE_SECONDS", raising=False)
    pol = mr.default_policy(hw)
    assert (pol["clip"]["mode"], pol["clip"]["idle_minutes"]) == clip
    assert (pol["dino"]["mode"], pol["dino"]["idle_minutes"]) == dino


def test_env_idle_seconds_still_seeds_clip_default(monkeypatch):
    monkeypatch.setenv("LIS_MODEL_IDLE_SECONDS", "600")
    assert mr.default_policy({"device": "cpu", "ram_gb": 12.0})["clip"]["idle_minutes"] == 10


def test_set_policy_clamps_and_reset_returns_to_default(residency):
    pol = mr.set_policy("dino", mode="keep", idle_minutes=99999)
    assert pol == {"mode": "keep", "idle_minutes": mr.IDLE_MAX, "customized": True}
    pol = mr.set_policy("dino", reset=True)
    assert pol == {"mode": "lazy", "idle_minutes": 10, "customized": False}
    with pytest.raises(ValueError):
        mr.set_policy("dino", mode="always")


def test_first_tick_preloads_clip_then_dino_but_not_lazy(residency):
    mr.tick(now=1000.0)
    loads = [c for c in residency["calls"] if c[0] == "load"]
    assert loads == [("load", "clip")]            # 12GB CPU defaults DINO to lazy

    residency["calls"].clear()
    mr.set_policy("dino", mode="idle")
    mr.tick(now=1005.0)
    assert [c for c in residency["calls"] if c[0] == "load"] == [("load", "dino")]


def test_keep_mode_pins_primary_and_skips_dino_release(residency, monkeypatch):
    mr.set_policy("clip", mode="keep")
    mr.set_policy("dino", mode="keep")
    mr.tick(now=1000.0)
    assert ("clip_idle", 30 * 60, {"SigLIP2-B16"}) in residency["calls"]
    assert not [c for c in residency["calls"] if c[0] == "dino_idle"]


def test_idle_mode_releases_after_configured_minutes(residency):
    mr.set_policy("clip", mode="idle", idle_minutes=7)
    mr.set_policy("dino", mode="lazy", idle_minutes=3)
    mr.tick(now=1000.0)
    assert ("clip_idle", 7 * 60, set()) in residency["calls"]
    assert ("dino_idle", 3 * 60) in residency["calls"]


def test_keep_mode_reloads_after_eviction_only_when_room(residency, monkeypatch):
    mr.set_policy("clip", mode="keep")
    mr.tick(now=1000.0)
    residency["loaded"].discard("clip")           # evicted by comparison-model backfill
    residency["calls"].clear()
    monkeypatch.setattr(models, "has_room", lambda: False)
    mr.tick(now=1005.0)
    assert ("load", "clip") not in residency["calls"]
    monkeypatch.setattr(models, "has_room", lambda: True)
    mr.tick(now=1010.0)
    assert ("load", "clip") in residency["calls"]


def test_failed_preload_backs_off(residency, monkeypatch):
    attempts = []

    def boom(slot):
        attempts.append(slot)
        raise RuntimeError("offline")
    monkeypatch.setattr(mr, "_load", boom)
    mr.tick(now=1000.0)
    mr.tick(now=1005.0)
    assert attempts == ["clip"]
    mr.tick(now=1000.0 + mr.RETRY_AFTER_FAILURE_SECONDS)
    assert attempts == ["clip", "clip"]


def test_no_preload_before_onboarding(residency, app_db):
    app_db.set_setting("onboarding_complete", "0")
    mr.tick(now=1000.0)
    assert residency["calls"] == []


def test_status_reports_slots(residency):
    st = mr.status()
    assert [r["slot"] for r in st["slots"]] == ["clip", "dino"]
    clip, dino = st["slots"]
    assert clip["model_key"] == "SigLIP2-B16" and clip["approx_mb"] == 810
    assert dino["model_key"] == visual_model.DEFAULT_VISUAL_MODEL and dino["default"]["mode"] == "lazy"


def test_models_unload_idle_respects_keep(monkeypatch):
    class _Cuda:
        @staticmethod
        def is_available():
            return False

    class _Torch:
        cuda = _Cuda()

    monkeypatch.setattr(models, "_loaded", {"SigLIP2-B16": {"torch": _Torch()}, "ViT-B-32": {"torch": _Torch()}})
    monkeypatch.setattr(models, "_load_order", ["SigLIP2-B16", "ViT-B-32"])
    monkeypatch.setattr(models, "_last_used", {"SigLIP2-B16": 0.0, "ViT-B-32": 0.0})
    monkeypatch.setattr(models, "_active", {})
    assert models.unload_idle(10, now=100.0, keep={"SigLIP2-B16"}) == ["ViT-B-32"]


def test_visual_unload_idle_skips_busy_and_recent(monkeypatch):
    monkeypatch.setattr(visual_model, "_state", {"model": object(), "key": "dinov2-small"})
    monkeypatch.setattr(visual_model, "_last_used", 95.0)
    monkeypatch.setattr(visual_model, "_active", 0)
    assert visual_model.unload_idle(20, now=100.0) is False
    monkeypatch.setattr(visual_model, "_active", 1)
    assert visual_model.unload_idle(1, now=200.0) is False
    monkeypatch.setattr(visual_model, "_active", 0)
    assert visual_model.unload_idle(1, now=200.0) is True
    assert visual_model._state == {}
