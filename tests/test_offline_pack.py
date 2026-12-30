"""Offline model pack must not ship corrupt weights to another machine.

pack-models.py is run manually and is not covered by CI, yet its zip is the sole
source for an offline machine — so a broken pre-pack check would silently propagate
corrupt weights elsewhere. Import and test it as a regular module here.
"""
import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_packer():
    """The script filename contains a hyphen, so load it by path instead of import."""
    spec = importlib.util.spec_from_file_location(
        "pack_models", ROOT / "scripts" / "pack-models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def packer_with_one_pinned_file(tmp_path, monkeypatch):
    """Place a weight file with a pinned fingerprint in models_dir with test-controlled contents."""
    packer = load_packer()
    models_dir = tmp_path / "models"
    (models_dir / "pose").mkdir(parents=True)
    weight = models_dir / "pose" / "rtmpose_m.onnx"
    weight.write_bytes(b"the real weights")

    monkeypatch.setattr(packer.db, "MODELS_DIR", models_dir)
    monkeypatch.setattr(packer.downloads, "pinned_weights", lambda: [
        {"label": "pose/rtmpose_m.onnx", "path": weight,
         "sha256": hashlib.sha256(b"the real weights").hexdigest()}])
    return packer, models_dir, weight


def test_a_clean_models_dir_packs(packer_with_one_pinned_file, tmp_path):
    packer, models_dir, _ = packer_with_one_pinned_file

    out = packer.build(models_dir, tmp_path / "dist")

    with zipfile.ZipFile(out) as zf:
        assert "data/models/pose/rtmpose_m.onnx" in zf.namelist()


def test_a_corrupt_weight_stops_the_pack(packer_with_one_pinned_file, tmp_path):
    packer, models_dir, weight = packer_with_one_pinned_file
    weight.write_bytes(b"not the real weights")

    with pytest.raises(SystemExit) as excinfo:
        packer.build(models_dir, tmp_path / "dist")

    message = str(excinfo.value)
    assert str(weight) in message          # which file to delete
    assert "重新下載" in message           # what to do next
    assert not (tmp_path / "dist").exists()   # a partial zip is worse than no zip


def test_weights_that_were_never_downloaded_are_not_a_failure(
        packer_with_one_pinned_file, tmp_path):
    """A machine with only half the features enabled can still pack — undownloaded files are simply absent."""
    packer, models_dir, weight = packer_with_one_pinned_file
    weight.unlink()
    (models_dir / "clip").mkdir()
    (models_dir / "clip" / "open_clip_pytorch_model.bin").write_bytes(b"x" * 32)

    out = packer.build(models_dir, tmp_path / "dist")

    assert out.exists()
