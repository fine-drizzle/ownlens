"""離線模型包不可以把壞掉的權重帶到第二台電腦上(legacy/docs/PLAN-DISTRIBUTION.md §M4)。

pack-models.py 是使用者手動執行的腳本,沒有人會在它身上跑 CI —— 但它產出的
zip 正是「那台電腦連不上網、只能相信手上這個檔」的唯一來源,所以打包前的驗證
壞掉會安靜地擴散到別台機器。這裡把它當成一般模組載入來測。
"""
import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_packer():
    """腳本檔名有連字號,不能 import,只能照路徑載入。"""
    spec = importlib.util.spec_from_file_location(
        "pack_models", ROOT / "scripts" / "pack-models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def packer_with_one_pinned_file(tmp_path, monkeypatch):
    """models_dir 裡放一個「被釘住指紋」的權重,內容由測試決定。"""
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
    assert str(weight) in message          # 要刪哪一個檔
    assert "重新下載" in message           # 下一步是什麼
    assert not (tmp_path / "dist").exists()   # 半成品的 zip 比沒有 zip 更危險


def test_weights_that_were_never_downloaded_are_not_a_failure(
        packer_with_one_pinned_file, tmp_path):
    """只啟用過一半功能的電腦照樣可以打包 —— 沒下載的檔本來就不在。"""
    packer, models_dir, weight = packer_with_one_pinned_file
    weight.unlink()
    (models_dir / "clip").mkdir()
    (models_dir / "clip" / "open_clip_pytorch_model.bin").write_bytes(b"x" * 32)

    out = packer.build(models_dir, tmp_path / "dist")

    assert out.exists()
