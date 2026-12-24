"""M3 — /healthz 與 /api/doctor:使用者可以截圖回報的一頁自我檢查。
legacy/docs/PLAN-DISTRIBUTION.md §M3。"""
from fastapi.testclient import TestClient

import app.doctor as doctor
import app.main as main


def test_healthz_is_public_and_api_still_gated(app_db):
    """啟動器與 CI 要在還沒登入時就能問「起來了沒」;同一個 client 打 /api/
    仍必須 401,證明 healthz 不是在 auth gate 上開了一個洞。"""
    client = TestClient(main.app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    assert client.get("/api/doctor").status_code == 401


def test_doctor_reports_every_core_check(api_client, app_db):
    body = api_client.get("/api/doctor").json()

    assert body["status"] in {"ok", "warn", "fail"}
    assert body["network_checked"] is False
    keys = [c["key"] for c in body["checks"]]
    assert keys == ["python", "torch", "onnx", "ffmpeg", "data_dir", "disk",
                    "models_cache", "database", "install", "logs"]
    for check in body["checks"]:
        assert check["status"] in {"ok", "warn", "fail"}
        assert check["label"] and check["value"]
    # 純文字報告是「請使用者複製貼上」的那一份,每個項目都要在裡面。
    for check in body["checks"]:
        assert check["label"] in body["report"]


def test_doctor_makes_no_network_request_by_default(api_client, app_db, monkeypatch):
    """README 承諾執行期除了下載模型不對外連線 — 預設的診斷不可以破壞這個承諾。"""
    def explode(*a, **kw):
        raise AssertionError("doctor made a network request without network=1")
    monkeypatch.setattr(doctor.urllib.request, "urlopen", explode)

    body = api_client.get("/api/doctor").json()

    assert not [c for c in body["checks"] if c["key"].startswith("network_")]


def test_doctor_probes_hosts_only_when_asked(api_client, app_db, monkeypatch):
    calls = []

    class _Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        return _Response()
    monkeypatch.setattr(doctor.urllib.request, "urlopen", fake_urlopen)

    body = api_client.get("/api/doctor?network=1").json()

    assert body["network_checked"] is True
    assert calls == ["https://huggingface.co", "https://github.com"]
    assert [c["status"] for c in body["checks"] if c["key"].startswith("network_")] == ["ok", "ok"]


def test_unreachable_host_is_a_finding_not_a_crash(api_client, app_db, monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise OSError("getaddrinfo failed")
    monkeypatch.setattr(doctor.urllib.request, "urlopen", fake_urlopen)

    body = api_client.get("/api/doctor?network=1").json()

    network = [c for c in body["checks"] if c["key"].startswith("network_")]
    assert [c["status"] for c in network] == ["fail", "fail"]
    assert all(c["hint"] for c in network)
    assert body["status"] == "fail"


def test_a_broken_check_never_takes_the_page_down(api_client, app_db, monkeypatch):
    """這頁存在的理由就是「有東西壞了」,所以單一檢查爆炸不能變成 500。"""
    def explode():
        raise RuntimeError("ffmpeg exploded")
    monkeypatch.setattr(doctor, "_ffmpeg", explode)

    response = api_client.get("/api/doctor")

    assert response.status_code == 200
    ffmpeg = next(c for c in response.json()["checks"] if c["key"] == "ffmpeg")
    assert ffmpeg["status"] == "fail"
    assert "ffmpeg exploded" in ffmpeg["detail"]


def test_low_disk_space_is_reported_as_actionable(api_client, app_db, monkeypatch):
    gb = 1024 ** 3
    monkeypatch.setattr(doctor.shutil, "disk_usage",
                        lambda path: type("U", (), {"total": 500 * gb, "free": gb, "used": 0})())

    body = api_client.get("/api/doctor").json()

    disk = next(c for c in body["checks"] if c["key"] == "disk")
    assert disk["status"] == "fail"
    assert disk["hint"]
    assert body["status"] == "fail"


# ---------- 模型權重完整性(docs/MODEL-LICENSES.md §2/§4) ----------

def _fake_pinned(tmp_path, contents=b"weights"):
    """一份假的釘住清單:一個內容正確的檔、一個還沒下載的檔。"""
    import hashlib
    good = tmp_path / "good.onnx"
    good.write_bytes(contents)
    return [
        {"label": "pose/good.onnx", "path": good,
         "sha256": hashlib.sha256(contents).hexdigest()},
        {"label": "buffalo_l/absent.onnx", "path": tmp_path / "absent.onnx",
         "sha256": "00" * 32},
    ]


def test_doctor_does_not_hash_weights_by_default(api_client, app_db, monkeypatch):
    """這是唯一會把幾百 MB 讀過一遍的檢查;預設開這頁的人在等答案,不是在等 IO。"""
    def explode(path):
        raise AssertionError("doctor hashed a weight file without verify_weights=1")
    monkeypatch.setattr(doctor.downloads, "sha256_file", explode)

    body = api_client.get("/api/doctor").json()

    assert body["weights_verified"] is False
    assert not [c for c in body["checks"] if c["key"].startswith("weights_")]


def test_verify_weights_reports_each_pinned_file(api_client, app_db, tmp_path, monkeypatch):
    monkeypatch.setattr(doctor.downloads, "pinned_weights",
                        lambda: _fake_pinned(tmp_path))

    body = api_client.get("/api/doctor?verify_weights=1").json()

    assert body["weights_verified"] is True
    weights = [c for c in body["checks"] if c["key"].startswith("weights_")]
    assert [c["status"] for c in weights] == ["ok", "ok"]
    assert weights[0]["value"] == "指紋相符"
    # 還沒下載不是問題:那個功能只是沒被啟用過。
    assert weights[1]["value"] == "尚未下載"
    assert body["status"] != "fail"


def test_a_tampered_weight_is_a_failure_that_names_the_file(api_client, app_db,
                                                            tmp_path, monkeypatch):
    """ONNX 圖會被直接交給 onnxruntime 執行,所以「檔案還對不對」不能只是提醒。"""
    pinned = _fake_pinned(tmp_path)
    pinned[0]["path"].write_bytes(b"tampered")
    monkeypatch.setattr(doctor.downloads, "pinned_weights", lambda: pinned)

    body = api_client.get("/api/doctor?verify_weights=1").json()

    bad = next(c for c in body["checks"] if c["key"] == "weights_pose/good.onnx")
    assert bad["status"] == "fail"
    assert str(pinned[0]["path"]) in bad["detail"]     # 使用者要知道刪哪一個
    assert bad["hint"]
    assert body["status"] == "fail"
    assert "指紋" in body["report"] or bad["label"] in body["report"]


def test_the_pinned_list_covers_every_self_downloaded_weight(app_db):
    """釘住清單漏一個檔,診斷就會安靜地放過那個檔 —— 和沒驗一樣。"""
    import app.downloads as downloads
    import app.face as face
    import app.minor_guard as minor_guard
    import app.nudenet as nudenet
    import app.ocr as ocr
    import app.pose as pose

    labels = {item["label"] for item in downloads.pinned_weights()}
    expected = ({f"buffalo_l/{name}" for name in face.FILE_SHA256}
                | {f"pose/{name}.onnx" for name in pose.ONNX_SHA256}
                | {f"nudenet/{nudenet.MODEL['filename']}"}
                | {f"ocr/{spec['filename']}" for spec in ocr.FILES.values()}
                | {f"age-siglip2/{name}" for name in minor_guard.AGE_MODEL["files"]}
                | {f"yunet/{minor_guard.FACE_DETECTOR['filename']}"})
    assert labels == expected


# ---------- device diagnosis ----------

class _FakeCuda:
    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available

    def get_device_name(self, _index):
        return "NVIDIA GeForce RTX 2060"


class _FakeTorch:
    __version__ = "2.13.0+cu126"

    def __init__(self, available=True, build_cuda="12.6"):
        self.cuda = _FakeCuda(available)
        self.version = type("v", (), {"cuda": build_cuda})()


def _diagnose(monkeypatch, *, torch, nvidia_smi=True, visible=None):
    import app.models as models
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    monkeypatch.setattr(models.shutil, "which",
                        lambda _name: "nvidia-smi" if nvidia_smi else None)
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    return models.device_diagnosis()


def test_a_stale_cuda_visible_devices_is_named_instead_of_blamed_on_drivers(
        monkeypatch):
    """The variable and a bad driver produce identical symptoms.

    A GPU UUID left over from a previous driver install hides every device;
    the old message sent the user to reinstall drivers that were fine. Naming
    the variable — and its current value — is the difference between a
    two-minute fix and another debugging session.
    """
    result = _diagnose(monkeypatch, torch=_FakeTorch(available=False),
                       visible="GPU-5d6fb95a-0fb7-3b3a-138d-b255e464593a")

    assert result["device"] == "cpu"
    assert "CUDA_VISIBLE_DEVICES" in result["message"]
    assert "GPU-5d6fb95a" in result["message"]
    assert result["cuda_visible_devices"].startswith("GPU-")
    # Drivers may be mentioned, but only as the thing to check *after* the
    # variable — the cheap cause has to come first.
    assert result["message"].index("CUDA_VISIBLE_DEVICES") \
        < result["message"].index("先清掉這個變數")


def test_an_empty_cuda_visible_devices_is_still_reported_readably(monkeypatch):
    result = _diagnose(monkeypatch, torch=_FakeTorch(available=False), visible="")

    assert "(空字串)" in result["message"]


def test_the_driver_message_survives_when_the_variable_is_unset(monkeypatch):
    result = _diagnose(monkeypatch, torch=_FakeTorch(available=False), visible=None)

    assert "驅動" in result["message"]
    assert "CUDA_VISIBLE_DEVICES" not in result["message"]


def test_a_working_gpu_reports_no_problem_even_with_the_variable_set(monkeypatch):
    """Setting the variable to a valid device is normal, not a fault."""
    result = _diagnose(monkeypatch, torch=_FakeTorch(available=True), visible="0")

    assert result["device"] == "cuda"
    assert result["message"] is None
