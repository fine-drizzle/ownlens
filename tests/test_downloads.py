"""M4 — 模型下載韌性:續傳、重試、鏡像,以及「使用者看得懂的失敗原因」。
legacy/docs/PLAN-DISTRIBUTION.md §M4。"""
import errno
import io
import socket
import urllib.error

import pytest

import app.downloads as downloads
import app.face as face
import app.pose as pose


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200, total: int | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        length = len(body) if total is None else total
        self.headers = {"Content-Length": str(length)}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def no_sleep():
    return lambda seconds: None


# ---------- 失敗分類 ----------

@pytest.mark.parametrize("exc, expected", [
    (urllib.error.HTTPError("u", 404, "nf", {}, None), "not_found"),
    (urllib.error.HTTPError("u", 403, "forbidden", {}, None), "blocked"),
    (urllib.error.HTTPError("u", 503, "busy", {}, None), "server_error"),
    (urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")), "offline"),
    (TimeoutError("timed out"), "timeout"),
    (ConnectionResetError("connection reset by peer"), "interrupted"),
    (OSError(errno.ENOSPC, "No space left on device"), "disk_full"),
    (PermissionError(errno.EACCES, "Access is denied"), "permission"),
])
def test_classify_maps_real_failures_to_actionable_causes(exc, expected):
    assert downloads.classify(exc) == expected


def test_classify_reads_library_exceptions_by_name_and_text():
    """requests / huggingface_hub 的例外不 import 也要能分類。"""
    class LocalEntryNotFoundError(Exception):
        pass

    class SSLError(Exception):
        pass

    assert downloads.classify(LocalEntryNotFoundError("offline mode")) == "offline"
    assert downloads.classify(SSLError("bad handshake")) == "blocked"
    assert downloads.classify(
        RuntimeError("Max retries exceeded with url: /model")) == "offline"


def test_explain_keeps_the_original_message_when_it_cannot_classify():
    """猜錯的友善訊息比技術性但正確的訊息更糟。"""
    assert downloads.explain(ValueError("weights are corrupt")) == "weights are corrupt"


def test_explain_says_what_happened_and_what_to_do():
    text = downloads.explain(OSError(errno.ENOSPC, "No space left on device"))
    assert "磁碟空間不足" in text
    assert "清出空間" in text


# ---------- 鏡像設定 ----------

def test_endpoint_defaults_to_the_official_host(app_db):
    assert downloads.endpoint() == downloads.DEFAULT_ENDPOINT


def test_set_endpoint_persists_and_publishes_to_huggingface(app_db, monkeypatch):
    import sys
    import types
    fake_constants = types.SimpleNamespace(ENDPOINT="https://huggingface.co")
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_constants)
    monkeypatch.setenv("HF_ENDPOINT", downloads.DEFAULT_ENDPOINT)  # 讓 monkeypatch 負責還原

    downloads.set_endpoint("https://hf-mirror.com/")

    assert downloads.endpoint() == "https://hf-mirror.com"
    assert app_db.get_setting("hf_endpoint") == "https://hf-mirror.com"
    # 環境變數只在 import 前有效,已載入的 hub 必須直接改屬性才會生效。
    import os
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert fake_constants.ENDPOINT == "https://hf-mirror.com"


def test_set_endpoint_rejects_nonsense(app_db):
    with pytest.raises(ValueError):
        downloads.set_endpoint("huggingface.co")
    with pytest.raises(ValueError):
        downloads.set_endpoint("https://a b.com")


def test_empty_endpoint_falls_back_to_official(app_db):
    downloads.set_endpoint("https://hf-mirror.com")
    assert downloads.set_endpoint("") == downloads.DEFAULT_ENDPOINT


# ---------- 下載:續傳與重試 ----------

def test_fetch_writes_the_file_and_leaves_no_partial(tmp_path, monkeypatch, no_sleep):
    body = b"weights" * 1000
    monkeypatch.setattr(downloads.urllib.request, "urlopen",
                        lambda request, timeout=None: FakeResponse(body))
    dest = tmp_path / "model.bin"

    downloads.fetch("https://host/model.bin", dest, sleep=no_sleep)

    assert dest.read_bytes() == body
    assert not (tmp_path / "model.bin.part").exists()


def test_interrupted_download_resumes_instead_of_restarting(tmp_path, monkeypatch, no_sleep):
    body = b"0123456789" * 100
    half = len(body) // 2
    requests = []

    def urlopen(request, timeout=None):
        requests.append(request)
        if len(requests) == 1:
            # 宣稱 Content-Length 是全長卻只給一半 = 中途斷線。
            return FakeResponse(body[:half], total=len(body))
        assert request.headers["Range"] == f"bytes={half}-"
        return FakeResponse(body[half:], status=206)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "model.bin"

    downloads.fetch("https://host/model.bin", dest, sleep=no_sleep)

    assert dest.read_bytes() == body
    assert len(requests) == 2


def test_partial_file_survives_between_runs(tmp_path, monkeypatch, no_sleep):
    """使用者關掉視窗再開,不該從 0 重下 275MB。"""
    body = b"abcdefghij" * 50
    (tmp_path / "model.bin.part").write_bytes(body[:200])

    def urlopen(request, timeout=None):
        assert request.headers["Range"] == "bytes=200-"
        return FakeResponse(body[200:], status=206)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "model.bin"

    downloads.fetch("https://host/model.bin", dest, sleep=no_sleep)

    assert dest.read_bytes() == body


def test_server_without_range_support_restarts_cleanly(tmp_path, monkeypatch, no_sleep):
    body = b"xyz" * 100
    (tmp_path / "model.bin.part").write_bytes(b"stale bytes")
    monkeypatch.setattr(downloads.urllib.request, "urlopen",
                        lambda request, timeout=None: FakeResponse(body))  # 200, not 206
    dest = tmp_path / "model.bin"

    downloads.fetch("https://host/model.bin", dest, sleep=no_sleep)

    assert dest.read_bytes() == body   # 沒有把舊的殘檔接在前面


def test_transient_failures_are_retried_with_backoff(tmp_path, monkeypatch):
    body = b"payload"
    attempts = []
    waits = []

    def urlopen(request, timeout=None):
        attempts.append(request)
        if len(attempts) < 3:
            raise urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))
        return FakeResponse(body)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "model.bin"

    downloads.fetch("https://host/model.bin", dest, sleep=waits.append)

    assert dest.read_bytes() == body
    assert waits == [1, 2]


def test_permanent_failures_are_not_retried(tmp_path, monkeypatch):
    attempts = []

    def urlopen(request, timeout=None):
        attempts.append(request)
        raise urllib.error.HTTPError("https://host/model.bin", 404, "nf", {}, None)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", urlopen)

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.fetch("https://host/model.bin", tmp_path / "model.bin",
                        sleep=lambda s: None)

    assert caught.value.code == "not_found"
    assert len(attempts) == 1


def test_exhausted_retries_report_the_cause_not_a_traceback(tmp_path, monkeypatch):
    def urlopen(request, timeout=None):
        raise urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))

    monkeypatch.setattr(downloads.urllib.request, "urlopen", urlopen)

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.fetch("https://host/model.bin", tmp_path / "model.bin",
                        retries=1, sleep=lambda s: None)

    assert caught.value.code == "offline"
    assert "連不上網路" in str(caught.value)


def test_download_refuses_to_start_without_room(tmp_path, monkeypatch):
    """半途才發現磁碟滿,留下的是看起來像壞掉的半個模型。"""
    monkeypatch.setattr(downloads, "free_bytes", lambda path=None: 100 * 1024 * 1024)
    called = []
    monkeypatch.setattr(downloads.urllib.request, "urlopen",
                        lambda *a, **k: called.append(1))

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.fetch("https://host/model.bin", tmp_path / "model.bin",
                        expected_bytes=500 * 1024 * 1024)

    assert caught.value.code == "disk_full"
    assert called == []


# ---------- API ----------

def test_download_settings_endpoint_reports_state_and_space(api_client, app_db):
    body = api_client.get("/api/download-settings").json()

    assert body["endpoint"] == downloads.DEFAULT_ENDPOINT
    assert body["default_endpoint"] == downloads.DEFAULT_ENDPOINT
    assert [m["url"] for m in body["mirrors"]][0] == downloads.DEFAULT_ENDPOINT
    assert body["free_bytes"] > 0
    assert body["models_dir"].endswith("models")


def test_switching_mirror_round_trips(api_client, app_db):
    saved = api_client.post("/api/download-settings",
                            json={"endpoint": "https://hf-mirror.com"})

    assert saved.status_code == 200
    assert api_client.get("/api/download-settings").json()["endpoint"] == "https://hf-mirror.com"


def test_bad_mirror_is_rejected_with_a_readable_message(api_client, app_db):
    rejected = api_client.post("/api/download-settings", json={"endpoint": "hf-mirror.com"})

    assert rejected.status_code == 400
    assert "http" in rejected.json()["detail"]


def test_connection_test_is_the_only_unsolicited_request(api_client, app_db, monkeypatch):
    probed = []
    monkeypatch.setattr(downloads, "probe",
                        lambda url=None, timeout=8: probed.append(url) or
                        {"ok": True, "url": url, "message": "可以連線(HTTP 200)"})

    result = api_client.post("/api/download-settings/test",
                             json={"endpoint": "https://hf-mirror.com"}).json()

    assert probed == ["https://hf-mirror.com"]
    assert result["ok"] is True


def test_onboarding_tells_the_user_how_much_room_is_left(api_client, app_db):
    body = api_client.get("/api/onboarding/status").json()

    assert body["disk"]["free_bytes"] > 0
    assert body["disk"]["models_dir"]
    # 精靈要能自己算出「這個組合要下載多少」。
    assert all("approx_download_mb" in m for m in body["clip_models"])


# ---------- 完整性:釘住的 SHA-256 ----------

def _sha(body: bytes) -> str:
    import hashlib
    return hashlib.sha256(body).hexdigest()


def test_fetch_accepts_a_file_matching_its_pinned_digest(tmp_path, monkeypatch, no_sleep):
    body = b"weights" * 1000
    monkeypatch.setattr(downloads.urllib.request, "urlopen",
                        lambda request, timeout=None: FakeResponse(body))
    dest = tmp_path / "model.bin"

    downloads.fetch("https://host/model.bin", dest, sha256=_sha(body), sleep=no_sleep)

    assert dest.read_bytes() == body


def test_a_file_with_the_wrong_digest_never_lands_under_its_real_name(
        tmp_path, monkeypatch, no_sleep):
    """驗證要在改名之前:落地過的壞檔會被下次啟動的「已下載?」判斷當成好的。"""
    monkeypatch.setattr(downloads.urllib.request, "urlopen",
                        lambda request, timeout=None: FakeResponse(b"not the weights"))
    dest = tmp_path / "model.bin"

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.fetch("https://host/model.bin", dest, sha256=_sha(b"the weights"),
                        sleep=no_sleep)

    assert caught.value.code == "corrupt"
    assert not dest.exists()


def test_a_corrupt_download_does_not_leave_a_poisoned_partial(tmp_path, monkeypatch, no_sleep):
    """壞掉的前綴留著,之後每次續傳都會失敗在同一個地方,永遠修不好。"""
    monkeypatch.setattr(downloads.urllib.request, "urlopen",
                        lambda request, timeout=None: FakeResponse(b"tampered"))
    dest = tmp_path / "model.bin"

    with pytest.raises(downloads.DownloadError):
        downloads.fetch("https://host/model.bin", dest, sha256=_sha(b"genuine"),
                        sleep=no_sleep)

    assert not (tmp_path / "model.bin.part").exists()


def test_a_digest_mismatch_is_retried_once_and_then_believed(tmp_path, monkeypatch, no_sleep):
    """一次重下排除傳輸損毀;再錯就是來源真的給了別的東西,別再抓幾百 MB。"""
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request)
        return FakeResponse(b"tampered")

    monkeypatch.setattr(downloads.urllib.request, "urlopen", urlopen)

    with pytest.raises(downloads.DownloadError):
        downloads.fetch("https://host/model.bin", tmp_path / "model.bin",
                        sha256=_sha(b"genuine"), retries=4, sleep=no_sleep)

    assert len(calls) == 2


def test_verify_refuses_an_empty_pin_instead_of_skipping_the_check(tmp_path):
    """pin 忘了填要當成程式錯誤,不能安靜地變成「不檢查」。"""
    target = tmp_path / "model.bin"
    target.write_bytes(b"anything")

    with pytest.raises(ValueError):
        downloads.verify_sha256(target, "", "model.bin")


def test_a_mismatch_tells_a_mirror_user_what_it_actually_means(tmp_path):
    target = tmp_path / "model.bin"
    target.write_bytes(b"anything")

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.verify_sha256(target, _sha(b"other"), "model.bin")

    assert downloads.classify(caught.value) == "corrupt"
    assert "鏡像" in downloads.explain(caught.value)


# ---------- pin 本身的守門(PLAN-DISTRIBUTION.md §3 不變式 4)----------

def test_every_downloadable_pose_model_has_both_digests_pinned():
    """新增一個姿態模型卻忘了釘 digest,要在這裡就爆,而不是在使用者機器上。"""
    assert set(pose.MODEL_SHA256) == set(pose.MODEL_URLS)
    assert set(pose.ONNX_SHA256) == set(pose.MODEL_URLS)


def test_the_face_model_pins_the_archive_and_both_extracted_graphs():
    assert set(face.FILE_SHA256) == {face.DETECTOR_FILE, face.RECOGNIZER_FILE}
    assert face.MODEL_SHA256


ALL_PINS = [
    *pose.MODEL_SHA256.values(),
    *pose.ONNX_SHA256.values(),
    face.MODEL_SHA256,
    *face.FILE_SHA256.values(),
]


@pytest.mark.parametrize("digest", ALL_PINS)
def test_pinned_digests_are_well_formed(digest):
    """打錯一個字元的 pin 會讓模型永遠下載失敗;長度與字元集先擋掉手滑。"""
    assert len(digest) == 64
    assert digest == digest.lower()
    assert all(c in "0123456789abcdef" for c in digest)


def test_no_two_models_share_a_pin():
    """複製貼上上一行卻忘了換 digest,是這種表格最常見的錯。"""
    assert len(set(ALL_PINS)) == len(ALL_PINS)


def test_a_model_already_on_disk_is_verified_before_it_loads(tmp_path):
    """離線模型包是手動複製的,完全不經過 fetch() —— 那條路也要驗。"""
    target = tmp_path / "rtmpose_l.onnx"
    target.write_bytes(b"something else entirely")

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.verify_installed(target, _sha(b"the real graph"), "rtmpose_l.onnx")

    assert caught.value.code == "corrupt"


def test_a_bad_installed_model_is_reported_not_silently_deleted(tmp_path):
    """幾百 MB 的檔案可能是使用者刻意放的,替他刪掉不是我們該做的決定。"""
    target = tmp_path / "w600k_r50.onnx"
    target.write_bytes(b"tampered")

    with pytest.raises(downloads.DownloadError) as caught:
        downloads.verify_installed(target, _sha(b"genuine"), "w600k_r50.onnx")

    assert target.exists()
    assert str(target) in str(caught.value)      # 訊息要講清楚是哪一個檔案


def test_a_good_installed_model_loads_without_complaint(tmp_path):
    body = b"the real graph"
    target = tmp_path / "yolox_nano.onnx"
    target.write_bytes(body)

    downloads.verify_installed(target, _sha(body), "yolox_nano.onnx")
