"""Password-free frontend test mode stays explicit and data-isolated."""
from pathlib import Path

from fastapi.testclient import TestClient

from app import auth, indexer
import app.main as main


def test_normal_mode_still_requires_auth(app_db, monkeypatch):
    monkeypatch.delenv("LIS_TEST_MODE", raising=False)
    client = TestClient(main.app)

    assert client.get("/api/stats").status_code == 401
    status = client.get("/api/auth/status").json()
    assert status["test_mode"] is False
    assert status["authenticated"] is False


def test_test_mode_bypasses_password_and_registers_test_img(
        app_db, tmp_path, monkeypatch):
    media_dir = tmp_path / "test_img"
    monkeypatch.setenv("LIS_TEST_MODE", "1")
    monkeypatch.setenv("LIS_TEST_MEDIA_DIR", str(media_dir))

    configured = main._configure_test_mode()
    client = TestClient(main.app)

    assert auth.test_mode_enabled()
    assert configured == media_dir.resolve()
    assert media_dir.is_dir()
    assert client.get("/api/stats").status_code == 200
    assert client.get("/api/auth/status").json() == {
        "needs_setup": False,
        "authenticated": True,
        "test_mode": True,
    }
    dirs = app_db.query("SELECT path FROM directories")
    assert [Path(row["path"]) for row in dirs] == [media_dir.resolve()]
    assert app_db.get_setting("onboarding_complete") == "1"
    assert app_db.get_setting("videos_enabled") == "1"
    assert app_db.get_setting("video_auto_index") == "1"

    job_id = indexer.start_scan()
    assert job_id is not None
    assert app_db.query("SELECT kind FROM jobs WHERE id=?", (job_id,))[0]["kind"] == "scan_index"


def test_run_test_launcher_declares_isolated_paths_and_port():
    script = (Path(__file__).resolve().parent.parent / "run_test.bat").read_text(
        encoding="utf-8")

    assert 'set "LIS_TEST_MODE=1"' in script
    assert 'set "LIS_TEST_MEDIA_DIR=%~dp0test_img"' in script
    assert 'set "LIS_DATA_DIR=%~dp0data-test"' in script
    # 環境準備已收斂到 scripts/setup.ps1(M1),但測試模式仍必須跑在隔離的
    # 8011,絕不能誤用正式圖庫的 8010。
    assert "scripts\\setup.ps1" in script
    assert "-Port 8011" in script
    assert "8010" not in script


def test_setup_ps1_auto_resolves_reserved_ports():
    """Windows(WinNAT/Hyper-V/WSL2/Docker)會保留大段 TCP 埠,落在裡面時
    uvicorn 以 WinError 10013 閃退。setup.ps1 必須自己偵測並改用可用的埠,
    而不是丟一個叫使用者改參數的錯誤(而且原本還建議一個同樣被保留的埠)。"""
    script = (Path(__file__).resolve().parent.parent / "scripts" / "setup.ps1").read_text(
        encoding="utf-8-sig")

    # 會實際去問 Windows 的保留範圍,並真的試綁一次才算數。
    assert "show excludedportrange" in script
    assert "function Test-PortBindable" in script
    assert "function Resolve-StartPort" in script
    assert "Resolve-StartPort -Preferred" in script

    # 舊的錯誤訊息建議 -Port 8020,但 8020 也落在常見的 8002-8201 保留範圍內,
    # 照做會再撞一次。這個回歸測試盯著它不要復活。
    assert "-Port 8020" not in script
