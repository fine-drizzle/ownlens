"""Tests for Milestone 4 runtime setup and desktop launcher fixes (BUG-23..BUG-26)."""
from __future__ import annotations

import codecs
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
SETUP_PS1 = ROOT / "scripts" / "setup.ps1"


def _setup_text() -> str:
    return SETUP_PS1.read_text(encoding="utf-8-sig")


def _extract_ps_function(script: str, name: str) -> str:
    m = re.search(rf"^function {re.escape(name)} \{{\r?\n.*?^\}}", script, re.M | re.S)
    assert m, f"{name} not found in scripts/setup.ps1"
    return m.group(0)


def _make_minimal_pe(path: Path, subsystem: int) -> None:
    """Create a minimal valid PE header file with the given OptionalHeader Subsystem."""
    buf = bytearray(0x200)
    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    # OptionalHeader starts at pe_off + 24; Subsystem is at +68
    struct.pack_into("<H", buf, pe_off + 24 + 68, subsystem)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _run_ps(script_path: Path, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path)],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


# ---------------------------------------------------------------------------
# BUG-23: Get-VenvProcesses / Assert-VenvNotInUse (uv trampoline + workers)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_bug23_get_venv_processes_includes_uv_descendants_and_stops_all(tmp_path):
    script = _setup_text()
    fn_get = _extract_ps_function(script, "Get-VenvProcesses")
    fn_assert = _extract_ps_function(script, "Assert-VenvNotInUse")

    root_dir = tmp_path / "proj"
    venv_py = str(root_dir / ".venv" / "Scripts" / "python.exe")
    cmd_py = str(root_dir / ".venv" / "Scripts" / "pytest.exe")

    ps_file = tmp_path / "test_bug23.ps1"
    ps_file.write_text(
        "\r\n".join([
            "$ErrorActionPreference = 'Stop'",
            f"$Root = '{str(root_dir).replace(chr(39), chr(39)*2)}'",
            "$NoPrompt = $false",
            "function T { param([string]$Key, [object[]]$Args = @()) return $Key }",
            "function Write-Log { param([string]$Message, [string]$Level = 'INFO') }",
            "$script:Stopped = New-Object System.Collections.Generic.List[int]",
            "$script:Procs = @(",
            f"  [pscustomobject]@{{ ProcessId = 100; ParentProcessId = 50; Name = 'python.exe'; ExecutablePath = '{venv_py.replace(chr(39), chr(39)*2)}'; CommandLine = '\"{venv_py.replace(chr(39), chr(39)*2)}\" -m app.desktop_window' }},",
            "  [pscustomobject]@{ ProcessId = 101; ParentProcessId = 100; Name = 'python.exe'; ExecutablePath = 'C:\\Users\\user\\AppData\\Roaming\\uv\\python\\cpython-3.12\\python.exe'; CommandLine = '-m uvicorn app.main:app' },",
            "  [pscustomobject]@{ ProcessId = 102; ParentProcessId = 101; Name = 'python.exe'; ExecutablePath = 'C:\\Users\\user\\AppData\\Roaming\\uv\\python\\cpython-3.12\\python.exe'; CommandLine = '-c multiprocessing' },",
            "  [pscustomobject]@{ ProcessId = 200; ParentProcessId = 10; Name = 'pythonw.exe'; ExecutablePath = 'C:\\OtherProj\\.venv\\Scripts\\pythonw.exe'; CommandLine = 'other' },",
            f"  [pscustomobject]@{{ ProcessId = 300; ParentProcessId = 10; Name = 'python.exe'; ExecutablePath = 'C:\\Python312\\python.exe'; CommandLine = '{cmd_py.replace(chr(39), chr(39)*2)}' }},",
            "  [pscustomobject]@{ ProcessId = 301; ParentProcessId = 300; Name = 'python.exe'; ExecutablePath = 'C:\\Python312\\python.exe'; CommandLine = 'worker' }",
            ")",
            "function Get-CimInstance { param($ClassName, $Filter, $ErrorAction) return $script:Procs }",
            "function Read-Host { param($Prompt) return 'y' }",
            "function Stop-Process {",
            "  param([int]$Id, [switch]$Force, $ErrorAction)",
            "  $script:Stopped.Add($Id)",
            "  $script:Procs = @($script:Procs | Where-Object { $_.ProcessId -ne $Id })",
            "}",
            fn_get,
            fn_assert,
            "$found = @(Get-VenvProcesses | ForEach-Object { $_.ProcessId })",
            "Assert-VenvNotInUse",
            "$remaining = @(Get-VenvProcesses | ForEach-Object { $_.ProcessId })",
            "Write-Output (@{ found = $found; stopped = @($script:Stopped); remaining = $remaining } | ConvertTo-Json -Compress)",
        ]),
        encoding="utf-8-sig",
    )
    res = _run_ps(ps_file)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert sorted(data["found"]) == [100, 101, 102, 300, 301]
    assert sorted(data["stopped"]) == [100, 101, 102, 300, 301]
    assert data["remaining"] == []


# ---------------------------------------------------------------------------
# BUG-24: Repair-VenvGuiLauncher reads BOM-less UTF-8 pyvenv.cfg cleanly
# ---------------------------------------------------------------------------


def test_bug24_setup_ps1_preserves_utf8_bom():
    assert SETUP_PS1.read_bytes().startswith(codecs.BOM_UTF8)


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_bug24_repair_venv_gui_launcher_reads_non_ascii_bomless_pyvenv_cfg(tmp_path):
    script = _setup_text()
    fn_pe = _extract_ps_function(script, "Get-PeSubsystem")
    fn_repair = _extract_ps_function(script, "Repair-VenvGuiLauncher")

    root_dir = tmp_path / "app_root"
    py_home = tmp_path / "用戶_王小明_日本語" / "uv" / "cpython-3.12"
    gui_pyw = py_home / "Lib" / "venv" / "scripts" / "nt" / "pythonw.exe"
    venv_pyw = root_dir / ".venv" / "Scripts" / "pythonw.exe"
    cfg = root_dir / ".venv" / "pyvenv.cfg"

    _make_minimal_pe(gui_pyw, subsystem=2)
    _make_minimal_pe(venv_pyw, subsystem=3)
    # Write pyvenv.cfg explicitly WITHOUT BOM in UTF-8.
    cfg_bytes = f"home = {py_home}\ninclude-system-site-packages = false\n".encode("utf-8")
    assert not cfg_bytes.startswith(codecs.BOM_UTF8)
    cfg.write_bytes(cfg_bytes)

    ps_file = tmp_path / "test_bug24.ps1"
    ps_file.write_text(
        "\r\n".join([
            "$ErrorActionPreference = 'Stop'",
            f"$Root = '{str(root_dir).replace(chr(39), chr(39)*2)}'",
            "$script:Warns = New-Object System.Collections.Generic.List[string]",
            "function T { param([string]$Key, [object[]]$Args = @()) return ($Key + ':' + ($Args -join ',')) }",
            "function Write-Log { param([string]$Message, [string]$Level = 'INFO') if ($Level -eq 'WARN') { $script:Warns.Add($Message) } }",
            fn_pe,
            fn_repair,
            "Repair-VenvGuiLauncher",
            "$subAfter = Get-PeSubsystem $Root\\.venv\\Scripts\\pythonw.exe",
            "Write-Output (@{ sub = $subAfter; warns = @($script:Warns) } | ConvertTo-Json -Compress)",
        ]),
        encoding="utf-8-sig",
    )
    res = _run_ps(ps_file)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip())
    assert data["warns"] == []
    assert data["sub"] == 2


# ---------------------------------------------------------------------------
# BUG-26: Install-OnnxRuntimeGpu lock/pin constraints and CPU switch cleanup
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_bug26_gpu_install_passes_pin_and_lock_with_conflict_fallback(tmp_path):
    script = _setup_text()
    fn_ort = _extract_ps_function(script, "Install-OnnxRuntimeGpu")

    work = tmp_path / "ws"
    (work / "logs").mkdir(parents=True)
    (work / "logs" / "torch-pin.txt").write_text("torch==2.6.0+cu128\n", encoding="ascii")
    (work / "requirements.lock").write_text("# lock\n", encoding="utf-8")

    ps_file = tmp_path / "test_bug26_gpu.ps1"
    ps_file.write_text(
        "\r\n".join([
            "$ErrorActionPreference = 'Stop'",
            f"Set-Location '{str(work).replace(chr(39), chr(39)*2)}'",
            "$VenvPy = '.venv\\Scripts\\python.exe'",
            "$LockFile = 'requirements.lock'",
            "$TorchVariant = 'auto'",
            "$script:DepsMode = 'locked'",
            "$script:NativeCalls = New-Object System.Collections.Generic.List[string]",
            "$script:FailLockedInstall = $false",
            "function T { param([string]$Key, [object[]]$Args = @()) return $Key }",
            "function Write-Log { param([string]$Message, [string]$Level = 'INFO') }",
            "function Get-DriverCudaVersion { return 12.8 }",
            "function Test-LockApplies { param([string]$Uv) return $true }",
            "function Invoke-VenvPython {",
            "  param([string]$Code)",
            "  if ($Code -like '*torch.version.cuda*') { return '12.8' }",
            "  if ($Code -like '*m.version(*onnxruntime-gpu*)==o.__version__*') { return 'False' }",
            "  if ($Code -like '*InferenceSession*') { return 'True' }",
            "  return $null",
            "}",
            "function Invoke-Native {",
            "  param([string]$Exe, [string[]]$Arguments, [string]$What, [switch]$AllowFailure)",
            "  $joined = $Arguments -join ' '",
            "  $script:NativeCalls.Add($joined)",
            "  $script:NativeOutput = ''",
            "  if ($script:FailLockedInstall -and $joined -like '*onnxruntime-gpu*' -and $joined -like '*-c requirements.lock*' -and $joined -like '*pip install*') {",
            "    $script:NativeOutput = 'No solution found'",
            "    if (-not $AllowFailure) { throw 'install failed' }",
            "    return 1",
            "  }",
            "  return 0",
            "}",
            fn_ort,
            "# Case 1: lockfile succeeds",
            "Install-OnnxRuntimeGpu -Uv 'uv.exe'",
            "$case1 = @($script:NativeCalls)",
            "$script:NativeCalls.Clear()",
            "# Case 2: lockfile conflicts -> retries without lockfile while preserving torch-pin.txt",
            "$script:FailLockedInstall = $true",
            "Install-OnnxRuntimeGpu -Uv 'uv.exe'",
            "$case2 = @($script:NativeCalls)",
            "Write-Output (@{ case1 = $case1; case2 = $case2 } | ConvertTo-Json -Compress)",
        ]),
        encoding="utf-8-sig",
    )
    res = _run_ps(ps_file)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip())

    assert len(data["case1"]) == 2
    assert "pip uninstall --python .venv\\Scripts\\python.exe onnxruntime onnxruntime-gpu" == data["case1"][0]
    assert "-c logs\\torch-pin.txt" in data["case1"][1]
    assert "-c requirements.lock" in data["case1"][1]

    assert len(data["case2"]) == 3
    assert "-c logs\\torch-pin.txt" in data["case2"][1] and "-c requirements.lock" in data["case2"][1]
    assert "-c logs\\torch-pin.txt" in data["case2"][2] and "-c requirements.lock" not in data["case2"][2]


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_bug26_cpu_variant_or_cpu_torch_replaces_installed_onnxruntime_gpu(tmp_path):
    script = _setup_text()
    fn_ort = _extract_ps_function(script, "Install-OnnxRuntimeGpu")

    work = tmp_path / "ws"
    (work / "logs").mkdir(parents=True)
    (work / "logs" / "torch-pin.txt").write_text("torch==2.6.0+cpu\n", encoding="ascii")
    (work / "requirements.lock").write_text("# lock\n", encoding="utf-8")

    ps_file = tmp_path / "test_bug26_cpu.ps1"
    ps_file.write_text(
        "\r\n".join([
            "$ErrorActionPreference = 'Stop'",
            f"Set-Location '{str(work).replace(chr(39), chr(39)*2)}'",
            "$VenvPy = '.venv\\Scripts\\python.exe'",
            "$LockFile = 'requirements.lock'",
            "$script:NativeCalls = New-Object System.Collections.Generic.List[string]",
            "function T { param([string]$Key, [object[]]$Args = @()) return $Key }",
            "function Write-Log { param([string]$Message, [string]$Level = 'INFO') }",
            "function Test-LockApplies { param([string]$Uv) return $true }",
            "function Invoke-VenvPython {",
            "  param([string]$Code)",
            "  if ($Code -like '*torch.version.cuda*') { return '' }",
            "  if ($Code -like '*m.version(*onnxruntime-gpu*);print*') { return 'yes' }",
            "  return $null",
            "}",
            "function Invoke-Native {",
            "  param([string]$Exe, [string[]]$Arguments, [string]$What, [switch]$AllowFailure)",
            "  $script:NativeCalls.Add(($Arguments -join ' '))",
            "  $script:NativeOutput = ''",
            "  return 0",
            "}",
            fn_ort,
            "# Case A: explicit -TorchVariant cpu even on NVIDIA GPU",
            "$TorchVariant = 'cpu'",
            "function Get-DriverCudaVersion { return 12.8 }",
            "Install-OnnxRuntimeGpu -Uv 'uv.exe'",
            "$caseA = @($script:NativeCalls)",
            "$script:NativeCalls.Clear()",
            "# Case B: no NVIDIA GPU",
            "$TorchVariant = 'auto'",
            "function Get-DriverCudaVersion { return $null }",
            "Install-OnnxRuntimeGpu -Uv 'uv.exe'",
            "$caseB = @($script:NativeCalls)",
            "Write-Output (@{ caseA = $caseA; caseB = $caseB } | ConvertTo-Json -Compress)",
        ]),
        encoding="utf-8-sig",
    )
    res = _run_ps(ps_file)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip())

    for calls in (data["caseA"], data["caseB"]):
        assert len(calls) == 2
        assert "pip uninstall --python .venv\\Scripts\\python.exe onnxruntime onnxruntime-gpu" == calls[0]
        assert "onnxruntime>=1.18" in calls[1]
        assert "-c logs\\torch-pin.txt" in calls[1]
        assert "-c requirements.lock" in calls[1]


# ---------------------------------------------------------------------------
# BUG-25: app/desktop_window.py port probing, excluded ranges, and WebView2 fallback
# ---------------------------------------------------------------------------


@pytest.fixture
def dw(monkeypatch, tmp_path):
    pytest.importorskip("webview")
    from app import desktop_window

    monkeypatch.setattr(desktop_window, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setenv("LIS_DATA_DIR", str(tmp_path / "data"))
    return desktop_window


class _FakeSingleInstance:
    def __init__(self, _data_dir):
        self.first = True

    def listen(self, _cb):
        pass


def test_bug25_resolve_start_port_skips_excluded_and_occupied_and_reuses_ours(dw, monkeypatch):
    netsh_out = (
        "\nProtocol tcp Port Exclusion Ranges\n\n"
        "Start Port    End Port\n"
        "----------    --------\n"
        "      8010        8012\n"
        "      9000        9010\n"
    )
    monkeypatch.setattr(
        dw.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(stdout=netsh_out, returncode=0),
    )
    monkeypatch.setattr(dw, "_server_state", lambda p: "other" if p == 8013 else "free")
    monkeypatch.setattr(dw, "_port_bindable", lambda host, p: p >= 8014)

    assert dw._reserved_port_ranges() == [(8010, 8012), (9000, 9010)]
    assert dw._resolve_start_port(8010, "127.0.0.1") == 8014

    # Reuses "ours" immediately on preferred port even if unbindable
    monkeypatch.setattr(dw, "_server_state", lambda p: "ours" if p == 8010 else "free")
    monkeypatch.setattr(dw, "_port_bindable", lambda host, p: False)
    assert dw._resolve_start_port(8010, "127.0.0.1") == 8010


def test_bug25_main_default_port_probes_to_free_port(dw, monkeypatch):
    monkeypatch.setattr(dw, "NO_CONSOLE", False)
    monkeypatch.setattr(dw, "SingleInstance", _FakeSingleInstance)
    monkeypatch.setattr(dw, "_resolve_start_port", lambda pref, host: 8015)
    monkeypatch.setattr(dw, "_server_state", lambda p: "free")
    monkeypatch.setattr(dw, "_webview2_ready", lambda: False)

    started: list[tuple[str, int]] = []

    class _FakeServer:
        def __init__(self, host, port, log=None):
            started.append((host, port))

        def start(self):
            pass

    monkeypatch.setattr(dw, "Server", _FakeServer)
    monkeypatch.setattr(dw, "_browser_fallback", lambda server, port: 0 if port == 8015 else 99)

    assert dw.main([]) == 0
    assert started == [("127.0.0.1", 8015)]


def test_bug25_explicit_occupied_port_shows_messagebox_under_noconsole(dw, monkeypatch):
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        monkeypatch.setattr(dw, "NO_CONSOLE", True)
        monkeypatch.setattr(dw, "SingleInstance", _FakeSingleInstance)
        monkeypatch.setattr(dw, "_server_state", lambda p: "other")
        monkeypatch.setenv("OWNLENS_LANG", "en")

        boxes: list[str] = []
        monkeypatch.setattr(dw, "_show_error_box", lambda msg, title=dw.TITLE: boxes.append(msg))

        rc = dw.main(["--port", "8010"])
        assert rc == 2
        assert len(boxes) == 1
        assert "8010" in boxes[0]
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err


def test_bug25_exhausted_ports_shows_messagebox_under_noconsole(dw, monkeypatch):
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        monkeypatch.setattr(dw, "NO_CONSOLE", True)
        monkeypatch.setattr(dw, "SingleInstance", _FakeSingleInstance)
        monkeypatch.setattr(dw, "_resolve_start_port", lambda pref, host: None)
        monkeypatch.setenv("OWNLENS_LANG", "zh-Hant")

        boxes: list[str] = []
        monkeypatch.setattr(dw, "_show_error_box", lambda msg, title=dw.TITLE: boxes.append(msg))

        rc = dw.main([])
        assert rc == 2
        assert len(boxes) == 1
        assert "8010" in boxes[0]
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err


def test_bug25_noconsole_missing_webview2_spawns_python_console_before_server_start(dw, monkeypatch):
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        monkeypatch.setattr(dw, "NO_CONSOLE", True)
        monkeypatch.setattr(dw, "SingleInstance", _FakeSingleInstance)
        monkeypatch.setattr(dw, "_resolve_start_port", lambda pref, host: 8012)
        monkeypatch.setattr(dw, "_webview2_ready", lambda: False)
        monkeypatch.setattr(sys, "executable", r"C:\fake\.venv\Scripts\pythonw.exe")

        def _forbidden_server(*_a, **_kw):
            raise AssertionError("Server must not be constructed when WebView2 is missing under NO_CONSOLE")

        monkeypatch.setattr(dw, "Server", _forbidden_server)

        states = iter(["free", "free", "ours"])
        monkeypatch.setattr(dw, "_server_state", lambda _p: next(states))
        monkeypatch.setattr(dw.time, "sleep", lambda _s: None)

        opened: list[str] = []
        import webbrowser
        monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

        popen_calls: list[tuple[list[str], dict]] = []

        class _FakeProc:
            returncode = None

            def poll(self):
                return None

        def _fake_popen(cmd, **kw):
            popen_calls.append((cmd, kw))
            return _FakeProc()

        monkeypatch.setattr(dw.subprocess, "Popen", _fake_popen)

        rc = dw.main(["--host", "127.0.0.1"])
        assert rc == 0
        assert len(popen_calls) == 1
        cmd, kw = popen_calls[0]
        assert Path(cmd[0]).name.lower() == "python.exe"
        assert Path(cmd[0]).parent == Path(r"C:\fake\.venv\Scripts")
        assert cmd[1:] == ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8012"]
        assert kw["creationflags"] == subprocess.CREATE_NEW_CONSOLE
        assert kw["env"]["LIS_SERVER_HOST"] == "127.0.0.1"
        assert kw["env"]["LIS_SERVER_PORT"] == "8012"
        assert opened == ["http://127.0.0.1:8012/"]
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err


def test_bug25_noconsole_missing_webview2_when_ours_only_opens_browser(dw, monkeypatch):
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        monkeypatch.setattr(dw, "NO_CONSOLE", True)
        monkeypatch.setattr(dw, "SingleInstance", _FakeSingleInstance)
        monkeypatch.setattr(dw, "_resolve_start_port", lambda pref, host: 8010)
        monkeypatch.setattr(dw, "_server_state", lambda _p: "ours")
        monkeypatch.setattr(dw, "_webview2_ready", lambda: False)
        monkeypatch.setattr(dw, "Server", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no Server")))
        monkeypatch.setattr(dw.subprocess, "Popen", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no Popen")))

        opened: list[str] = []
        import webbrowser
        monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

        assert dw.main([]) == 0
        assert opened == ["http://127.0.0.1:8010/"]
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err


def test_bug25_noconsole_missing_webview2_returns_child_exit_code_on_early_exit(dw, monkeypatch):
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        monkeypatch.setattr(dw, "NO_CONSOLE", True)
        monkeypatch.setattr(dw, "SingleInstance", _FakeSingleInstance)
        monkeypatch.setattr(dw, "_resolve_start_port", lambda pref, host: 8019)
        monkeypatch.setattr(dw, "_server_state", lambda _p: "free")
        monkeypatch.setattr(dw, "_webview2_ready", lambda: False)

        class _DeadProc:
            returncode = 7

            def poll(self):
                return 7

        monkeypatch.setattr(dw.subprocess, "Popen", lambda *_a, **_kw: _DeadProc())
        assert dw.main([]) == 7
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err


def test_bug25_real_port_bindable_detects_in_use_port(dw):
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        assert dw._port_bindable("127.0.0.1", port) is False
    assert dw._port_bindable("127.0.0.1", port) is True

