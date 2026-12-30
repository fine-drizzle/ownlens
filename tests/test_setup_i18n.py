"""Localization and syntax checks for scripts/setup.ps1."""
from __future__ import annotations

import codecs
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SETUP_PS1 = ROOT / "scripts" / "setup.ps1"


def test_setup_ps1_starts_with_utf8_bom():
    raw = SETUP_PS1.read_bytes()
    assert raw.startswith(codecs.BOM_UTF8)


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_setup_ps1_parses_without_syntax_errors():
    ps_code = (
        "$errs = $null; $t = $null; "
        "[System.Management.Automation.Language.Parser]::ParseFile("
        f"'{str(SETUP_PS1).replace(chr(39), chr(39)*2)}', [ref]$t, [ref]$errs) | Out-Null; "
        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_code],
        capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_setup_ps1_resolve_ui_lang_and_message_catalog(tmp_path):
    text = SETUP_PS1.read_text(encoding="utf-8-sig")
    m = re.search(r"^function Resolve-UiLang \{.*?^\}", text, re.M | re.S)
    assert m, "Resolve-UiLang not found"
    msg_m = re.search(r"^\$script:Msg = @\{.*?^\}", text, re.M | re.S)
    assert msg_m, "$script:Msg not found"

    used_keys = sorted(set(re.findall(r"\bT\s+'([a-z0-9_]+)'", text)))
    assert used_keys, "Expected T '<key>' calls in setup.ps1"

    probe = tmp_path / "probe.ps1"
    probe.write_text(
        "\r\n".join([
            "$ErrorActionPreference = 'Stop'",
            m.group(0),
            msg_m.group(0),
            "$langs = @('en-US','fr-FR','zh-TW','zh-HK','zh-CN','zh','ja-JP') | ForEach-Object { Resolve-UiLang -CultureName $_ }",
            "$missing = @()",
            "$keys = @(" + ",".join(f"'{k}'" for k in used_keys) + ")",
            "foreach ($k in $keys) {",
            "  if (-not $script:Msg.ContainsKey($k)) { $missing += \"missing:$k\"; continue }",
            "  foreach ($loc in @('en','zh-Hant','zh-Hans','ja')) {",
            "    if ([string]::IsNullOrWhiteSpace($script:Msg[$k][$loc])) { $missing += \"empty:$k/$loc\" }",
            "  }",
            "}",
            "Write-Output (@{ langs = $langs; missing = $missing } | ConvertTo-Json -Compress)",
        ]),
        encoding="utf-8-sig",
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(probe)],
        capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip())
    assert data["langs"] == ["en", "en", "zh-Hant", "zh-Hant", "zh-Hans", "zh-Hans", "ja"]
    assert data["missing"] == []
