"""setup.ps1 讀 nvidia-smi 標頭的 CUDA 版本,新舊驅動格式都要認得。

新驅動(610.88 實測)的標頭從 "Driver Version: … CUDA Version: 12.8" 改成
"KMD Version: … CUDA UMD Version: 13.3"。舊的 regex 只認前者,讀不到就回 0.0,
沒有 uv 的退路因此把 GPU 機器裝成 CPU 版 torch。
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "setup.ps1"

OLD_HEADER = """\
Tue Mar 18 10:12:01 2025
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 572.16                 Driver Version: 572.16         CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
"""

OLDER_HEADER = """\
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 516.94       Driver Version: 516.94       CUDA Version: 11.7     |
|-------------------------------+----------------------+----------------------+
"""

NEW_HEADER = """\
Wed Oct 21 22:27:24 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 610.88                 KMD Version: 610.88        CUDA UMD Version: 13.3     |
+-----------------------------------------+------------------------+----------------------+
"""

# 只有驅動版號、沒有 CUDA 欄位:不能把 610.88 / 572.16 當成 CUDA 版本。
NO_CUDA_HEADERS = [
    "| NVIDIA-SMI 610.88                 KMD Version: 610.88        CUDA UMD Version: N/A      |",
    "| NVIDIA-SMI 572.16                 Driver Version: 572.16                                 |",
]

CASES = [
    (OLD_HEADER, "12.8", "cu128"),
    (OLDER_HEADER, "11.7", "cpu"),
    (NEW_HEADER, "13.3", "cu132"),
    *[(header, "0", "cpu") for header in NO_CUDA_HEADERS],
]


def _script() -> str:
    return SCRIPT.read_text(encoding="utf-8-sig")


def _function(script: str, name: str) -> str:
    m = re.search(rf"^function {re.escape(name)} \{{\n.*?^\}}$", script, re.M | re.S)
    assert m, f"{name} not found in setup.ps1"
    return m.group(0)


def test_driver_cuda_version_uses_the_shared_header_parser():
    body = _function(_script(), "Get-DriverCudaVersion")
    assert "ConvertFrom-SmiCudaVersion" in body
    assert "[regex]" not in body   # 解析只留一份,測試測到的就是實際在用的


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_smi_header_parses_old_and_new_driver_formats(tmp_path):
    script = _script()
    lines = [
        "$ErrorActionPreference = 'Stop'",
        _function(script, "ConvertFrom-SmiCudaVersion"),
        _function(script, "Resolve-TorchVariant"),
        # Resolve-TorchVariant 會呼叫它:改成回傳目前這份樣本的解析結果
        "function Get-DriverCudaVersion { $v }",
    ]
    for header, _, _ in CASES:
        literal = header.replace("'", "''")
        lines += [
            f"$v = ConvertFrom-SmiCudaVersion -Text '{literal}'",
            "Write-Output ('{0}|{1}' -f $v.ToString([cultureinfo]::InvariantCulture), (Resolve-TorchVariant))",
        ]
    ps1 = tmp_path / "parse.ps1"
    ps1.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8-sig")

    out = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
        capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stderr
    got = out.stdout.split()
    assert got == [f"{version}|{variant}" for _, version, variant in CASES]
