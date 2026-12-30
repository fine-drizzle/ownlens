"""One-page self-check ("doctor") for machines that are not a developer's.

Every check answers a question a non-programmer can act on: is this install
healthy, and if not, what exactly should they do? The result also renders as a
plain-text report they can copy into a bug report — that block plus
``logs/install.log`` should be enough to diagnose a broken install without
asking anyone to run a command. See legacy/docs/PLAN-DISTRIBUTION.md §M3.

Nothing here downloads a model, loads weights, or reads library contents. The
only outbound requests are the reachability probes, and they are opt-in
(``network=True``) precisely because the app makes no network calls at runtime
otherwise — see the privacy promise in README.md. The weight-integrity check is
opt-in for the same reason in reverse: it is the one check that reads hundreds
of megabytes off disk, so it must not slow down the page a user opens *because*
something is already broken.

Each check is individually wrapped: a check that itself explodes reports
``fail`` with the exception text instead of taking the whole page down, since
this page is what a user reaches *because* something is already broken.
"""
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from . import __version__, db, downloads, util
from .i18n import N_, tr

# Disk thresholds: model weights are 0.6–1.7GB each, and transcodes also live under data/.
DISK_FAIL_GB = 2.0
DISK_WARN_GB = 10.0
MIN_PYTHON = (3, 11)
GITHUB_TARGET = ("github.com", "https://github.com", N_("安裝器與人臉模型來源"))


def _network_targets() -> list[tuple[str, str, str]]:
    """Probe the model-weight host actually configured by the user rather than
    a hardcoded official endpoint — testing the official host when a mirror is
    configured would miss the path downloads actually take."""
    model_host = downloads.endpoint()
    label = model_host.split("//")[-1]
    return [(label, model_host, N_("模型權重來源")), GITHUB_TARGET]

_RANK = {"ok": 0, "warn": 1, "fail": 2}


def _check(key: str, label: str, fn) -> dict:
    try:
        result = fn()
    except Exception as exc:                      # noqa: BLE001 - see module docstring
        return {"key": key, "label": label, "status": "fail",
                "value": tr("檢查失敗"), "detail": f"{type(exc).__name__}: {exc}",
                "hint": tr("這個檢查本身出錯了,請把診斷報告一起附上回報。")}
    result.setdefault("hint", None)
    result.setdefault("detail", None)
    return {"key": key, "label": label, **result}


def _human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ---------- Individual checks ----------

def _python() -> dict:
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    ok = (v.major, v.minor) >= MIN_PYTHON
    return {
        "status": "ok" if ok else "warn",
        "value": version,
        "detail": sys.executable,
        "hint": None if ok else
                tr("建議 Python {version} 以上;刪掉 .venv 後重跑 run.bat 會自動建立正確版本。",
                   version=f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"),
    }


def _torch() -> dict:
    from . import models
    d = models.device_diagnosis()
    build = tr("GPU 版") if d["torch_build"] == "cuda" else tr("CPU 版")
    if d["device"] == "cuda":
        return {"status": "ok", "value": f"GPU · {d.get('gpu_name') or 'CUDA'}",
                "detail": f"torch {d['torch_version']}({build},CUDA {d['torch_cuda']})"}
    # device_diagnosis only returns a message when an NVIDIA GPU is present but unused; None if no GPU exists.
    message = d.get("message")
    return {
        "status": "warn" if message else "ok",
        "value": "CPU",
        "detail": f"torch {d['torch_version']}({build})",
        "hint": message or tr("這台電腦沒有可用的 NVIDIA 顯示卡,全部功能仍可用,只是索引較慢。"),
    }


def _onnx() -> dict:
    util.prepare_ort_gpu()
    import onnxruntime as ort
    providers = ort.get_available_providers()
    gpu = "CUDAExecutionProvider" in providers
    return {
        "status": "ok",
        "value": "GPU" if gpu else "CPU",
        "detail": f"onnxruntime {ort.__version__} · {', '.join(providers)}",
        "hint": None if gpu else
                tr("姿態(RTMPose)與人臉(SCRFD/ArcFace)走 CPU 執行,這是預設且正常的;"
                   "它們本來就對 CPU 友善,不影響結果,只影響速度。"),
    }


def _ffmpeg() -> dict:
    from . import video
    exe = video.ffmpeg_exe()
    no_window = 0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    proc = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True,
                          timeout=15, creationflags=no_window)
    if proc.returncode != 0:
        return {"status": "fail", "value": tr("無法執行"), "detail": exe,
                "hint": tr("影片相關功能會失效。刪掉 .venv 後重跑 run.bat 重裝 imageio-ffmpeg。")}
    first = (proc.stdout.decode("utf-8", "replace").splitlines() or [""])[0]
    return {"status": "ok", "value": tr("可用"), "detail": f"{first} · {exe}"}


def _data_dir() -> dict:
    target = db.DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    # Write a real temp file: read-only dirs, cloud-sync locks, and permission issues only surface on write.
    with tempfile.NamedTemporaryFile(dir=target, prefix=".lis-doctor-", delete=True):
        pass
    return {"status": "ok", "value": tr("可寫入"), "detail": str(target)}


def _disk() -> dict:
    usage = shutil.disk_usage(db.DATA_DIR if db.DATA_DIR.exists() else db.BASE_DIR)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < DISK_FAIL_GB:
        status, hint = "fail", tr("空間不足以下載模型或建立縮圖/轉檔,請先清出空間。")
    elif free_gb < DISK_WARN_GB:
        status, hint = "warn", tr("啟用新模型可能需要 0.6–1.7GB,建議保留 10GB 以上。")
    else:
        status, hint = "ok", None
    return {"status": status, "value": tr("剩餘 {free} GB", free=f"{free_gb:.1f}"),
            "detail": tr("共 {total} GB · {dir}", total=f"{usage.total / (1024 ** 3):.0f}",
                         dir=db.DATA_DIR), "hint": hint}


def _models_cache() -> dict:
    size = downloads.dir_bytes(db.MODELS_DIR)
    return {"status": "ok",
            "value": _human_bytes(size) if size else tr("尚未下載"),
            "detail": str(db.MODELS_DIR),
            "hint": None if size else
                    tr("第一次啟用模型時才會下載權重;下載後即可完全離線使用。")}


def _weights_integrity() -> list[dict]:
    """Verify that hash-pinned weight files still match their expected digests (docs/MODEL-LICENSES.md §2).

    Download and load paths already verify them once, so this catches what can
    happen *later*: disk corruption, sync-tool rewrites, antivirus "repairs",
    or an untrusted offline model pack. ONNX graphs are executed directly by
    onnxruntime, so file integrity is not just a storage concern.

    Reports one file per entry so the user knows exactly which file to delete.
    """
    results = []
    for item in downloads.pinned_weights():
        path, expected = item["path"], item["sha256"]

        def probe(path=path, expected=expected):
            if not path.is_file():
                return {"status": "ok", "value": tr("尚未下載"),
                        "detail": str(path),
                        "hint": tr("啟用對應功能時才會下載,不影響其他功能。")}
            actual = downloads.sha256_file(path)
            if actual.lower() != expected.lower():
                return {"status": "fail", "value": tr("與官方指紋不符"),
                        "detail": tr("{path}(預期 {expected}…,實際 {actual}…)",
                                     path=path, expected=expected[:12], actual=actual[:12]),
                        "hint": tr("請刪除這個檔案後重新啟用該功能,程式會重新下載並"
                                   "驗證。若它來自離線模型包,請向來源確認那個包。")}
            return {"status": "ok", "value": tr("指紋相符"),
                    "detail": tr("{path}({size})", path=path, size=_human_bytes(path.stat().st_size))}

        results.append(_check(f"weights_{item['label']}", item["label"], probe))
    return results


def _database() -> dict:
    if not db.DB_PATH.exists():
        return {"status": "ok", "value": tr("尚未建立"),
                "detail": str(db.DB_PATH),
                "hint": tr("還沒掃描過任何資料夾時是正常的。")}
    images = db.query("SELECT COUNT(*) c FROM images")[0]["c"]
    videos = db.query("SELECT COUNT(*) c FROM videos")[0]["c"]
    writable = os.access(db.DB_PATH, os.W_OK)
    size = _human_bytes(db.DB_PATH.stat().st_size)
    return {
        "status": "ok" if writable else "fail",
        "value": tr("{images} 張圖片 · {videos} 支影片", images=images, videos=videos),
        "detail": f"{db.DB_PATH}({size})",
        "hint": None if writable else tr("資料庫檔案唯讀,請檢查檔案權限或防毒軟體。"),
    }


def _install() -> dict:
    """Install stamp written by run.bat — the single most useful line for bug reports."""
    stamp = db.BASE_DIR / ".venv" / ".lis-install-stamp"
    if not stamp.exists():
        return {"status": "ok", "value": tr("無安裝紀錄"),
                "detail": str(stamp),
                "hint": tr("這個環境不是由 run.bat 建立的(例如開發者自建 venv),不影響使用。")}
    lines = [ln.strip() for ln in
             stamp.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    info = [ln for ln in lines[1:]]   # first line is the requirements hash, meaningless to users
    return {"status": "ok", "value": tr("由 run.bat 安裝"),
            "detail": " · ".join(info) if info else str(stamp)}


def _logs() -> dict:
    log = db.BASE_DIR / "logs" / "install.log"
    if not log.exists():
        return {"status": "ok", "value": tr("無"), "detail": str(log)}
    return {"status": "ok", "value": _human_bytes(log.stat().st_size),
            "detail": str(log),
            "hint": tr("回報安裝問題時請附上這個檔案。")}


def _network() -> list[dict]:
    checks = []
    for name, url, why in _network_targets():
        def probe(url=url, why=why):
            request = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(request, timeout=6) as response:
                return {"status": "ok", "value": tr("可連線(HTTP {status})", status=response.status),
                        "detail": f"{url} — {tr(why)}"}
        result = _check(f"network_{name}", name, probe)
        if result["status"] != "ok":
            result["value"] = tr("連不上")
            result["hint"] = tr("模型下載會失敗。請檢查網路、防火牆或公司代理設定;"
                                "已經下載過的模型不受影響,離線仍可使用。")
        checks.append(result)
    return checks


# ---------- Assembly ----------

def run_checks(network: bool = False, verify_weights: bool = False) -> dict:
    checks = [
        _check("python", "Python", _python),
        _check("torch", tr("PyTorch / 運算裝置"), _torch),
        _check("onnx", tr("姿態・人臉推論裝置"), _onnx),
        _check("ffmpeg", tr("影片工具 ffmpeg"), _ffmpeg),
        _check("data_dir", tr("資料夾寫入權限"), _data_dir),
        _check("disk", tr("磁碟空間"), _disk),
        _check("models_cache", tr("已下載的模型權重"), _models_cache),
        _check("database", tr("資料庫"), _database),
        _check("install", tr("安裝方式"), _install),
        _check("logs", tr("安裝紀錄檔"), _logs),
    ]
    if verify_weights:
        checks.extend(_weights_integrity())
    if network:
        checks.extend(_network())

    overall = max((c["status"] for c in checks), key=lambda s: _RANK[s], default="ok")
    return {
        "status": overall,
        "generated_at": db.now(),
        "network_checked": bool(network),
        "weights_verified": bool(verify_weights),
        "version": __version__,
        "system": {
            "platform": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "data_dir": str(db.DATA_DIR),
        },
        "checks": checks,
        "report": _report(checks),
    }


def _report(checks: list[dict]) -> str:
    """Plain-text report ready to copy into a bug report."""
    mark = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
    lines = [
        tr("OwnLens — 診斷報告") + f" (v{__version__})",
        tr("時間: {time}", time=db.now()),
        tr("系統: {system}", system=f"{platform.system()} {platform.release()} ({platform.machine()}, "
                                     f"{os.cpu_count()} cores)"),
        "",
    ]
    for c in checks:
        lines.append(f"{mark[c['status']]} {c['label']}: {c['value']}")
        if c.get("detail"):
            lines.append(f"        {c['detail']}")
        if c["status"] != "ok" and c.get("hint"):
            lines.append(f"        → {c['hint']}")
    return "\n".join(lines)
