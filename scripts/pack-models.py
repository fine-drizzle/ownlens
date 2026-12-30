"""Offline model bundle: package downloaded model weights for air-gapped PCs.

Some users cannot reach HuggingFace or its mirrors at all. Rather than stalling
on a stuck progress bar, weights can be downloaded on an online machine and
copied over as a single archive.

Run on a machine that already has the models downloaded:

    .venv\\Scripts\\python.exe scripts\\pack-models.py

Produces dist/lis-models-YYYYMMDD.zip. Copy it to the target machine's project
folder and extract so data/models/ is in place; the app will not attempt to
download them again.

Before zipping, all hash-pinned weights (pinned_weights in app/downloads.py)
are verified so corrupted files are never transferred. The manifest comes from
app/; everything else uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Non-CJK Windows consoles (cp437/cp1252) raise UnicodeEncodeError on CJK output,
# crashing the bundler immediately on those machines.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from app import db, downloads  # noqa: E402  (requires sys.path setup above)

INSTRUCTIONS = """離線模型包 — OwnLens
================================

這個壓縮檔裡是已經下載好的本機模型權重(OpenCLIP / DINOv2 /
InsightFace 等),用於在無法連線到模型下載站的電腦上安裝。

安裝方式
--------
1. 把這個 zip 複製到目標電腦的專案資料夾(和 run.bat 同一層)。
2. 直接在該資料夾解壓縮,讓裡面的 data\\models\\... 覆蓋/合併進現有的
   data\\models。
3. 執行 run.bat。設定頁 →「系統診斷」的「已下載的模型權重」會顯示容量,
   代表已經就位;之後不會再嘗試下載。

注意
----
* 只包含模型權重,不含任何圖片、影片、標籤或資料庫——這個檔案裡沒有
  任何個人資料。
* 模型授權沿用各自來源:InsightFace buffalo_l 僅限非商業研究用途,
  完整的授權與指紋對照見專案的 docs/MODEL-LICENSES.md。
* 打包時已比對過姿態與人臉模型的 SHA-256;載入前程式還會再驗一次。
"""


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def verify(models_dir: Path) -> int:
    """Verify hash-pinned weights and return the number of files checked.

    Offline bundles are meant for machines with no internet access, so bad bytes
    must be caught at packaging time. The app also verifies before loading
    (downloads.verify_installed), but failing deep inside a job on the target
    machine is too late.

    Abort on mismatch without deleting files: they are hundreds of MB and may
    have been placed there intentionally.
    """
    checked = 0
    for item in downloads.pinned_weights():
        # pinned_weights() returns paths under local data/models; --models-dir may
        # point elsewhere, so join its relative path onto models_dir.
        path = models_dir / item["path"].relative_to(db.MODELS_DIR)
        if not path.is_file():
            continue          # Feature never enabled, so this file is expected to be absent.
        actual = downloads.sha256_file(path)
        if actual.lower() != item["sha256"].lower():
            raise SystemExit(
                f"指紋不符,已中止打包:{path}\n"
                f"  預期 {item['sha256']}\n"
                f"  實際 {actual}\n"
                "請刪除這個檔案,在這台電腦重新啟用該功能讓程式重新下載,再打包一次。")
        checked += 1
        print(f"  指紋相符 {item['label']}")
    return checked


def build(models_dir: Path, out_dir: Path) -> Path:
    if not models_dir.is_dir():
        raise SystemExit(f"找不到模型資料夾:{models_dir}\n"
                         "請先在這台電腦啟用並下載過模型,再執行一次。")
    files = sorted(p for p in models_dir.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"{models_dir} 是空的,沒有可打包的模型權重。")

    print("驗證已釘住指紋的權重…")
    checked = verify(models_dir)
    print(f"  {checked} 個檔案通過驗證"
          if checked else "  這份模型資料夾裡沒有需要驗證的檔案(姿態/人臉模型尚未下載)")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lis-models-{date.today():%Y%m%d}.zip"
    total = sum(p.stat().st_size for p in files)
    print(f"來源:{models_dir}")
    print(f"檔案:{len(files)} 個,共 {human(total)}")
    print(f"輸出:{out}")

    # Weights are already compressed binaries; ZIP_STORED is much faster with nearly identical size.
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED,
                         allowZip64=True) as zf:
        for index, path in enumerate(files, 1):
            arcname = Path("data") / "models" / path.relative_to(models_dir)
            zf.write(path, arcname.as_posix())
            print(f"\r  打包中 {index}/{len(files)}", end="", flush=True)
        zf.writestr("README-offline-models.txt", INSTRUCTIONS)
    print()
    print(f"完成:{out}({human(out.stat().st_size)})")
    print("把這個檔案複製到目標電腦的專案資料夾,就地解壓縮即可。")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="打包已下載的模型權重成離線安裝包")
    parser.add_argument("--models-dir", type=Path, default=db.MODELS_DIR,
                        help=f"模型資料夾(預設 {db.MODELS_DIR})")
    parser.add_argument("--out", type=Path, default=db.BASE_DIR / "dist",
                        help="輸出資料夾(預設 dist/)")
    args = parser.parse_args()
    build(args.models_dir, args.out)


if __name__ == "__main__":
    main()
