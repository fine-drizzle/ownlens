"""離線模型包:把已下載的模型權重打包,搬到連不上網的電腦上使用。

用途(legacy/docs/PLAN-DISTRIBUTION.md §M4):有些使用者的網路完全連不到
HuggingFace,鏡像站也不通。與其讓他們卡在一條不動的進度條,不如在另一台
能上網的電腦上先下載好,整包複製過去。

在「已經下載好模型」的電腦上執行:

    .venv\\Scripts\\python.exe scripts\\pack-models.py

會產生 dist/lis-models-YYYYMMDD.zip。把它複製到目標電腦的專案資料夾,
解壓縮後 data/models/ 就會就位,程式啟動後不會再嘗試下載。

打包前會先驗證所有「雜湊被釘住」的權重(app/downloads.py 的 pinned_weights),
所以壞掉的檔案不會被複製到第二台電腦上。指紋清單來自 app/,其餘只用標準函式庫。
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 非中文語系的 Windows 主控台(cp437/cp1252)遇到中文會直接 UnicodeEncodeError,
# 讓打包工具在那些機器上一開口就崩潰。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from app import db, downloads  # noqa: E402  (需要先設好 sys.path)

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
    """比對釘住指紋的權重,回傳實際驗過幾個檔。

    離線包的重點就是「這台電腦連不上網,只能相信手上這個 zip」——所以壞掉的
    位元組必須擋在打包這一端。程式載入模型前也會驗(downloads.verify_installed),
    但那是在目標機器上、在一個 job 的深處才爆炸,對當事人來說已經太晚。

    對不上就中止,不自動刪檔:那是幾百 MB,而且來源可能是使用者刻意放的。
    """
    checked = 0
    for item in downloads.pinned_weights():
        # pinned_weights() 給的是本機 data/models 底下的路徑;--models-dir 可能
        # 指到別的地方,所以只取相對位置再接回去。
        path = models_dir / item["path"].relative_to(db.MODELS_DIR)
        if not path.is_file():
            continue          # 沒啟用過那個功能,本來就不會有這個檔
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

    # 權重本來就是壓過的二進位,ZIP_STORED 比 DEFLATE 快很多而且大小幾乎一樣。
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
