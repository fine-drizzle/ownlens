"""Upgrade the library to Moment Collections v2 (schema 34) and run moment_sync.

The app performs the same work on startup (init_db migration + queuing a
background moment_sync job); this script runs it in the foreground so each step
is visible. Steps:

  1. Acquire the library lock — refuse if the app is running (concurrent writes
     are unsafe) and touch nothing.
  2. db.init_db(): automatically backs up the database to data/backups/ first.
  3. Print moment_sync.plan(); --dry-run stops here (migration still runs, as
     it is mandatory on startup).
  4. Run moment_sync.run_job: save full-size copies for each kept moment
     (data/moments/) and add searchable frames (loads CLIP and other models).

Usage (from the project root):
  .venv\\Scripts\\python scripts\\upgrade_moments.py [--dry-run]
Uses LIS_DATA_DIR like the app, defaulting to data/.
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db  # noqa: E402
from app.infrastructure.runtime.lock import LibraryLockBusy, LibraryProcessLock  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Avoid garbled output when redirected or piped
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="只遷移和列出要做的事,不存副本也不補幀")
    args = parser.parse_args()

    print(f"圖庫:{db.DATA_DIR}")
    lock = LibraryProcessLock(db.DATA_DIR / ".library.lock")
    try:
        lock.acquire()
    except LibraryLockBusy:
        print("app 還開著(圖庫被鎖住)。請先關掉 app 再跑這支腳本。什麼都沒動。")
        return 2
    try:
        before = db._database_schema_version()
        db.init_db()
        after = db.query("SELECT MAX(version) v FROM schema_migrations")[0]["v"]
        if before != after:
            backups = sorted(db.BACKUP_DIR.glob(f"library.pre-v{before}-to-v{after}.*.sqlite3"))
            print(f"資料庫 schema {before} → {after};備份:{backups[-1] if backups else '(找不到?)'}")
        else:
            print(f"資料庫已經是 schema {after},不用遷移。")

        from app import jobs, moment_sync
        jobs.bootstrap_handlers()
        p = moment_sync.plan()
        print(f"要做的事:原尺寸副本 {len(p['keeps'])} 張、補可搜尋的幀 {len(p['frames'])} 張、"
              f"降回參考幀 {len(p['demote'])} 張、清掉失效記錄 {len(p['gone'])} 筆")
        if args.dry_run:
            print("--dry-run:到此為止。")
            return 0
        if not any(p.values()):
            print("沒有要做的事。")
            return 0

        started = time.time()
        last = {"line": "", "state": {}}

        def report(state: dict) -> None:
            last["state"] = state
            line = (f"  [{state.get('phase')}] {state.get('done', 0)}/{state.get('total', 0)}"
                    f"  副本 {state.get('keeps', 0)}、新幀 {state.get('frames', 0)}、降回 {state.get('demoted', 0)}")
            if line != last["line"]:
                print(line, flush=True)
                last["line"] = line

        context = SimpleNamespace(job_id=0, payload={}, report_progress=report, checkpoint=lambda: None)
        moment_sync.run_job(context)
        p2 = moment_sync.plan()
        print(f"完成,花了 {time.time() - started:.0f} 秒。")
        for err in last["state"].get("errors") or []:
            print(f"  ! {err}")
        # Kept moments whose source file is missing/changed cannot save a copy, and unindexed videos cannot add frames.
        print(f"剩下:副本 {len(p2['keeps'])}、幀 {len(p2['frames'])}"
              + ("(影片索引沒開、模型載入失敗或影片忙碌;下次啟動 app 會再試)" if p2["frames"] else ""))
        # Leave other queued background jobs (e.g., moment_sync) for next app launch; plan will be empty and finish quickly.
        return 0
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
