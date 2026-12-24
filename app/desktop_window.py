"""Desktop window shell: the same server, shown in a native window.

``python -m app.desktop_window`` starts the same uvicorn app the browser
launcher starts (as a child process, so a server crash cannot take the
window down and pywebview's per-request Python callbacks never compete with
the server for the GIL), shows a loading page right away, switches to the
app once ``/healthz`` answers, and stops the server when the window closes.
If a server of ours is already answering on the port it attaches to that one
instead and leaves it running on close.

Window behaviour:

* closing while the server is still running shows a "closing safely" page
  until the server has finished its own shutdown (job workers included);
* one window per library: launching again brings the existing window to
  the front instead of opening a second one;
* own icon and taskbar identity instead of python.exe's;
* under ``pythonw`` (no console) everything is logged to ``logs/``;
* privacy: a notification-area (tray) icon; minimizing hides the window
  from the taskbar into it; the app locks (back to the login screen) a set
  time after being minimized; a global hotkey locks and hides it at once.
  Settings live in ``<data>/desktop_window.json`` and are edited from the
  settings page through ``window.pywebview.api`` (see HostApi).

The window is a WebView2 (Edge) control, so the frontend is unchanged; the
browser and LAN launch modes keep working as before.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import html
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path

# pythonw 沒有主控台:sys.stdout/stderr 是 None。要在 import webview 之前記下來——
# 它的相依套件會把兩者換成寫到 nul 的檔案，之後就看不出來了，日誌也全被吞掉。
NO_CONSOLE = sys.stdout is None or sys.stderr is None

import webview  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
ICON = BASE_DIR / "static" / "app.ico"
TITLE = "OwnLens"
APP_ID = "OwnLens.Desktop"
# = static/styles.css 的 --bg(深色);WebView2 在頁面畫出來之前先塗這個色,不會白閃。
BACKGROUND = "#161826"
READY_TIMEOUT_S = 180
# main._lifespan 的關機會先等 job worker 30 秒(jobs.join(timeout=30));
# 寬限期要比它長，否則等於每次都在它收尾到一半時硬砍。
STOP_GRACE_S = 45

_PAGE = """<!doctype html><meta charset="utf-8">
<style>
  html,body{{margin:0;height:100%;background:#161826;color:#c9cbe0;
    font:15px/1.6 "Segoe UI","Microsoft JhengHei",sans-serif}}
  body{{display:grid;place-items:center}}
  .box{{text-align:center;max-width:32em;padding:0 24px}}
  .dot{{display:inline-block;width:8px;height:8px;margin:0 3px;border-radius:50%;
    background:#cf9a52;animation:b 1s infinite alternate}}
  .dot:nth-child(2){{animation-delay:.2s}}.dot:nth-child(3){{animation-delay:.4s}}
  @keyframes b{{to{{opacity:.2}}}}
  small{{color:#7d8099}} .err{{color:#e7c3c3}} pre{{color:#9a9cb3;white-space:pre-wrap}}
</style>
<div class="box">{body}</div>"""
_DOTS = '<div><span class="dot"></span><span class="dot"></span><span class="dot"></span></div>'

LOADING_HTML = _PAGE.format(
    body=_DOTS
    + "<p>正在啟動… / Starting…</p>"
    + "<small>只在這台電腦上執行，不會連到外部網路 · Runs locally on this PC only</small>")
CLOSING_HTML = _PAGE.format(
    body=_DOTS
    + "<p>正在安全關閉… / Closing safely…</p>"
    + "<small>等背景工作停在安全的地方、資料寫完再結束（通常幾秒，有工作在跑時最多約 30 秒），請不要強制結束。"
    + "<br>Waiting for background jobs and data to finish safely (usually a few seconds, up to ~30s).</small>")


# 鎖定時先換成這頁(把 app 的頁面整個卸掉:影片停、進行中的請求斷掉),
# 再刪登入 cookie、載回原網址 → app 自己的登入畫面。
LOCKED_HTML = _PAGE.format(body="")


def _error_html(detail: str) -> str:
    return _PAGE.format(
        body='<p class="err">伺服器沒有啟動成功 / Could not start the server</p>'
             f'<pre>{html.escape(detail)}</pre>')


def _log(msg: str) -> None:
    print(f"[desktop] {msg}", file=sys.stderr, flush=True)


def _server_state(port: int) -> str:
    """'ours' / 'other' / 'free' — same rule as setup.ps1 Get-PortState."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
            body = json.loads(r.read().decode("utf-8", "replace"))
            return "ours" if body.get("status") == "ok" else "other"
    except urllib.error.HTTPError:
        return "other"
    except (OSError, ValueError):
        return "free"


def _open_log(name: str):
    LOG_DIR.mkdir(exist_ok=True)
    f = open(LOG_DIR / name, "a", encoding="utf-8", buffering=1)
    f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    return f


# ---------- 子行程跟著視窗走 ----------
# 視窗行程被工作管理員砍掉、或 Python 直接崩潰時,atexit 不會跑;
# 把伺服器放進 KILL_ON_JOB_CLOSE 的 Job Object,系統會替我們收屍，
# 不會留下一個還握著資料庫的孤兒 uvicorn。

class _JobLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JobLimits),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _kill_with_parent(proc: subprocess.Popen) -> object | None:
    """Tie ``proc`` to this process's lifetime. Returns the job handle (keep it alive)."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    handle = kernel32.OpenProcess(0x0001 | 0x0100, False, proc.pid)  # TERMINATE | SET_QUOTA
    if handle:
        kernel32.AssignProcessToJobObject(job, handle)
        kernel32.CloseHandle(handle)
    return job


class Server:
    def __init__(self, host: str, port: int, log=None):
        self.host, self.port = host, port
        self.log = log                      # None = 印在啟動它的主控台
        self.proc: subprocess.Popen | None = None
        self._job = None
        # 停止訊號(見 app/desktop_server.py):沒有主控台的子行程收不到 Ctrl+Break。
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.SetEvent.argtypes = [wintypes.HANDLE]
        k32.SetEvent.restype = wintypes.BOOL
        self._k32 = k32
        self._stop_name = f"Local\\{APP_ID}.stop.{os.getpid()}.{port}"
        self._stop_event = k32.CreateEventW(None, True, False, self._stop_name)

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "app.desktop_server", self.host, str(self.port),
             self._stop_name, str(os.getpid())],
            cwd=BASE_DIR, stdin=subprocess.DEVNULL,
            stdout=self.log, stderr=subprocess.STDOUT if self.log else None,
            creationflags=subprocess.CREATE_NO_WINDOW if self.log else 0)
        self._job = _kill_with_parent(self.proc)

    def running(self) -> bool:
        return bool(self.proc) and self.proc.poll() is None

    def stop(self, grace_s: float = STOP_GRACE_S) -> None:
        if not self.running():
            return
        started = time.monotonic()
        try:
            self._k32.SetEvent(self._stop_event)
            self.proc.wait(grace_s)
            _log(f"server exited ({self.proc.returncode}) after {time.monotonic() - started:.1f}s")
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            _log(f"server killed after {grace_s}s grace")


# ---------- 單一實例 ----------
# 同一個圖庫只開一個視窗。第二次啟動只叫醒第一個(還原、帶到最前面)就結束。
# Windows 只讓「使用者剛操作的行程」搶前景，所以由第二個行程先
# AllowSetForegroundWindow,再通知第一個自己 SetForegroundWindow。

class SingleInstance:
    def __init__(self, data_dir: Path):
        key = hashlib.sha1(str(data_dir.resolve()).lower().encode()).hexdigest()[:12]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.SetEvent.argtypes = [wintypes.HANDLE]
        k32.SetEvent.restype = wintypes.BOOL
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        self._k32 = k32
        self._mutex = k32.CreateMutexW(None, True, f"Local\\{APP_ID}.{key}.lock")
        self.first = ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS
        self._event = k32.CreateEventW(None, False, False, f"Local\\{APP_ID}.{key}.activate")

    def activate_existing(self) -> None:
        u32 = ctypes.windll.user32
        u32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
        u32.AllowSetForegroundWindow.restype = wintypes.BOOL
        u32.AllowSetForegroundWindow(wintypes.DWORD(-1))  # ASFW_ANY
        self._k32.SetEvent(self._event)

    def listen(self, on_activate) -> None:
        def loop():
            while self._k32.WaitForSingleObject(self._event, 0xFFFFFFFF) == 0:
                on_activate()
        threading.Thread(target=loop, name="single-instance", daemon=True).start()


# ---------- 隱私設定 ----------
# 存在資料夾裡(跟著圖庫走，同 webview2 設定檔)。設定頁經 HostApi 讀寫，
# 不經伺服器:這些只是視窗殼的行為，瀏覽器/LAN 模式沒有意義。

SETTINGS_FILE = "desktop_window.json"
LOCK_NEVER = -1
LOCK_CHOICES = (LOCK_NEVER, 0, 1, 5, 15, 30, 60)   # 縮小後幾分鐘鎖定;0 = 立即
HOTKEY_MODS = {"ctrl": 0x2, "alt": 0x1, "shift": 0x4, "win": 0x8}
DEFAULT_SETTINGS = {
    "minimize_to_tray": True,
    "lock_after_min": 5,
    "hotkey": {"mods": ["ctrl", "alt"], "key": "KeyL"},
}


def hotkey_vk(code: str) -> int | None:
    """KeyboardEvent.code → Windows virtual-key code (the keys we allow)."""
    if len(code) == 4 and code.startswith("Key") and "A" <= code[3] <= "Z":
        return ord(code[3])
    if len(code) == 6 and code.startswith("Digit") and code[5].isdigit():
        return ord(code[5])
    if code.startswith("F") and code[1:].isdigit() and 1 <= int(code[1:]) <= 12:
        return 0x6F + int(code[1:])
    return {"Space": 0x20, "Backquote": 0xC0, "Pause": 0x13}.get(code)


def normalize_hotkey(hk) -> dict | None:
    """Validated {"mods": [...], "key": code} or None (= no hotkey).

    Needs Ctrl, Alt or Win unless the key is F1–F12/Pause, so a bare letter
    can never be swallowed system-wide."""
    if not isinstance(hk, dict):
        return None
    key = hk.get("key")
    mods = [m for m in HOTKEY_MODS if m in (hk.get("mods") or [])]
    if not isinstance(key, str) or hotkey_vk(key) is None:
        return None
    if not set(mods) - {"shift"} and not (key.startswith("F") or key == "Pause"):
        return None
    return {"mods": mods, "key": key}


def hotkey_label(hk: dict | None) -> str:
    if not hk:
        return ""
    key = hk["key"]
    key = key[3:] if key.startswith("Key") else key[5:] if key.startswith("Digit") else \
        {"Backquote": "`"}.get(key, key)
    return "+".join([m.capitalize() for m in hk["mods"]] + [key])


def load_settings(path: Path) -> dict:
    s = dict(DEFAULT_SETTINGS)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return s
    if isinstance(raw, dict):
        s.update(clean_settings({**s, **raw}))
    return s


def clean_settings(raw: dict) -> dict:
    lock = raw.get("lock_after_min")
    return {
        "minimize_to_tray": bool(raw.get("minimize_to_tray", True)),
        "lock_after_min": lock if lock in LOCK_CHOICES else DEFAULT_SETTINGS["lock_after_min"],
        "hotkey": normalize_hotkey(raw.get("hotkey")),
    }


def save_settings(path: Path, s: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------- 全域快捷鍵 ----------
# RegisterHotKey 綁在呼叫它的執行緒上，要那條執行緒自己跑訊息迴圈。
# 換快捷鍵也得在同一條執行緒做：丟一個 WM_APP 叫醒它。

WM_HOTKEY, WM_APP, WM_QUIT = 0x0312, 0x8000, 0x0012
MOD_NOREPEAT = 0x4000


class GlobalHotkey:
    def __init__(self, on_press):
        self._on_press = on_press
        self._u32 = ctypes.WinDLL("user32", use_last_error=True)
        self._u32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        self._u32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        self._u32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        self._u32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                           wintypes.UINT, wintypes.UINT, wintypes.UINT]
        self._u32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self._tid = 0
        self._ready = threading.Event()
        self._call_lock = threading.Lock()
        self._request: dict | None = None
        self._result = threading.Event()
        self._ok = False
        threading.Thread(target=self._loop, name="global-hotkey", daemon=True).start()
        self._ready.wait(5)

    def set(self, hk: dict | None) -> bool:
        """Register ``hk`` (None = none). False = another program already owns it."""
        with self._call_lock:
            self._request = {"hk": hk}
            self._result.clear()
            self._u32.PostThreadMessageW(self._tid, WM_APP, 0, 0)
            if not self._result.wait(5):
                self._request = None
                return False
            return self._ok

    def stop(self) -> None:
        if self._tid:
            self._u32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)

    def _loop(self) -> None:
        msg = wintypes.MSG()
        self._u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # 建立這條執行緒的訊息佇列
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
        self._ready.set()
        while self._u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                try:
                    self._on_press()
                except Exception as exc:
                    _log(f"hotkey handler failed: {exc}")
            elif msg.message == WM_APP and self._request is not None:
                hk, self._request = self._request["hk"], None
                self._u32.UnregisterHotKey(None, 1)
                self._ok = True
                if hk:
                    mods = sum(HOTKEY_MODS[m] for m in hk["mods"]) | MOD_NOREPEAT
                    self._ok = bool(self._u32.RegisterHotKey(None, 1, mods, hotkey_vk(hk["key"])))
                self._result.set()
        self._u32.UnregisterHotKey(None, 1)


class HostApi:
    """``window.pywebview.api`` — what the settings page may call.

    pywebview exposes every public attribute recursively, so all state stays
    behind underscore names."""

    def __init__(self, app: "DesktopApp"):
        self._app = app

    def get_settings(self) -> dict:
        return self._app.settings_payload()

    def set_settings(self, changes: dict) -> dict:
        return self._app.update_settings(changes if isinstance(changes, dict) else {})

    def pause_hotkey(self, paused: bool) -> None:
        """While the page records a new combination, the old one must not fire."""
        self._app.pause_hotkey(bool(paused))

    def lock_now(self) -> None:
        self._app.lock(hide=True)

    def set_labels(self, labels: dict) -> None:
        """Tray menu text in the page's language (the host has no i18n of its own)."""
        if isinstance(labels, dict):
            self._app.set_tray_labels({k: str(v)[:60] for k, v in labels.items()})


class DesktopApp:
    def __init__(self, server: Server | None, port: int, data_dir: Path | None = None):
        self.server, self.port = server, port
        self.window: webview.Window | None = None
        self.closing = False      # 已按下關閉、正在等伺服器收尾
        self.closed_ok = False    # 收尾完成，下一次 closing 放行
        self.settings_path = (data_dir or BASE_DIR / "data") / SETTINGS_FILE
        self.settings = load_settings(self.settings_path)
        self.hotkey: GlobalHotkey | None = None
        self.hotkey_ok = True
        self._tray = None
        self._tray_items: dict = {}
        self._normal_state = None  # 縮小前是一般還是最大化，還原時回到那個狀態
        self._hidden = False
        self._lock_timer: threading.Timer | None = None
        self._lock_busy = threading.Lock()
        self._page_loaded = threading.Event()

    # --- 啟動 ---
    def wait_ready(self) -> None:
        deadline = time.monotonic() + READY_TIMEOUT_S
        where = f"詳細訊息在 {LOG_DIR / 'server.log'}" if self.server and self.server.log \
            else "詳細訊息在啟動時的主控台視窗。"
        while time.monotonic() < deadline and not self.closing:
            if self.server and not self.server.running():
                self.window.load_html(_error_html(f"離開碼 {self.server.proc.returncode}。{where}"))
                return
            if _server_state(self.port) == "ours":
                if not self.closing:
                    self.window.load_url(f"http://127.0.0.1:{self.port}/")
                return
            time.sleep(0.3)
        if not self.closing:
            self.window.load_html(_error_html(f"等了 {READY_TIMEOUT_S} 秒還沒有回應。{where}"))

    # --- 關閉 ---
    def on_closing(self) -> bool:
        """pywebview closing handler (runs on the UI thread; False cancels the close)."""
        if self.closed_ok or not (self.server and self.server.running()):
            return True
        if not self.closing:
            self.closing = True
            threading.Thread(target=self._shutdown, name="desktop-shutdown", daemon=True).start()
        return False  # 收尾中再按一次關閉也不理，免得變成硬砍

    def _shutdown(self) -> None:
        try:
            self.window.load_html(CLOSING_HTML)
        except Exception as exc:
            _log(f"closing page failed: {exc}")
        self.server.stop()
        self.closed_ok = True
        self.window.destroy()

    def _ui(self, fn, wait: bool = True) -> None:
        """Run ``fn`` on the WinForms UI thread."""
        # CLR 在 pywebview 選定 WinForms 後才載得到
        from System import Action
        form = self.window.native
        if form.InvokeRequired:
            form.Invoke(Action(fn)) if wait else form.BeginInvoke(Action(fn))
        else:
            fn()

    # --- 第二次啟動、系統匣點兩下 ---
    def bring_to_front(self) -> None:
        if self.window is None:
            return
        try:
            from System.Windows.Forms import FormWindowState
            form = self.window.native

            def front():
                self._hidden = False
                if not form.Visible:
                    form.Show()
                if form.WindowState == FormWindowState.Minimized:
                    form.WindowState = self._normal_state or FormWindowState.Normal
                form.Activate()
                u32 = ctypes.windll.user32
                u32.SetForegroundWindow.argtypes = [wintypes.HWND]
                u32.SetForegroundWindow.restype = wintypes.BOOL
                u32.SetForegroundWindow(wintypes.HWND(form.Handle.ToInt64()))
            self._ui(front)
            self._cancel_lock_timer()
        except Exception as exc:
            _log(f"bring to front failed: {exc}")

    def hide_to_tray(self) -> None:
        def hide():
            self._hidden = True
            self.window.native.Hide()  # Hide 才會離開工作列;改 ShowInTaskbar 會重建視窗把 WebView2 弄壞
        self._ui(hide)

    # --- 系統匣 ---
    def install_tray(self) -> None:
        """Tray icon + minimize hook. Runs once the form exists (``shown``)."""
        def setup():
            from System.Drawing import Icon
            from System.Windows.Forms import (ContextMenuStrip, FormWindowState, MouseButtons,
                                              NotifyIcon, ToolStripSeparator)
            form = self.window.native
            tray = NotifyIcon()
            tray.Icon = Icon(str(ICON)) if ICON.is_file() else form.Icon
            tray.Text = TITLE
            menu = ContextMenuStrip()
            items = {}
            for key, text, fn in (("show", "顯示視窗", self.bring_to_front),
                                  ("lock", "立即鎖定", lambda: self.lock(hide=True)),
                                  (None, None, None),
                                  ("quit", "結束", self.quit)):
                if key is None:
                    menu.Items.Add(ToolStripSeparator())
                    continue
                item = menu.Items.Add(text)
                # 選單事件在 UI 執行緒上;要等待的工作丟到別條，免得卡住訊息迴圈
                item.Click += lambda _s, _e, fn=fn: threading.Thread(target=fn, daemon=True).start()
                items[key] = item
            tray.ContextMenuStrip = menu

            def clicked(_s, args):
                if args.Button == MouseButtons.Left:
                    threading.Thread(target=self.bring_to_front, daemon=True).start()
            tray.MouseClick += clicked
            tray.Visible = True
            self._tray, self._tray_items = tray, items

            def resized(_s, _e):
                if form.WindowState == FormWindowState.Minimized:
                    if not self._hidden:
                        self._on_minimized()
                else:
                    self._normal_state = form.WindowState
                    self._cancel_lock_timer()  # 從工作列還原(沒開縮到系統匣時)
            form.Resize += resized
            self._normal_state = form.WindowState
        try:
            self._ui(setup)
        except Exception as exc:  # 失敗只少了系統匣，視窗照常
            _log(f"tray setup failed: {exc}")
        self.apply_hotkey()

    def remove_tray(self) -> None:
        tray, self._tray = self._tray, None
        if tray is not None:
            try:  # 不 Dispose 的話，系統匣會留一個滑過才消失的殘影
                tray.Visible = False
                tray.Dispose()
            except Exception as exc:
                _log(f"tray cleanup failed: {exc}")

    def set_tray_labels(self, labels: dict) -> None:
        def apply():
            for key, item in self._tray_items.items():
                if labels.get(key):
                    item.Text = labels[key]
        if self._tray_items:
            self._ui(apply)

    def _on_minimized(self) -> None:
        if self.closing:
            return
        if self.settings["minimize_to_tray"]:
            # Resize 事件裡直接 Hide 會打斷 WinForms 的縮小流程，排到之後做
            from System import Action
            self.window.native.BeginInvoke(Action(lambda: self.hide_to_tray()))
        self._start_lock_timer()

    # --- 鎖定 ---
    def _start_lock_timer(self) -> None:
        self._cancel_lock_timer()
        minutes = self.settings["lock_after_min"]
        if minutes == LOCK_NEVER:
            return
        if minutes == 0:
            threading.Thread(target=self.lock, daemon=True).start()
            return
        self._lock_timer = threading.Timer(minutes * 60, self.lock)
        self._lock_timer.daemon = True
        self._lock_timer.start()

    def _cancel_lock_timer(self) -> None:
        if self._lock_timer is not None:
            self._lock_timer.cancel()
            self._lock_timer = None

    def on_loaded(self) -> None:
        self._page_loaded.set()

    def lock(self, hide: bool = False) -> None:
        """Back to the login screen; ``hide`` also takes the window off screen first."""
        if self.closing or self.window is None:
            return
        if hide:
            try:
                self.hide_to_tray()
            except Exception as exc:
                _log(f"hide failed: {exc}")
        self._cancel_lock_timer()
        if not self._lock_busy.acquire(blocking=False):
            return  # 快捷鍵連按:正在鎖了
        try:
            self._lock_page()
        except Exception as exc:
            _log(f"lock failed: {exc}")
        finally:
            self._lock_busy.release()

    def _lock_page(self) -> None:
        origin = f"http://127.0.0.1:{self.port}"
        url = str(self.window.get_current_url() or "")
        on_app = url.startswith(origin + "/")
        if on_app:
            # 伺服器端也順便遞增 session_version,讓本機或區網既有 Cookie 立即作廢。
            try:
                self.window.evaluate_js(
                    "fetch('/api/auth/logout', {method:'POST', credentials:'include'}).catch(()=>{})"
                )
            except Exception:
                pass
            # 先卸掉 app 的頁面再刪 cookie:頁面還在時，飛行中的請求回來會帶著
            # 續期的 Set-Cookie(auth_gate 的 sliding expiry),等於刪了又被補回去。
            self._page_loaded.clear()
            self.window.load_html(LOCKED_HTML)
            self._page_loaded.wait(3)

        def forget():
            core = self.window.native.browser.webview.CoreWebView2
            if core is not None:
                core.CookieManager.DeleteCookies("lis_session", origin + "/")
        self._ui(forget)
        if on_app and not self.closing:
            self.window.load_url(url)  # 同一個畫面的網址，登入後回到原處
        _log("locked")

    def pause_hotkey(self, paused: bool) -> None:
        if self.hotkey:
            self.hotkey.set(None if paused else self.settings["hotkey"])

    def apply_hotkey(self) -> None:
        if self.hotkey is None:
            self.hotkey = GlobalHotkey(lambda: threading.Thread(
                target=self.lock, kwargs={"hide": True}, daemon=True).start())
        self.hotkey_ok = self.hotkey.set(self.settings["hotkey"])
        if not self.hotkey_ok:
            _log(f"hotkey {hotkey_label(self.settings['hotkey'])} is taken by another program")

    # --- 設定(HostApi) ---
    def settings_payload(self) -> dict:
        return {**self.settings, "hotkey_label": hotkey_label(self.settings["hotkey"]),
                "hotkey_ok": self.hotkey_ok, "lock_choices": list(LOCK_CHOICES),
                "hidden": self._hidden}

    def update_settings(self, changes: dict) -> dict:
        allowed = {k: v for k, v in changes.items() if k in DEFAULT_SETTINGS}
        if "hotkey" in allowed and allowed["hotkey"] is not None \
                and normalize_hotkey(allowed["hotkey"]) is None:
            return {**self.settings_payload(), "error": "invalid_hotkey"}
        self.settings = clean_settings({**self.settings, **allowed})
        try:
            save_settings(self.settings_path, self.settings)
        except OSError as exc:
            _log(f"saving {self.settings_path} failed: {exc}")
        if "hotkey" in allowed:
            self.apply_hotkey()
        return self.settings_payload()

    def quit(self) -> None:
        self.bring_to_front()  # 看得到「正在安全關閉…」,不會以為當掉
        self.window.destroy()


def _hook_webview(window: webview.Window) -> None:
    """HTML fullscreen → real fullscreen; right-click menu only where it helps.

    WebView2 only reports element.requestFullscreen(); without the hook the
    "fullscreen" video player just fills the window (pywebview 6.2 does not
    wire it up itself).
    """
    state = {"fs": False, "hooked": False}

    def changed(sender, _args):
        want = bool(sender.ContainsFullScreenElement)
        if want != state["fs"]:
            state["fs"] = want
            window.toggle_fullscreen()

    def context_menu(_sender, args):
        # pywebview 非 debug 時整個關掉右鍵選單，搜尋框就不能右鍵貼上。
        # 只在可編輯欄位與選取文字時放行;其他地方維持「像程式」不跳瀏覽器選單。
        target = args.ContextMenuTarget
        if not (target.IsEditable or target.HasSelection):
            args.Handled = True

    def hook():
        if state["hooked"]:
            return
        core = window.native.browser.webview.CoreWebView2
        if core is None:
            return
        core.ContainsFullScreenElementChanged += changed
        core.Settings.AreDefaultContextMenusEnabled = True
        core.ContextMenuRequested += context_menu
        state["hooked"] = True

    def on_loaded():
        try:
            from System import Action
            window.native.Invoke(Action(hook))
        except Exception as exc:  # 失敗只少了全螢幕與右鍵，不影響其他功能
            _log(f"webview hook failed: {exc}")

    window.events.loaded += on_loaded


def _webview2_ready() -> bool:
    """True when pywebview will really use WebView2.

    Without the WebView2 runtime (or .NET 4.6.2+) pywebview silently falls
    back to MSHTML, i.e. the IE11 engine, which cannot run this frontend —
    the user would get a blank window instead of an error.
    """
    try:
        from webview.platforms import winforms
    except Exception as exc:  # pythonnet / .NET 載不起來
        _log(f"WinForms unavailable: {exc}")
        return False
    return winforms.renderer == "edgechromium"


def _browser_fallback(server: Server | None, port: int) -> int:
    """No usable WebView2: behave exactly like the browser launcher."""
    import webbrowser

    _log("找不到 WebView2,改用預設瀏覽器開啟。")
    deadline = time.monotonic() + READY_TIMEOUT_S
    while _server_state(port) != "ours" and time.monotonic() < deadline:
        if server and not server.running():
            return server.proc.returncode or 1
        time.sleep(0.3)
    webbrowser.open(f"http://127.0.0.1:{port}/")
    if server:
        try:
            return server.proc.wait()
        except KeyboardInterrupt:
            server.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 = 同時讓同網段手機連(LAN 模式),仍需密碼")
    ap.add_argument("--debug", action="store_true", help="開啟 DevTools 與右鍵選單")
    ap.add_argument("--check-webview2", action="store_true",
                    help="只檢查 WebView2 能不能用(離開碼 0 = 可以),setup.ps1 用")
    args = ap.parse_args(argv)

    # pythonw:自己的輸出與伺服器的輸出都改寫進 logs/。
    server_log = None
    if NO_CONSOLE:
        sys.stdout = sys.stderr = _open_log("desktop.log")
        server_log = _open_log("server.log")

    if args.check_webview2:
        return 0 if _webview2_ready() else 3

    data_dir = Path(os.environ.get("LIS_DATA_DIR", BASE_DIR / "data"))
    instance = SingleInstance(data_dir)
    if not instance.first:
        _log("已經有一個視窗開著這個圖庫，把它叫到前面。")
        instance.activate_existing()
        return 0
    # 安裝器的 AppMutex(installer/OwnLens.iss):程式開著時不讓升級或解除安裝
    # 動到 .venv——Windows 會鎖住載入中的 DLL,換到一半的環境就壞了。行程結束自動釋放。
    k32 = ctypes.WinDLL("kernel32")
    k32.CreateMutexW.restype = wintypes.HANDLE
    running_mutex = k32.CreateMutexW(None, False, f"{APP_ID}.running")  # noqa: F841

    state = _server_state(args.port)
    if state == "other":
        _log(f"連接埠 {args.port} 被其他程式占用。")
        return 2
    # 已經有一個在跑(瀏覽器模式開的)→ 接上去，關窗時不關它。
    server = None if state == "ours" else Server(args.host, args.port, server_log)
    if server:
        server.start()
    if not _webview2_ready():
        return _browser_fallback(server, args.port)

    # 工作列自己一格、用自己的圖示，不跟其他 python.exe 程式擠在一起。
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    webview.settings["ALLOW_DOWNLOADS"] = True          # 原檔下載、時刻收藏匯出
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    if os.environ.get("LIS_WEBVIEW_CDP_PORT"):  # 自動化測試用(CDP 連進 WebView2)
        webview.settings["REMOTE_DEBUGGING_PORT"] = int(os.environ["LIS_WEBVIEW_CDP_PORT"])

    app = DesktopApp(server, args.port, data_dir)
    app.window = webview.create_window(
        TITLE, html=LOADING_HTML, width=1440, height=900, min_size=(900, 600),
        background_color=BACKGROUND, text_select=True, js_api=HostApi(app))
    app.window.events.closing += app.on_closing
    app.window.events.loaded += app.on_loaded
    app.window.events.shown += app.install_tray
    app.window.events.closed += app.remove_tray
    _hook_webview(app.window)
    instance.listen(app.bring_to_front)
    try:
        webview.start(
            app.wait_ready, gui="edgechromium", debug=args.debug,
            # 預設 private_mode=True 會在每次關窗清掉 cookie 與 localStorage:
            # 每次開都要重新登入、介面偏好全部歸零。存到資料夾裡，跟著圖庫走。
            private_mode=False, storage_path=str(data_dir / "webview2"),
            icon=str(ICON) if ICON.is_file() else None)
    finally:
        if app.hotkey:
            app.hotkey.stop()
        # 正常關窗時伺服器已經收完;這裡只兜底(例如視窗建立失敗)。
        if server:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
