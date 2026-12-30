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
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from ctypes import wintypes
from pathlib import Path

# Under pythonw there is no console, so sys.stdout/stderr are None. Record this
# before importing webview — its dependencies replace them with handles to nul,
# hiding the fact and swallowing logs.
NO_CONSOLE = sys.stdout is None or sys.stderr is None

import webview  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
ICON = BASE_DIR / "static" / "app.ico"
TITLE = "OwnLens"
APP_ID = "OwnLens.Desktop"
# Matches --bg in static/styles.css (dark); WebView2 paints it before first render to avoid a white flash.
BACKGROUND = "#161826"
READY_TIMEOUT_S = 180
# main._lifespan waits up to 30s for job workers (jobs.join(timeout=30));
# keep the grace period longer so shutdown finishes cleanly instead of hard-killing.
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


# On lock, load this blank page first (unloading the app stops video and aborts
# in-flight requests), then delete the session cookie and reload the original URL.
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


# ---------- Tie child process lifetime to the window ----------
# If the window is killed in Task Manager or crashes, atexit will not run; a
# KILL_ON_JOB_CLOSE Job Object ensures the OS cleans up uvicorn instead of
# leaving an orphan holding the database open.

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
        self.log = log                      # None = inherit launching console
        self.proc: subprocess.Popen | None = None
        self._job = None
        # Stop signal (see app/desktop_server.py): console-less children cannot receive Ctrl+Break.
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


# ---------- Single instance ----------
# Allow only one window per library. A second launch wakes and focuses the first
# instance, then exits. Windows only lets the recently active process claim the
# foreground, so the second process calls AllowSetForegroundWindow first.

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


# ---------- Privacy settings ----------
# Stored in the library data directory (alongside the WebView2 profile). Read and
# written via HostApi rather than the server since these only affect the window shell.

SETTINGS_FILE = "desktop_window.json"
LOCK_NEVER = -1
LOCK_CHOICES = (LOCK_NEVER, 0, 1, 5, 15, 30, 60)   # minutes after minimize; 0 = immediate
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


# ---------- Global hotkey ----------
# RegisterHotKey is bound to the calling thread, which must pump its own message
# loop. Send WM_APP to that thread to change the binding safely.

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
        self._u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # force creation of this thread's message queue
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
        self.closing = False      # close requested, waiting for server shutdown
        self.closed_ok = False    # shutdown complete, allow next closing event
        self.settings_path = (data_dir or BASE_DIR / "data") / SETTINGS_FILE
        self.settings = load_settings(self.settings_path)
        self.hotkey: GlobalHotkey | None = None
        self.hotkey_ok = True
        self._tray = None
        self._tray_items: dict = {}
        self._normal_state = None  # state before minimize (Normal vs Maximized) to restore to
        self._hidden = False
        self._lock_timer: threading.Timer | None = None
        self._lock_busy = threading.Lock()
        self._page_loaded = threading.Event()

    # --- Startup ---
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

    # --- Shutdown ---
    def on_closing(self) -> bool:
        """pywebview closing handler (runs on the UI thread; False cancels the close)."""
        if self.closed_ok or not (self.server and self.server.running()):
            return True
        if not self.closing:
            self.closing = True
            threading.Thread(target=self._shutdown, name="desktop-shutdown", daemon=True).start()
        return False  # ignore repeated close clicks during graceful shutdown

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
        # CLR is only loadable after pywebview selects the WinForms backend.
        from System import Action
        form = self.window.native
        if form.InvokeRequired:
            form.Invoke(Action(fn)) if wait else form.BeginInvoke(Action(fn))
        else:
            fn()

    # --- Re-activation and tray double-click ---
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
            self.window.native.Hide()  # Hide removes the taskbar button; toggling ShowInTaskbar recreates the handle and breaks WebView2
        self._ui(hide)

    # --- System tray ---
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
                # Menu clicks run on the UI thread; dispatch blocking work to a worker thread.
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
                    self._cancel_lock_timer()  # restored from taskbar (when minimize-to-tray is off)
            form.Resize += resized
            self._normal_state = form.WindowState
        try:
            self._ui(setup)
        except Exception as exc:  # proceed normally without tray icon
            _log(f"tray setup failed: {exc}")
        self.apply_hotkey()

    def remove_tray(self) -> None:
        tray, self._tray = self._tray, None
        if tray is not None:
            try:  # disposing avoids leaving a ghost icon in the tray until hover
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
            # Calling Hide synchronously inside Resize breaks WinForms minimize flow; defer it.
            from System import Action
            self.window.native.BeginInvoke(Action(lambda: self.hide_to_tray()))
        self._start_lock_timer()

    # --- Locking ---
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
            return  # repeated hotkey press while lock is already in progress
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
            # Increment session_version server-side to invalidate existing local/LAN cookies immediately.
            try:
                self.window.evaluate_js(
                    "fetch('/api/auth/logout', {method:'POST', credentials:'include'}).catch(()=>{})"
                )
            except Exception:
                pass
            # Unload the app page before deleting the cookie so in-flight responses
            # cannot re-set it via auth_gate's sliding-expiry Set-Cookie header.
            self._page_loaded.clear()
            self.window.load_html(LOCKED_HTML)
            self._page_loaded.wait(3)

        def forget():
            core = self.window.native.browser.webview.CoreWebView2
            if core is not None:
                core.CookieManager.DeleteCookies("lis_session", origin + "/")
        self._ui(forget)
        if on_app and not self.closing:
            self.window.load_url(url)  # return to the same route after logging back in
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

    # --- Settings (HostApi) ---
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
        self.bring_to_front()  # show the "closing safely" page so users know it is not hung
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
        # Non-debug pywebview disables context menus entirely, blocking right-click paste.
        # Allow them only on editable fields or selected text to keep a native-app feel elsewhere.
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
        except Exception as exc:  # proceed without fullscreen/context-menu hooks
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
    except Exception as exc:  # pythonnet / .NET unavailable
        _log(f"WinForms unavailable: {exc}")
        return False
    return winforms.renderer == "edgechromium"


def _ui_lang() -> str:
    env_lang = (os.environ.get("OWNLENS_LANG") or "").strip().replace("_", "-").lower()
    if env_lang:
        if env_lang in ("zh-hant", "zh-tw", "zh-hk", "zh-mo") or env_lang.startswith("zh-hant-"):
            return "zh-Hant"
        if env_lang in ("zh-hans", "zh-cn", "zh-sg", "zh-my") or env_lang.startswith("zh-hans-") or env_lang == "zh":
            return "zh-Hans"
        if env_lang.startswith("ja"):
            return "ja"
        return "en"
    try:
        lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
    except Exception:
        return "en"
    if lang_id in (0x0404, 0x0C04, 0x1404):
        return "zh-Hant"
    if lang_id in (0x0804, 0x1004):
        return "zh-Hans"
    if lang_id == 0x0411:
        return "ja"
    if (lang_id & 0x3FF) == 0x04:
        return "zh-Hans"
    return "en"


def _msg_port_occupied(port: int) -> str:
    lang = _ui_lang()
    if lang == "zh-Hant":
        return f"連接埠 {port} 已被其他程式占用，無法啟動 OwnLens。\n\n請先關閉占用該連接埠的程式，或改用 --port 指定其他連接埠。"
    if lang == "zh-Hans":
        return f"端口 {port} 已被其他程序占用，无法启动 OwnLens。\n\n请先关闭占用该端口的程序，或改用 --port 指定其他端口。"
    if lang == "ja":
        return f"ポート {port} は他のプログラムに使用されているため、OwnLens を起動できません。\n\n使用中のプログラムを終了するか、--port で別のポートを指定してください。"
    return f"Port {port} is already in use by another program.\n\nClose that program or start OwnLens with --port to use a different port."


def _msg_port_exhausted(preferred: int) -> str:
    lang = _ui_lang()
    if lang == "zh-Hant":
        return f"從連接埠 {preferred} 起算 400 個連接埠皆已被系統保留或占用，無法啟動 OwnLens。\n\n請改用 --port 指定其他連接埠。"
    if lang == "zh-Hans":
        return f"从端口 {preferred} 起的 400 个端口均已被系统保留或占用，无法启动 OwnLens。\n\n请改用 --port 指定其他端口。"
    if lang == "ja":
        return f"ポート {preferred} から 400 個のポートがすべて予約済みまたは使用中のため、OwnLens を起動できません。\n\n--port で別のポートを指定してください。"
    return f"All 400 ports starting from {preferred} are reserved or in use.\n\nSpecify another port with --port."


def _show_error_box(message: str, title: str = TITLE) -> None:
    try:
        u32 = ctypes.windll.user32
        u32.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
        u32.MessageBoxW.restype = ctypes.c_int
        u32.MessageBoxW(None, message, title, 0x00000010)  # MB_OK | MB_ICONERROR
    except Exception as exc:
        _log(f"MessageBoxW failed: {exc}")


def _reserved_port_ranges() -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            ["netsh", "interface", "ipv4", "show", "excludedportrange", "protocol=tcp"],
            capture_output=True, text=True, errors="replace", check=False, creationflags=flags,
        )
        for line in res.stdout.splitlines():
            m = re.match(r"^\s*(\d+)\s+(\d+)", line)
            if m:
                ranges.append((int(m.group(1)), int(m.group(2))))
    except Exception:
        return []
    return ranges


def _port_bindable(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            excl = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if excl is not None:
                sock.setsockopt(socket.SOL_SOCKET, excl, 1)
            sock.bind((host, port))
            sock.listen(1)
            return True
    except OSError:
        return False


def _resolve_start_port(preferred: int = 8010, host: str = "127.0.0.1") -> int | None:
    if _server_state(preferred) == "ours":
        return preferred
    reserved = _reserved_port_ranges()
    for p in range(preferred, min(preferred + 400, 65535) + 1):
        if any(lo <= p <= hi for lo, hi in reserved):
            continue
        if _port_bindable(host, p):
            return p
        if _server_state(p) == "ours":
            return p
    return None


def _noconsole_browser_fallback(host: str, port: int, state: str) -> int:
    """No usable WebView2 under pythonw: spawn a visible python.exe console server."""
    import webbrowser

    _log("找不到 WebView2，改用預設瀏覽器開啟。")
    if state == "ours":
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return 0

    py_exe = Path(sys.executable)
    console_py = py_exe.with_name("python.exe") if py_exe.name.lower() == "pythonw.exe" else py_exe
    env = os.environ.copy()
    env["LIS_SERVER_HOST"] = host
    env["LIS_SERVER_PORT"] = str(port)
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    proc = subprocess.Popen(
        [str(console_py), "-m", "uvicorn", "app.main:app", "--host", host, "--port", str(port)],
        cwd=BASE_DIR, env=env, creationflags=flags,
    )
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return proc.returncode or 1
        if _server_state(port) == "ours":
            webbrowser.open(f"http://127.0.0.1:{port}/")
            return 0
        time.sleep(0.3)
    _log(f"等待伺服器就緒逾時（{READY_TIMEOUT_S} 秒）。")
    return 1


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
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 = 同時讓同網段手機連(LAN 模式),仍需密碼")
    ap.add_argument("--debug", action="store_true", help="開啟 DevTools 與右鍵選單")
    ap.add_argument("--check-webview2", action="store_true",
                    help="只檢查 WebView2 能不能用(離開碼 0 = 可以),setup.ps1 用")
    args = ap.parse_args(argv)

    # Under pythonw, redirect both window and server output into logs/.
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
    # Installer AppMutex (installer/OwnLens.iss): blocks upgrades/uninstalls while running
    # because Windows locks loaded DLLs in .venv. Released automatically on process exit.
    k32 = ctypes.WinDLL("kernel32")
    k32.CreateMutexW.restype = wintypes.HANDLE
    running_mutex = k32.CreateMutexW(None, False, f"{APP_ID}.running")  # noqa: F841

    if args.port is None:
        port = _resolve_start_port(8010, args.host)
        if port is None:
            msg = _msg_port_exhausted(8010)
            _log(msg)
            if NO_CONSOLE:
                _show_error_box(msg)
            return 2
    else:
        port = args.port

    state = _server_state(port)
    if state == "other":
        msg = _msg_port_occupied(port)
        _log(msg)
        if NO_CONSOLE:
            _show_error_box(msg)
        return 2

    if not _webview2_ready():
        if NO_CONSOLE:
            return _noconsole_browser_fallback(args.host, port, state)
        server = None if state == "ours" else Server(args.host, port, server_log)
        if server:
            server.start()
        return _browser_fallback(server, port)

    # A server from browser mode is already running -> attach without owning its lifetime.
    server = None if state == "ours" else Server(args.host, port, server_log)
    if server:
        server.start()

    # Give the taskbar button its own identity and icon separate from python.exe.
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    webview.settings["ALLOW_DOWNLOADS"] = True          # original downloads and moment exports
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    if os.environ.get("LIS_WEBVIEW_CDP_PORT"):  # for automated CDP testing against WebView2
        webview.settings["REMOTE_DEBUGGING_PORT"] = int(os.environ["LIS_WEBVIEW_CDP_PORT"])

    app = DesktopApp(server, port, data_dir)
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
            # Default private_mode=True wipes cookies and localStorage on every close,
            # forcing re-login and resetting UI preferences. Persist per library.
            private_mode=False, storage_path=str(data_dir / "webview2"),
            icon=str(ICON) if ICON.is_file() else None)
    finally:
        if app.hotkey:
            app.hotkey.stop()
        # Already stopped on normal close; fallback for early failures (e.g. window creation).
        if server:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
