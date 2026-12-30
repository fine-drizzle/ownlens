"""Server process for the desktop window: plain uvicorn with a Windows stop signal.

``app.desktop_window`` runs this without a console, so Ctrl+Break cannot
reach it, and an HTTP shutdown route would need its own auth story. Instead
the window creates a named event and passes its name plus its own PID; a
watcher thread waits on both, and either one — the window asking it to stop,
or the window process disappearing — triggers uvicorn's normal shutdown.

Not a pipe on stdin: a thread blocked in a synchronous read on a std handle
makes every later DLL load hang (the C runtime of each extension module
queries the std handles while starting), i.e. ``import numpy`` never returns.

    python -m app.desktop_server <host> <port> <stop-event-name> <parent-pid>
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from ctypes import wintypes

import uvicorn

SYNCHRONIZE = 0x00100000
INFINITE = 0xFFFFFFFF


def _wait_for_stop(event_name: str, parent_pid: int) -> None:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenEventW.restype = wintypes.HANDLE
    k32.OpenProcess.restype = wintypes.HANDLE
    handles = [h for h in (k32.OpenEventW(SYNCHRONIZE, False, event_name),
                           k32.OpenProcess(SYNCHRONIZE, False, parent_pid)) if h]
    if not handles:
        return  # Neither handle opened; the window-side Job Object still cleans up as a fallback.
    arr = (wintypes.HANDLE * len(handles))(*handles)
    k32.WaitForMultipleObjects(len(handles), arr, False, INFINITE)


def main(argv: list[str] | None = None) -> int:
    host, port, event_name, parent_pid = (argv if argv is not None else sys.argv[1:])[:4]
    os.environ["LIS_SERVER_HOST"] = host
    os.environ["LIS_SERVER_PORT"] = str(int(port))
    server = uvicorn.Server(uvicorn.Config("app.main:app", host=host, port=int(port)))

    def watch() -> None:
        _wait_for_stop(event_name, int(parent_pid))
        # Equivalent to Ctrl+C: triggers normal uvicorn shutdown so _lifespan drains the job worker.
        server.should_exit = True

    threading.Thread(target=watch, name="desktop-stop-watch", daemon=True).start()
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
