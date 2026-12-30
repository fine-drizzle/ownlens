"""Explicit process lock for one writable image library.

Constructing or importing this module performs no I/O and acquires no lock.
The application lifecycle owns the explicit acquire/release boundary so web
and desktop entrypoints cannot silently share one SQLite writer.
"""

from __future__ import annotations

import os
import errno
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO


class LibraryLockBusy(RuntimeError):
    """Raised when another process already owns the library lock."""


_LOCK_CONTENTION_ERRNOS = frozenset(
    value
    for value in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EDEADLK", None),
        getattr(errno, "EDEADLOCK", None),
    )
    if value is not None
)


def _is_lock_contention(exc: OSError) -> bool:
    """Return whether a failed lock syscall means the byte is already held.

    The file open and parent-directory operations happen before the lock
    syscall, so ordinary permission, path, and disk errors must keep their
    original exception. Windows' CRT can report a lock violation through
    ``winerror`` even when ``errno`` is not populated.
    """
    if exc.errno in _LOCK_CONTENTION_ERRNOS:
        return True
    return getattr(exc, "winerror", None) in {33, 36}  # LOCK_VIOLATION / LOCK_NOT_GRANTED


@dataclass(slots=True)
class LibraryProcessLock:
    path: Path
    _handle: BinaryIO | None = field(default=None, init=False, repr=False)

    def acquire(self, *, blocking: bool = False) -> None:
        """Acquire one byte in the lock file, leaving the handle open.

        The default is fail-fast so a second web/desktop startup can report a
        concrete "library already in use" state instead of racing SQLite.
        """
        if self._handle is not None:
            raise RuntimeError("library lock is already acquired by this object")
        lock_path = Path(self.path).expanduser().resolve()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
        except BaseException:
            handle.close()
            raise
        try:
            if os.name == "nt":
                import msvcrt

                mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
                msvcrt.locking(handle.fileno(), mode, 1)
            else:
                import fcntl

                flags = fcntl.LOCK_EX
                if not blocking:
                    flags |= fcntl.LOCK_NB
                fcntl.flock(handle.fileno(), flags)
        except OSError as exc:
            handle.close()
            if _is_lock_contention(exc):
                raise LibraryLockBusy(f"library lock is already held: {lock_path}") from exc
            raise
        self.path = lock_path
        self._handle = handle

    def release(self) -> None:
        """Release this process's handle; repeated release is harmless."""
        handle = self._handle
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
            self._handle = None

    def __enter__(self) -> "LibraryProcessLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
