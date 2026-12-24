"""Cross-process contract for the explicit library writer lock."""

import subprocess
import sys

import pytest

from app.infrastructure.runtime import LibraryProcessLock


def _lock_path(tmp_path):
    return (tmp_path / "library" / ".library.lock").resolve()


def test_lock_path_is_declared_but_import_and_constructor_do_not_acquire(tmp_path):
    lock_path = _lock_path(tmp_path)
    assert not lock_path.exists()
    lock = LibraryProcessLock(lock_path)
    assert not lock_path.exists()


def test_lock_blocks_second_process_until_release(tmp_path):
    path = _lock_path(tmp_path)
    parent_lock = LibraryProcessLock(path)
    parent_lock.acquire()
    try:
        code = """
import sys
from app.infrastructure.runtime import LibraryLockBusy, LibraryProcessLock
lock = LibraryProcessLock(sys.argv[1])
try:
    lock.acquire()
except LibraryLockBusy:
    print('busy')
    raise SystemExit(3)
else:
    print('acquired')
    lock.release()
"""
        blocked = subprocess.run(
            [sys.executable, "-c", code, str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert blocked.returncode == 3
        assert blocked.stdout.strip() == "busy"
    finally:
        parent_lock.release()

    available = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert available.returncode == 0
    assert available.stdout.strip() == "acquired"


def test_lock_is_released_when_owner_process_exits_abruptly(tmp_path):
    path = _lock_path(tmp_path)
    owner_code = """
import os
import sys
from app.infrastructure.runtime import LibraryProcessLock
lock = LibraryProcessLock(sys.argv[1])
lock.acquire()
print('held', flush=True)
os._exit(0)
"""
    owner = subprocess.run(
        [sys.executable, "-c", owner_code, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert owner.returncode == 0
    assert owner.stdout.strip() == "held"

    available = subprocess.run(
        [sys.executable, "-c", """
import sys
from app.infrastructure.runtime import LibraryProcessLock
lock = LibraryProcessLock(sys.argv[1])
lock.acquire()
print('acquired')
lock.release()
""", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert available.returncode == 0
    assert available.stdout.strip() == "acquired"


def test_lock_path_errors_are_not_reported_as_contention(tmp_path):
    occupied_parent = tmp_path / "occupied"
    occupied_parent.write_text("not a directory", encoding="utf-8")

    with pytest.raises(FileExistsError):
        LibraryProcessLock(occupied_parent / "library.lock").acquire()
