"""Concurrency contracts for the instance-owned artifact lease primitive."""

from __future__ import annotations

from concurrent.futures import CancelledError
import threading
import time

import pytest

from app.infrastructure.resources import (
    ArtifactLeaseCancelled,
    ArtifactLeaseManager,
    ArtifactLeaseNestingError,
    ArtifactLeaseTimeout,
    ArtifactLeaseUpgradeError,
    LeaseMode,
)


def _join(thread: threading.Thread) -> None:
    thread.join(3)
    assert not thread.is_alive(), f"thread did not finish: {thread.name}"


def test_readers_share_one_video_but_writer_waits_for_all_readers() -> None:
    manager = ArtifactLeaseManager()
    first = manager.acquire_video_read("v1")
    second = manager.acquire_video_read("v1")
    entered = threading.Event()
    release = threading.Event()
    result: list[str] = []

    def writer() -> None:
        with manager.acquire_video_write("v1"):
            entered.set()
            release.wait(2)
            result.append("writer")

    thread = threading.Thread(target=writer, name="artifact-writer")
    thread.start()
    assert not entered.wait(0.12)
    first.release()
    assert not entered.wait(0.12)
    second.release()
    assert entered.wait(2)
    release.set()
    _join(thread)
    assert result == ["writer"]
    assert manager.active_count("v1") == 0


def test_different_videos_can_be_acquired_in_parallel() -> None:
    manager = ArtifactLeaseManager()
    both_entered = threading.Barrier(3)
    release = threading.Event()
    seen: list[str] = []

    def worker(video_id: str) -> None:
        with manager.acquire_video_write(video_id):
            seen.append(video_id)
            both_entered.wait(2)
            release.wait(2)

    first = threading.Thread(target=worker, args=("v1",), name="video-v1")
    second = threading.Thread(target=worker, args=("v2",), name="video-v2")
    first.start()
    second.start()
    both_entered.wait(2)
    assert sorted(seen) == ["v1", "v2"]
    release.set()
    _join(first)
    _join(second)


def test_global_writer_waits_for_video_and_blocks_new_video_readers() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_read("v1")
    global_entered = threading.Event()
    global_release = threading.Event()
    reader_entered = threading.Event()

    def global_writer() -> None:
        with manager.acquire_global():
            global_entered.set()
            global_release.wait(2)

    def new_reader() -> None:
        with manager.acquire_video_read("v2"):
            reader_entered.set()

    global_thread = threading.Thread(target=global_writer, name="global-writer")
    global_thread.start()
    deadline = time.monotonic() + 2
    while manager.waiting_global_count() == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert manager.waiting_global_count() == 1

    reader_thread = threading.Thread(target=new_reader, name="new-reader")
    reader_thread.start()
    assert not reader_entered.wait(0.12)
    held.release()
    assert global_entered.wait(2)
    assert not reader_entered.wait(0.12)
    global_release.set()
    _join(global_thread)
    assert reader_entered.wait(2)
    _join(reader_thread)


def test_global_waiters_are_served_in_fifo_order() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_read("v1")
    order: list[int] = []
    entered = [threading.Event(), threading.Event()]
    release = threading.Event()

    def waiter(index: int) -> None:
        with manager.acquire_global():
            order.append(index)
            entered[index].set()
            release.wait(2)

    first = threading.Thread(target=waiter, args=(0,), name="global-0")
    second = threading.Thread(target=waiter, args=(1,), name="global-1")
    first.start()
    deadline = time.monotonic() + 2
    while manager.waiting_global_count() < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    second.start()
    while manager.waiting_global_count() < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert manager.waiting_global_count() == 2
    held.release()
    assert entered[0].wait(2)
    assert not entered[1].wait(0.12)
    release.set()
    assert entered[1].wait(2)
    release.set()
    _join(first)
    _join(second)
    assert order == [0, 1]


def test_waiting_writer_is_not_starved_by_new_readers() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_read("v1")
    writer_entered = threading.Event()
    reader_entered = threading.Event()
    release_writer = threading.Event()

    def writer() -> None:
        with manager.acquire_video_write("v1"):
            writer_entered.set()
            release_writer.wait(2)

    def reader() -> None:
        with manager.acquire_video_read("v1"):
            reader_entered.set()

    writer_thread = threading.Thread(target=writer, name="video-writer")
    writer_thread.start()
    deadline = time.monotonic() + 2
    while manager.active_count("v1") != 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    # A queued writer must stop later readers from barging in.
    reader_thread = threading.Thread(target=reader, name="late-reader")
    reader_thread.start()
    assert not reader_entered.wait(0.12)
    held.release()
    assert writer_entered.wait(2)
    assert not reader_entered.wait(0.12)
    release_writer.set()
    _join(writer_thread)
    assert reader_entered.wait(2)
    _join(reader_thread)


def test_cancelled_wait_removes_only_its_own_waiter() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_write("v1")
    cancelled = threading.Event()
    callback_calls = 0
    callback_lock = threading.Lock()
    outcome: list[type[BaseException]] = []

    def checkpoint() -> None:
        nonlocal callback_calls
        with callback_lock:
            callback_calls += 1
        if cancelled.is_set():
            raise RuntimeError("host shutdown")

    def waiter() -> None:
        try:
            manager.acquire_video_read("v1", checkpoint=checkpoint)
        except BaseException as exc:  # preserve host exception identity
            outcome.append(type(exc))

    thread = threading.Thread(target=waiter, name="cancelled-reader")
    thread.start()
    deadline = time.monotonic() + 2
    while callback_calls == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    cancelled.set()
    _join(thread)
    assert outcome == [RuntimeError]
    assert callback_calls >= 1
    # The cancelled wait did not release or alter the unrelated holder.
    assert manager.active_count("v1") == 1
    held.release()
    assert manager.active_count("v1") == 0


def test_cancel_event_raises_cancelled_error_and_does_not_touch_holder() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_write("v1")
    cancel = threading.Event()
    result: list[type[BaseException]] = []

    def waiter() -> None:
        try:
            manager.acquire_video_read("v1", cancel_event=cancel)
        except BaseException as exc:
            result.append(type(exc))

    thread = threading.Thread(target=waiter, name="event-cancelled-reader")
    thread.start()
    time.sleep(0.06)
    cancel.set()
    _join(thread)
    assert result == [ArtifactLeaseCancelled]
    assert issubclass(result[0], CancelledError)
    assert manager.active_count("v1") == 1
    held.release()


def test_cancelled_global_wait_wakes_a_video_waiter() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_write("held")
    cancel = threading.Event()
    global_result: list[type[BaseException]] = []
    reader_entered = threading.Event()

    def global_waiter() -> None:
        try:
            manager.acquire_global(cancel_event=cancel)
        except BaseException as exc:
            global_result.append(type(exc))

    def reader() -> None:
        with manager.acquire_video_read("other"):
            reader_entered.set()

    global_thread = threading.Thread(target=global_waiter, name="cancelled-global")
    global_thread.start()
    deadline = time.monotonic() + 2
    while manager.waiting_global_count() == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert manager.waiting_global_count() == 1
    reader_thread = threading.Thread(target=reader, name="woken-reader")
    reader_thread.start()
    assert not reader_entered.wait(0.12)
    cancel.set()
    assert reader_entered.wait(2)
    _join(global_thread)
    _join(reader_thread)
    assert global_result == [ArtifactLeaseCancelled]
    held.release()


def test_timeout_removes_waiter_without_leaking_video_state() -> None:
    manager = ArtifactLeaseManager()
    held = manager.acquire_video_write("v1")
    with pytest.raises(ArtifactLeaseTimeout):
        manager.acquire_video_read("v1", timeout=0.04)
    assert manager.active_count("v1") == 1
    held.release()
    assert manager.active_video_ids() == ()


def test_token_can_be_released_from_another_thread_and_repeated() -> None:
    manager = ArtifactLeaseManager()
    token = manager.acquire_video_write("v1")
    released = threading.Event()

    def release_from_other_thread() -> None:
        token.release()
        token.release()
        released.set()

    thread = threading.Thread(target=release_from_other_thread, name="release-thread")
    thread.start()
    assert released.wait(2)
    _join(thread)
    assert token.released
    assert manager.active_count("v1") == 0
    token.release()


def test_context_exception_releases_token() -> None:
    manager = ArtifactLeaseManager()
    with pytest.raises(ValueError):
        with manager.acquire_video_write("v1") as token:
            assert not token.released
            raise ValueError("operation failed")
    assert token.released
    assert manager.active_count("v1") == 0


def test_explicit_owner_allows_same_scope_reentrancy() -> None:
    manager = ArtifactLeaseManager()
    owner = manager.new_owner("index-job")
    outer = manager.acquire_video_write("v1", owner=owner)
    inner = manager.acquire_video_read("v1", owner=owner)
    assert inner.owner is owner
    assert manager.active_count("v1") == 2
    inner.release()
    outer.release()
    assert manager.active_count("v1") == 0


def test_read_to_write_upgrade_is_rejected_even_when_uncontended() -> None:
    manager = ArtifactLeaseManager()
    owner = manager.new_owner()
    token = manager.acquire_video_read("v1", owner=owner)
    with pytest.raises(ArtifactLeaseUpgradeError):
        manager.acquire_video_write("v1", owner=owner)
    token.release()


def test_single_to_global_upgrade_and_cross_key_nesting_are_rejected() -> None:
    manager = ArtifactLeaseManager()
    owner = manager.new_owner()
    token = manager.acquire_video_read("v1", owner=owner)
    with pytest.raises(ArtifactLeaseUpgradeError):
        manager.acquire_global(owner=owner)
    with pytest.raises(ArtifactLeaseNestingError):
        manager.acquire_video_read("v2", owner=owner)
    token.release()


def test_one_owner_cannot_wait_on_two_scopes_concurrently() -> None:
    manager = ArtifactLeaseManager()
    held_first = manager.acquire_video_write("v1")
    held_second = manager.acquire_video_write("v2")
    owner = manager.new_owner("one-owner")
    cancel = threading.Event()
    waiting = threading.Event()
    first_result: list[type[BaseException]] = []

    def checkpoint() -> None:
        # The second checkpoint runs only after the waiter is registered.
        with manager._condition:
            if owner in manager._pending_owners:
                waiting.set()

    def first_waiter() -> None:
        try:
            manager.acquire_video_write("v1", owner=owner, cancel_event=cancel,
                                        checkpoint=checkpoint)
        except BaseException as exc:
            first_result.append(type(exc))

    thread = threading.Thread(target=first_waiter, name="owner-pending")
    thread.start()
    try:
        assert waiting.wait(2)
        with pytest.raises(ArtifactLeaseNestingError):
            manager.acquire_video_write("v2", owner=owner, timeout=0.1)
    finally:
        cancel.set()
        try:
            _join(thread)
        finally:
            held_first.release()
            held_second.release()
    assert first_result == [ArtifactLeaseCancelled]


def test_global_owner_cannot_nest_a_video_scope() -> None:
    manager = ArtifactLeaseManager()
    owner = manager.new_owner()
    token = manager.acquire_global(owner=owner)
    with pytest.raises(ArtifactLeaseNestingError):
        manager.acquire_video_read("v1", owner=owner)
    token.release()


def test_managers_are_instance_owned_and_do_not_share_state() -> None:
    first = ArtifactLeaseManager()
    second = ArtifactLeaseManager()
    held = first.acquire_video_write("v1")
    entered = threading.Event()

    def other_manager() -> None:
        with second.acquire_video_write("v1"):
            entered.set()

    thread = threading.Thread(target=other_manager, name="independent-manager")
    thread.start()
    assert entered.wait(2)
    _join(thread)
    held.release()


def test_global_lease_is_exclusive_and_reentrant_for_explicit_owner() -> None:
    manager = ArtifactLeaseManager()
    owner = manager.new_owner()
    outer = manager.acquire_global(owner=owner)
    inner = manager.acquire_global(owner=owner)
    assert manager.active_count("global") == 2
    inner.release()
    outer.release()
    assert manager.active_count("global") == 0


def test_invalid_global_read_is_rejected() -> None:
    manager = ArtifactLeaseManager()
    with pytest.raises(ValueError):
        manager.acquire("global", mode=LeaseMode.READ)
