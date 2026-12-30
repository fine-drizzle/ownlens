"""Async artifact-lease contracts at the HTTP response boundary."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time

import anyio
import pytest
from starlette.requests import Request
from starlette.responses import FileResponse

from app.infrastructure.media_response import prepare_leased_response, run_leased_operation
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases
from tests.conftest import make_video, make_video_frame, unit_vec


@pytest.fixture(autouse=True)
def isolated_manager(monkeypatch):
    manager = ArtifactLeaseManager(poll_interval=0.01)
    monkeypatch.setattr(artifact_leases, "manager", manager)
    return manager


async def _wait_writer_waiters(manager: ArtifactLeaseManager, video_id: int,
                               count: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with manager._condition:
            state = manager._videos.get(video_id)
            if state is not None and len(state.writer_waiters) >= count:
                return True
        await asyncio.sleep(0.005)
    with manager._condition:
        state = manager._videos.get(video_id)
        return state is not None and len(state.writer_waiters) >= count


async def _wait_thread_event(event: threading.Event, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if event.is_set():
            return True
        await asyncio.sleep(0.005)
    return event.is_set()


async def _wait_until_async(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.005)
    return predicate()


@pytest.mark.parametrize("first", ["sync", "async"])
def test_sync_and_async_waiters_share_fifo_order(isolated_manager, first):
    manager = isolated_manager

    async def scenario():
        held = manager.acquire_video_write("video")
        sync_started = threading.Event()
        sync_acquired = threading.Event()
        sync_release = threading.Event()
        async_acquired = asyncio.Event()
        async_release = asyncio.Event()
        sync_token = []
        async_token = []
        order = []

        def sync_waiter():
            sync_started.set()
            token = manager.acquire_video_write("video")
            sync_token.append(token)
            order.append("sync")
            sync_acquired.set()
            sync_release.wait(3)
            token.release()

        async def async_waiter():
            token = await manager.acquire_async("video", "write")
            async_token.append(token)
            order.append("async")
            async_acquired.set()
            await async_release.wait()
            token.release()

        thread = threading.Thread(target=sync_waiter, name="sync-lease-waiter")
        async_task = None
        try:
            if first == "sync":
                thread.start()
                assert await _wait_thread_event(sync_started)
                assert await _wait_writer_waiters(manager, "video", 1)
                async_task = asyncio.create_task(async_waiter())
            else:
                async_task = asyncio.create_task(async_waiter())
                assert await _wait_writer_waiters(manager, "video", 1)
                thread.start()
                assert await _wait_thread_event(sync_started)
            assert await _wait_writer_waiters(manager, "video", 2)

            held.release()
            if first == "sync":
                assert await _wait_thread_event(sync_acquired)
                await asyncio.sleep(0.05)
                assert order == ["sync"]
                sync_release.set()
                await asyncio.wait_for(async_acquired.wait(), 1)
                assert order == ["sync", "async"]
                async_release.set()
            else:
                await asyncio.wait_for(async_acquired.wait(), 1)
                await asyncio.sleep(0.05)
                assert order == ["async"]
                async_release.set()
                assert await _wait_thread_event(sync_acquired)
                assert order == ["async", "sync"]
                sync_release.set()
            await asyncio.wait_for(async_task, 1)
        finally:
            held.release()
            sync_release.set()
            async_release.set()
            if async_task is not None and not async_task.done():
                async_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await async_task
            if sync_token:
                sync_token[0].release()
            if async_token:
                async_token[0].release()
            thread.join(3)
            assert not thread.is_alive()

    asyncio.run(scenario())


def test_async_cancellation_removes_only_its_waiter(isolated_manager):
    manager = isolated_manager

    async def scenario():
        held = manager.acquire_video_write("video")
        cancelled = asyncio.create_task(manager.acquire_async("video", "write"))
        try:
            assert await _wait_writer_waiters(manager, "video", 1)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled

            assert not held.released
            assert manager.active_count("video") == 1
            with manager._condition:
                state = manager._videos.get("video")
                assert state is not None
                assert not state.writer_waiters

            next_waiter = asyncio.create_task(manager.acquire_async("video", "write"))
            assert await _wait_writer_waiters(manager, "video", 1)
            held.release()
            next_lease = await asyncio.wait_for(next_waiter, 1)
            next_lease.release()
            assert manager.active_count("video") == 0
        finally:
            held.release()
            if not cancelled.done():
                cancelled.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await cancelled

    asyncio.run(scenario())


@pytest.mark.parametrize("range_header", [None, "bytes=1-3"])
def test_many_async_routes_do_not_starve_active_file_or_stream_response(
        app_db, tmp_path, isolated_manager, range_header, monkeypatch):
    """Lease waiters stay on the event loop while response I/O uses AnyIO."""
    source = tmp_path / "active.mp4"
    source.write_bytes(b"0123456789")
    video_id = make_video(app_db, str(source))
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    # No cached JPEG: a cached thumbnail only needs a read lease and would be
    # served alongside the stream. Rebuilding one is the write that must wait.
    from app import video

    def no_decode(*args, **kwargs):
        raise RuntimeError("no decode in this test")

    monkeypatch.setattr(video, "extract_frame_at", no_decode)

    from app.main import video_file, video_thumb

    async def scenario():
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_tokens = limiter.total_tokens
        limiter.total_tokens = 2
        active_scope = {
            "type": "http", "method": "GET", "path": "/",
            "headers": ([] if range_header is None
                        else [(b"range", range_header.encode())]),
            "asgi": {"version": "3.0", "spec_version": "2.4"},
        }
        response = None
        blocked = []
        try:
            response = await video_file(video_id, Request(active_scope))
            assert response.response is not None
            if range_header is None:
                assert isinstance(response.response, FileResponse)
            else:
                assert response.response.__class__.__name__ == "StreamingResponse"

            blocked = [asyncio.create_task(video_thumb(video_id, 1000))
                       for _ in range(8)]
            assert await _wait_writer_waiters(isolated_manager, video_id, 8)

            body_seen = asyncio.Event()

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    body_seen.set()

            await asyncio.wait_for(response(active_scope, receive, send), 1)
            assert body_seen.is_set()
        finally:
            for task in blocked:
                if not task.done():
                    task.cancel()
            if blocked:
                await asyncio.gather(*blocked, return_exceptions=True)
                # A waiter may have acquired just as cancellation raced with
                # the response release; make sure a returned response is closed.
                for task in blocked:
                    if task.done() and not task.cancelled():
                        result = task.result()
                        lease = getattr(result, "lease", None)
                        if lease is not None:
                            lease.release()
            if response is not None:
                response.lease.release()
            assert await _wait_until_async(
                lambda: isolated_manager.active_count(video_id) == 0)
            limiter.total_tokens = previous_tokens

    asyncio.run(scenario())


@pytest.mark.parametrize("dispatch", [prepare_leased_response, run_leased_operation])
def test_cancelled_prepare_keeps_lease_until_worker_finishes(
        isolated_manager, tmp_path, dispatch):
    """Request cancellation cannot release a lease during sync preparation."""
    manager = isolated_manager

    async def scenario():
        lease = await manager.acquire_async("video", "write")
        entered = threading.Event()
        release_worker = threading.Event()
        prepared = tmp_path / "prepared.jpg"
        prepared.write_bytes(b"jpeg")

        def prepare():
            entered.set()
            assert release_worker.wait(3)
            return FileResponse(prepared)

        task = asyncio.create_task(dispatch(prepare, lease))
        waiter = None
        try:
            assert await _wait_thread_event(entered)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            assert not lease.released
            assert manager.active_count("video") == 1
            waiter = asyncio.create_task(manager.acquire_async("video", "write"))
            assert await _wait_writer_waiters(manager, "video", 1)

            release_worker.set()
            assert await _wait_until_async(lambda: lease.released)
            next_lease = await asyncio.wait_for(waiter, 1)
            next_lease.release()
            assert manager.active_count("video") == 0
        finally:
            release_worker.set()
            lease.release()
            if waiter is not None and not waiter.done():
                waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await waiter

    asyncio.run(scenario())


@pytest.mark.parametrize("route_name", [
    "video_rebuild", "video_rebuild_all", "video_derived_clear",
    "video_chapters_rebuild", "purge",
])
def test_http_mutations_wait_without_starving_playback(
        app_db, tmp_path, isolated_manager, route_name):
    from app import main

    source = tmp_path / "playing.mp4"
    source.write_bytes(b"0123456789")
    video_id = make_video(app_db, str(source))

    async def scenario():
        limiter = anyio.to_thread.current_default_thread_limiter()
        previous_tokens = limiter.total_tokens
        limiter.total_tokens = 2
        scope = {"type": "http", "method": "GET", "path": "/",
                 "headers": [], "asgi": {"version": "3.0", "spec_version": "2.4"}}
        response = None
        tasks = []
        try:
            response = await main.video_file(video_id, Request(scope))
            arguments = {
                "video_rebuild": (video_id, main.PresetIn()),
                "video_rebuild_all": (main.PresetIn(),),
                "video_derived_clear": (video_id,),
                "video_chapters_rebuild": (video_id,),
                "purge": ("video",),
            }
            route = getattr(main, route_name)
            tasks = [asyncio.create_task(route(*arguments[route_name])) for _ in range(4)]

            def queued():
                with isolated_manager._condition:
                    return len(isolated_manager._pending_owners) == 4

            assert await _wait_until_async(queued)
            assert limiter.borrowed_tokens == 0
            body = bytearray()

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                if message["type"] == "http.response.body":
                    body.extend(message.get("body", b""))
                    # Cancel while the reader is still held: no mutation should run.
                    for task in tasks:
                        task.cancel()

            await asyncio.wait_for(response(scope, receive, send), 2)
            assert body == b"0123456789"
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if response is not None:
                response.lease.release()
            limiter.total_tokens = previous_tokens
        assert isolated_manager.active_count(video_id) == 0
        assert not isolated_manager._pending_owners

    asyncio.run(scenario())


@pytest.mark.parametrize("fails", [False, True])
def test_mutation_releases_lease_on_return_or_failure(isolated_manager, fails):
    async def scenario():
        lease = await isolated_manager.acquire_async("video", "write")

        def mutate():
            assert not lease.released
            if fails:
                raise RuntimeError("mutation failed")
            return {"ok": True}

        if fails:
            with pytest.raises(RuntimeError, match="mutation failed"):
                await run_leased_operation(mutate, lease)
        else:
            assert await run_leased_operation(mutate, lease) == {"ok": True}
        assert lease.released
        assert isolated_manager.active_count("video") == 0

    asyncio.run(scenario())
