"""In-memory leases for derived video artifacts.

``ArtifactLeaseManager`` is deliberately an instance-owned primitive.  It
does not know about the database, jobs, HTTP requests, or any feature module;
an application host creates one manager and passes an explicit owner through
the call stack that needs nested access.

The manager protects two scopes:

* a video scope, where reads share and writes exclude all other access; and
* the global scope, which is an exclusive writer over every video scope.

Global waiters have FIFO priority over new video acquisitions.  This is the
small but important fairness rule that prevents a steady stream of video
readers from starving a library-wide purge.  Existing owners may re-enter the
same scope by passing the same explicit owner.  A token owns exactly one
acquisition and may be released by any thread; no thread-local request state
is used.
"""

from __future__ import annotations

from collections import deque
import asyncio
from collections.abc import Callable, Hashable
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any


class ArtifactLeaseError(RuntimeError):
    """Base class for lease acquisition and ownership errors."""


class ArtifactLeaseConflict(ArtifactLeaseError):
    """Base class for a request that conflicts with its explicit owner."""


class ArtifactLeaseUpgradeError(ArtifactLeaseConflict):
    """Raised when a held lease would be upgraded while nesting."""


class ArtifactLeaseNestingError(ArtifactLeaseConflict):
    """Raised when an owner tries to nest a different protected scope."""


class ArtifactLeaseCancelled(ArtifactLeaseError, CancelledError):
    """Raised when an interruptible acquisition is cancelled while waiting."""


class ArtifactLeaseTimeout(ArtifactLeaseError, TimeoutError):
    """Raised when an acquisition does not become available before a deadline."""


# Short names are convenient in integration code and keep the public API easy
# to discover.  The Artifact-prefixed names remain the canonical names.
class LeaseMode(str, Enum):
    """The access mode for a video scope."""

    READ = "read"
    WRITE = "write"

    @classmethod
    def coerce(cls, value: "LeaseMode | str") -> "LeaseMode":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except (TypeError, ValueError) as exc:
            raise ValueError("lease mode must be 'read' or 'write'") from exc


ArtifactLeaseMode = LeaseMode


@dataclass(frozen=True, slots=True)
class ArtifactLeaseScope:
    """An immutable protected scope.

    Use :meth:`video` for a video identifier and :meth:`global_scope` for the
    library-wide exclusive scope.  A video identifier must be hashable and
    cannot be ``None`` because ``None`` is reserved for the global marker.
    """

    kind: str
    video_id: Hashable | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"video", "global"}:
            raise ValueError("scope kind must be 'video' or 'global'")
        if self.kind == "global":
            if self.video_id is not None:
                raise ValueError("global scope cannot have a video id")
            return
        if self.video_id is None:
            raise ValueError("video scope requires a non-None video id")
        try:
            hash(self.video_id)
        except TypeError as exc:
            raise TypeError("video id must be hashable") from exc

    @classmethod
    def video(cls, video_id: Hashable) -> "ArtifactLeaseScope":
        return cls("video", video_id)

    @classmethod
    def global_scope(cls) -> "ArtifactLeaseScope":
        return cls("global")

    @property
    def is_global(self) -> bool:
        return self.kind == "global"

    @property
    def key(self) -> Hashable | str:
        """Return a stable integration key (``"global"`` or the video id)."""

        return "global" if self.is_global else self.video_id  # type: ignore[return-value]


class ArtifactLeaseOwner:
    """An opaque, stable owner identity for reentrant acquisitions.

    Owners intentionally compare by identity.  A caller can use any stable
    hashable object (for example a job id), but this helper avoids accidental
    collisions and makes the ownership boundary explicit.
    """

    __slots__ = ("_identity", "label")

    def __init__(self, label: str | None = None) -> None:
        self._identity = object()
        self.label = label

    def __hash__(self) -> int:
        return hash(self._identity)

    def __eq__(self, other: object) -> bool:
        return self is other

    def __repr__(self) -> str:
        if self.label is None:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}({self.label!r})"


@dataclass(slots=True)
class _OwnerHold:
    reads: int = 0
    writes: int = 0

    @property
    def active(self) -> bool:
        return self.reads > 0 or self.writes > 0


@dataclass(slots=True)
class _VideoState:
    readers: dict[Hashable, int] = field(default_factory=dict)
    writer: Hashable | None = None
    writer_depth: int = 0
    writer_waiters: deque["_Waiter"] = field(default_factory=deque)

    @property
    def active_count(self) -> int:
        return sum(self.readers.values()) + self.writer_depth


@dataclass(slots=True)
class _Waiter:
    scope: ArtifactLeaseScope
    mode: LeaseMode
    owner: Hashable


class ArtifactLease:
    """One manager acquisition.

    The token stores its owner and manager explicitly, so it can safely move
    from a synchronous route to an ASGI response callback or another worker
    thread.  ``release`` is idempotent, including when two threads race to
    release the same token.
    """

    __slots__ = ("_manager", "_scope", "_mode", "_owner", "_released")

    def __init__(
        self,
        manager: "ArtifactLeaseManager",
        scope: ArtifactLeaseScope,
        mode: LeaseMode,
        owner: Hashable,
    ) -> None:
        self._manager = manager
        self._scope = scope
        self._mode = mode
        self._owner = owner
        self._released = False

    @property
    def owner(self) -> Hashable:
        return self._owner

    @property
    def scope(self) -> ArtifactLeaseScope:
        return self._scope

    @property
    def key(self) -> Hashable | str:
        return self._scope.key

    @property
    def video_id(self) -> Hashable | None:
        return self._scope.video_id

    @property
    def mode(self) -> LeaseMode:
        return self._mode

    @property
    def released(self) -> bool:
        return self._manager._token_released(self)

    def release(self) -> None:
        """Release the token; repeated and cross-thread calls are harmless."""

        self._manager.release(self)

    def __enter__(self) -> "ArtifactLease":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.release()

    def __repr__(self) -> str:
        state = "released" if self._released else "active"
        return (
            f"{type(self).__name__}(scope={self._scope!r}, mode={self._mode.value!r}, "
            f"owner={self._owner!r}, {state})"
        )


class ArtifactLeaseManager:
    """Coordinate video and global artifact leases in one application instance.

    The manager owns only in-memory synchronization state.  It is safe for
    callers to create more than one manager when they represent independent
    application instances; managers intentionally do not share global state.
    """

    _DEFAULT_POLL_INTERVAL = 0.025

    def __init__(self, *, poll_interval: float = _DEFAULT_POLL_INTERVAL) -> None:
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self._poll_interval = float(poll_interval)
        self._condition = threading.Condition(threading.RLock())
        self._videos: dict[Hashable, _VideoState] = {}
        self._global_owner: Hashable | None = None
        self._global_depth = 0
        self._global_waiters: deque[_Waiter] = deque()
        self._owner_holds: dict[Hashable, dict[ArtifactLeaseScope, _OwnerHold]] = {}
        # A single explicit owner may have at most one pending acquisition.
        # This closes the race where two threads both observe no held scope,
        # then wait on different scopes and later create a cycle.
        self._pending_owners: dict[Hashable, _Waiter] = {}

    def new_owner(self, label: str | None = None) -> ArtifactLeaseOwner:
        """Return an explicit owner suitable for nested operations."""

        return ArtifactLeaseOwner(label)

    def _begin_acquire(
        self,
        scope: ArtifactLeaseScope | Hashable,
        mode: LeaseMode | str,
        owner: Hashable | None,
    ) -> tuple[ArtifactLeaseScope, LeaseMode, Hashable, ArtifactLease | _Waiter]:
        protected_scope = self._coerce_scope(scope)
        requested_mode = LeaseMode.coerce(mode)
        if protected_scope.is_global and requested_mode is not LeaseMode.WRITE:
            raise ValueError("global scope supports exclusive write only")
        request_owner = self._coerce_owner(owner)
        with self._condition:
            self._validate_nesting(protected_scope, requested_mode, request_owner)
            if request_owner in self._pending_owners:
                raise ArtifactLeaseNestingError(
                    "an owner may have only one pending lease acquisition"
                )
            if self._can_grant(protected_scope, requested_mode, request_owner):
                return (
                    protected_scope,
                    requested_mode,
                    request_owner,
                    self._grant(protected_scope, requested_mode, request_owner),
                )
            waiter = _Waiter(protected_scope, requested_mode, request_owner)
            self._enqueue_waiter(waiter)
            return protected_scope, requested_mode, request_owner, waiter

    def acquire(
        self,
        scope: ArtifactLeaseScope | Hashable,
        mode: LeaseMode | str = LeaseMode.READ,
        *,
        owner: Hashable | None = None,
        cancel_event: Any | None = None,
        checkpoint: Callable[[], Any] | Any | None = None,
        timeout: float | None = None,
    ) -> ArtifactLease:
        """Acquire a scope, waiting interruptibly until it becomes available.

        ``scope`` may be an :class:`ArtifactLeaseScope` or a video id.  A
        literal ``"global"`` is interpreted as the global scope by this
        generic method; callers with a video actually named ``"global"`` can
        use ``ArtifactLeaseScope.video("global")`` or the video wrappers.

        ``checkpoint`` is called before waiting and after each bounded wait.
        A callback may raise the host's cancellation/shutdown exception; a
        false return is treated as :class:`ArtifactLeaseCancelled`.  An event
        with ``is_set()`` can be supplied through ``cancel_event``.
        """
        self._validate_cancel_event(cancel_event)
        checkpoint_fn = self._coerce_checkpoint(checkpoint)
        deadline = self._deadline(timeout)
        self._check_interrupt(cancel_event, checkpoint_fn)

        waiter: _Waiter | None = None
        try:
            protected_scope, requested_mode, request_owner, result = self._begin_acquire(
                scope, mode, owner
            )
            if isinstance(result, ArtifactLease):
                return result
            waiter = result

            while True:
                # Run host code without the manager lock.  This is what keeps a
                # JobContext checkpoint free to inspect/cancel other state.
                self._check_interrupt(cancel_event, checkpoint_fn)
                with self._condition:
                    if self._can_grant(
                        protected_scope, requested_mode, request_owner, waiter
                    ):
                        self._dequeue_waiter(waiter)
                        self._validate_nesting(
                            protected_scope, requested_mode, request_owner
                        )
                        return self._grant(
                            protected_scope, requested_mode, request_owner
                        )

                    remaining = self._remaining(deadline)
                    if remaining == 0:
                        raise ArtifactLeaseTimeout(
                            f"timed out waiting for {protected_scope!r}"
                        )
                    wait_for = self._poll_interval
                    if remaining is not None:
                        wait_for = min(wait_for, remaining)
                    self._condition.wait(wait_for)
        except BaseException:
            # Removal is harmless when a timeout/callback exception happened
            # before registration or after the waiter already acquired.
            if waiter is not None:
                with self._condition:
                    self._dequeue_waiter(waiter)
            raise

    async def acquire_async(
        self,
        scope: ArtifactLeaseScope | Hashable,
        mode: LeaseMode | str = LeaseMode.READ,
        *,
        owner: Hashable | None = None,
    ) -> ArtifactLease:
        """Wait without borrowing the HTTP server's file-I/O worker threads.

        Async and synchronous callers share the same FIFO queues. Cancellation
        removes only this waiter; condition locks are never held across await.
        """
        waiter: _Waiter | None = None
        try:
            protected_scope, requested_mode, request_owner, result = self._begin_acquire(
                scope, mode, owner
            )
            if isinstance(result, ArtifactLease):
                return result
            waiter = result
            while True:
                # This also gives pending cancellation a chance before grant.
                await asyncio.sleep(self._poll_interval)
                with self._condition:
                    if self._can_grant(protected_scope, requested_mode, request_owner, waiter):
                        self._dequeue_waiter(waiter)
                        self._validate_nesting(protected_scope, requested_mode, request_owner)
                        return self._grant(protected_scope, requested_mode, request_owner)
        finally:
            if waiter is not None:
                with self._condition:
                    self._dequeue_waiter(waiter)

    def acquire_video(
        self,
        video_id: Hashable,
        *,
        mode: LeaseMode | str = LeaseMode.READ,
        owner: Hashable | None = None,
        cancel_event: Any | None = None,
        checkpoint: Callable[[], Any] | Any | None = None,
        timeout: float | None = None,
    ) -> ArtifactLease:
        """Acquire shared read or exclusive write access to one video."""

        return self.acquire(
            ArtifactLeaseScope.video(video_id),
            mode,
            owner=owner,
            cancel_event=cancel_event,
            checkpoint=checkpoint,
            timeout=timeout,
        )

    def acquire_video_read(self, video_id: Hashable, **kwargs: Any) -> ArtifactLease:
        """Acquire a shared read lease for one video."""

        kwargs["mode"] = LeaseMode.READ
        return self.acquire_video(video_id, **kwargs)

    def acquire_video_write(self, video_id: Hashable, **kwargs: Any) -> ArtifactLease:
        """Acquire an exclusive write lease for one video."""

        kwargs["mode"] = LeaseMode.WRITE
        return self.acquire_video(video_id, **kwargs)

    def acquire_global(
        self,
        *,
        owner: Hashable | None = None,
        cancel_event: Any | None = None,
        checkpoint: Callable[[], Any] | Any | None = None,
        timeout: float | None = None,
    ) -> ArtifactLease:
        """Acquire the library-wide exclusive lease."""

        return self.acquire(
            ArtifactLeaseScope.global_scope(),
            LeaseMode.WRITE,
            owner=owner,
            cancel_event=cancel_event,
            checkpoint=checkpoint,
            timeout=timeout,
        )

    def release(self, token: ArtifactLease) -> None:
        """Release ``token`` from any thread; repeated release is a no-op."""

        if not isinstance(token, ArtifactLease) or token._manager is not self:
            raise ValueError("token belongs to another artifact lease manager")
        with self._condition:
            if token._released:
                return

            scope = token._scope
            owner = token._owner
            hold_map = self._owner_holds.get(owner)
            owner_hold = hold_map.get(scope) if hold_map is not None else None
            if owner_hold is None or not owner_hold.active:
                # This indicates an invalid/corrupt token, but keeping release
                # idempotent is safer for response-finally cleanup than raising
                # after the underlying acquisition has already disappeared.
                token._released = True
                return

            if scope.is_global:
                if self._global_owner != owner:
                    token._released = True
                    return
                self._global_depth -= 1
                if self._global_depth == 0:
                    self._global_owner = None
                owner_hold.writes -= 1
            elif token._mode is LeaseMode.READ:
                state = self._videos.get(scope.video_id)
                if state is not None:
                    current = state.readers.get(owner, 0)
                    if current <= 1:
                        state.readers.pop(owner, None)
                    else:
                        state.readers[owner] = current - 1
                owner_hold.reads -= 1
            else:
                state = self._videos.get(scope.video_id)
                if state is not None and state.writer == owner:
                    state.writer_depth -= 1
                    if state.writer_depth == 0:
                        state.writer = None
                owner_hold.writes -= 1

            if not owner_hold.active:
                hold_map.pop(scope, None)
                if not hold_map:
                    self._owner_holds.pop(owner, None)
            token._released = True
            self._remove_empty_video(scope)
            self._condition.notify_all()

    def active_video_ids(self) -> tuple[Hashable, ...]:
        """Return active or waiting video keys for diagnostics/tests."""

        with self._condition:
            return tuple(self._videos)

    def active_count(self, scope: ArtifactLeaseScope | Hashable) -> int:
        """Return active acquisition depth for one scope (diagnostic helper)."""

        protected_scope = self._coerce_scope(scope)
        with self._condition:
            if protected_scope.is_global:
                return self._global_depth
            state = self._videos.get(protected_scope.video_id)
            return 0 if state is None else state.active_count

    def waiting_global_count(self) -> int:
        """Return the number of queued global writers."""

        with self._condition:
            return len(self._global_waiters)

    def _token_released(self, token: ArtifactLease) -> bool:
        with self._condition:
            return token._released

    @staticmethod
    def _coerce_owner(owner: Hashable | None) -> Hashable:
        request_owner: Hashable = ArtifactLeaseOwner() if owner is None else owner
        try:
            hash(request_owner)
        except TypeError as exc:
            raise TypeError("lease owner must be hashable") from exc
        return request_owner

    @staticmethod
    def _coerce_scope(scope: ArtifactLeaseScope | Hashable) -> ArtifactLeaseScope:
        if isinstance(scope, ArtifactLeaseScope):
            return scope
        if scope == "global":
            return ArtifactLeaseScope.global_scope()
        return ArtifactLeaseScope.video(scope)

    @staticmethod
    def _coerce_checkpoint(
        checkpoint: Callable[[], Any] | Any | None,
    ) -> Callable[[], Any] | None:
        if checkpoint is None:
            return None
        if callable(checkpoint):
            return checkpoint
        method = getattr(checkpoint, "checkpoint", None)
        if callable(method):
            return method
        raise TypeError("checkpoint must be callable or provide checkpoint()")

    @staticmethod
    def _validate_cancel_event(cancel_event: Any | None) -> None:
        if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
            raise TypeError("cancel_event must provide is_set()")

    @staticmethod
    def _deadline(timeout: float | None) -> float | None:
        if timeout is None:
            return None
        try:
            timeout_value = float(timeout)
        except (TypeError, ValueError) as exc:
            raise TypeError("timeout must be a number or None") from exc
        if timeout_value < 0:
            raise ValueError("timeout must be non-negative")
        return time.monotonic() + timeout_value

    @staticmethod
    def _remaining(deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    @staticmethod
    def _check_interrupt(
        cancel_event: Any | None,
        checkpoint: Callable[[], Any] | None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ArtifactLeaseCancelled("lease acquisition cancelled")
        if checkpoint is not None and checkpoint() is False:
            raise ArtifactLeaseCancelled("lease acquisition cancelled by checkpoint")

    def _validate_nesting(
        self,
        scope: ArtifactLeaseScope,
        mode: LeaseMode,
        owner: Hashable,
    ) -> None:
        holds = self._owner_holds.get(owner)
        if not holds:
            return

        same = holds.get(scope)
        other_scopes = [held_scope for held_scope, hold in holds.items()
                        if held_scope != scope and hold.active]
        if other_scopes:
            if scope.is_global:
                raise ArtifactLeaseUpgradeError(
                    "cannot upgrade a video lease to the global lease"
                )
            raise ArtifactLeaseNestingError(
                "an owner may nest leases only for the same protected scope"
            )
        if same is None or not same.active:
            return
        if scope.is_global:
            return
        if mode is LeaseMode.WRITE and same.reads > 0 and same.writes == 0:
            raise ArtifactLeaseUpgradeError(
                "cannot upgrade a video read lease to a write lease"
            )

    def _can_grant(
        self,
        scope: ArtifactLeaseScope,
        mode: LeaseMode,
        owner: Hashable,
        waiter: _Waiter | None = None,
    ) -> bool:
        if scope.is_global:
            if self._global_owner == owner:
                return True
            if self._global_owner is not None or any(
                state.active_count for state in self._videos.values()
            ):
                return False
            return bool(self._global_waiters) and self._global_waiters[0] is waiter

        state = self._videos.setdefault(scope.video_id, _VideoState())
        holds = self._owner_holds.get(owner, {}).get(scope)
        reentrant = holds is not None and holds.active

        if self._global_owner is not None:
            return reentrant
        if self._global_waiters and not reentrant:
            return False

        if mode is LeaseMode.READ:
            if state.writer is not None and state.writer != owner:
                return False
            if state.writer_waiters and not reentrant:
                return False
            return True

        if state.writer is not None:
            return state.writer == owner
        if state.readers and not (
            reentrant and set(state.readers).issubset({owner})
        ):
            return False
        if state.writer_waiters:
            return bool(waiter is not None and state.writer_waiters[0] is waiter)
        return True

    def _grant(
        self,
        scope: ArtifactLeaseScope,
        mode: LeaseMode,
        owner: Hashable,
    ) -> ArtifactLease:
        if scope.is_global:
            self._global_owner = owner
            self._global_depth += 1
        else:
            state = self._videos.setdefault(scope.video_id, _VideoState())
            if mode is LeaseMode.READ:
                state.readers[owner] = state.readers.get(owner, 0) + 1
            else:
                if state.writer is None:
                    state.writer = owner
                state.writer_depth += 1

        holds = self._owner_holds.setdefault(owner, {})
        owner_hold = holds.setdefault(scope, _OwnerHold())
        if mode is LeaseMode.READ:
            owner_hold.reads += 1
        else:
            owner_hold.writes += 1
        return ArtifactLease(self, scope, mode, owner)

    def _enqueue_waiter(self, waiter: _Waiter) -> None:
        self._pending_owners[waiter.owner] = waiter
        if waiter.scope.is_global:
            self._global_waiters.append(waiter)
            return
        if waiter.mode is LeaseMode.WRITE:
            state = self._videos.setdefault(waiter.scope.video_id, _VideoState())
            state.writer_waiters.append(waiter)

    def _dequeue_waiter(self, waiter: _Waiter) -> None:
        if self._pending_owners.get(waiter.owner) is waiter:
            self._pending_owners.pop(waiter.owner, None)
        if waiter.scope.is_global:
            try:
                self._global_waiters.remove(waiter)
            except ValueError:
                pass
            self._condition.notify_all()
            return
        if waiter.mode is LeaseMode.WRITE:
            state = self._videos.get(waiter.scope.video_id)
            if state is not None:
                try:
                    state.writer_waiters.remove(waiter)
                except ValueError:
                    pass
        self._remove_empty_video(waiter.scope)
        self._condition.notify_all()

    def _remove_empty_video(self, scope: ArtifactLeaseScope) -> None:
        if scope.is_global:
            return
        state = self._videos.get(scope.video_id)
        if state is not None and state.active_count == 0 and not state.writer_waiters:
            self._videos.pop(scope.video_id, None)


manager = ArtifactLeaseManager()


def write(video_id=None, *, owner=None, checkpoint=None):
    if video_id is None:
        return manager.acquire_global(owner=owner, checkpoint=checkpoint)
    return manager.acquire_video_write(video_id, owner=owner, checkpoint=checkpoint)


def read(video_id, *, owner=None, checkpoint=None):
    return manager.acquire_video_read(video_id, owner=owner, checkpoint=checkpoint)


__all__ = [
    "ArtifactLease",
    "ArtifactLeaseCancelled",
    "ArtifactLeaseConflict",
    "ArtifactLeaseError",
    "ArtifactLeaseManager",
    "ArtifactLeaseMode",
    "ArtifactLeaseNestingError",
    "ArtifactLeaseOwner",
    "ArtifactLeaseScope",
    "ArtifactLeaseTimeout",
    "ArtifactLeaseUpgradeError",
    "LeaseMode",
    "manager",
    "read",
    "write",
]
