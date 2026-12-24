"""Single-user local auth: Argon2id password + signed, sliding-expiry
session cookie. Everything else in this app assumes every /api/* request
(including /api/thumb, /api/file — not just JSON endpoints) has already
passed through this gate; that is enforced by an ASGI middleware, not by
per-route dependencies, so a newly added route can never accidentally ship
unauthenticated.

Login attempts go through an in-memory brute-force throttle (see
LoginThrottle below), because LAN mode puts the login form in front of every
device on the home network.
"""
import ipaddress
import math
import os
import re
import secrets
import threading
import time
from collections import deque

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from . import db

COOKIE_NAME = "lis_session"
DEFAULT_IDLE_SECONDS = 1800
PASSWORD_HASH_KEY = "auth_password_hash"
SESSION_VERSION_KEY = "session_version"

# Paths reachable without a session — must stay a short, explicit allow-list
# so every other /api/* route (including static file/thumbnail serving) is
# gated by default rather than opted out of by mistake.
PUBLIC_PATHS = {"/api/auth/status", "/api/auth/setup", "/api/auth/login", "/api/auth/logout"}

_hasher = PasswordHasher()


def test_mode_enabled() -> bool:
    """Explicit local development bypass used only by ``run_test.bat``."""
    return os.environ.get("LIS_TEST_MODE", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }


def _secret() -> bytes:
    s = db.get_setting("session_secret")
    if not s:
        s = secrets.token_urlsafe(32)
        db.set_setting("session_secret", s)
    return s.encode()


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(_secret(), salt="lis-session")


def idle_timeout_seconds() -> int:
    return int(db.get_setting("session_idle_seconds", str(DEFAULT_IDLE_SECONDS)))


def set_idle_timeout_seconds(seconds: int) -> None:
    if seconds < 60:
        raise ValueError("idle timeout must be at least 60 seconds")
    db.set_setting("session_idle_seconds", str(seconds))


def needs_setup() -> bool:
    return db.get_setting(PASSWORD_HASH_KEY) is None


def set_password(password: str) -> None:
    if len(password) < 4:
        raise ValueError("password too short")
    db.set_setting(PASSWORD_HASH_KEY, _hasher.hash(password))


def verify_password(password: str) -> bool:
    stored = db.get_setting(PASSWORD_HASH_KEY)
    if stored is None:
        return False
    try:
        return _hasher.verify(stored, password)
    except VerifyMismatchError:
        return False


# ---------- login throttle ----------
#
# * Per address: LOGIN_FREE_FAILURES failures in a row lock that address for
#   LOGIN_LOCK_BASE_SECONDS, and every further failure doubles the lock, up
#   to LOGIN_LOCK_MAX_SECONDS.
# * Shared ceiling: the same doubling applies to all non-loopback addresses
#   together once they reach LOGIN_SHARED_FREE_FAILURES, so cycling through
#   addresses buys an attacker nothing.
# * Failures are forgotten after LOGIN_FAILURE_WINDOW_SECONDS; a successful
#   login clears its own address at once (not the shared tally, which would
#   hand an attacker a fresh budget whenever the owner logs in).
# * Loopback follows the same per-address rule: a DNS-rebinding web page or
#   any other local program also arrives from 127.0.0.1, so it is not
#   trusted. It stays outside the shared ceiling, though, so an attack from
#   the LAN can never lock the owner out at the PC itself.
# * A throttled attempt is refused before the password is checked (otherwise
#   a locked-out attacker would still learn which guess was right) and does
#   not extend the lock.
#
# State is only failure timestamps per address, kept in memory: the app is a
# single process, and restarting it clears the throttle.

LOGIN_FREE_FAILURES = 5
LOGIN_SHARED_FREE_FAILURES = 20
LOGIN_LOCK_BASE_SECONDS = 30
LOGIN_LOCK_MAX_SECONDS = 15 * 60
LOGIN_FAILURE_WINDOW_SECONDS = 24 * 3600

# uvicorn trusts X-Forwarded-For from 127.0.0.1 by default and rewrites
# request.client from it. This app never runs behind a proxy, so any request
# carrying the header was relayed or forged locally; all of them share this
# one key instead of naming a fresh address per guess.
FORWARDED_CLIENT = "forwarded"


class LoginThrottled(Exception):
    def __init__(self, retry_after: int):
        super().__init__(retry_after)
        self.retry_after = retry_after


def _lock_remaining(failures: deque, free: int, now: float) -> float:
    if len(failures) < free:
        return 0.0
    lock = min(LOGIN_LOCK_MAX_SECONDS,
               LOGIN_LOCK_BASE_SECONDS * 2 ** (len(failures) - free))
    return max(0.0, failures[-1] + lock - now)


def _is_loopback(client: str) -> bool:
    try:
        return ipaddress.ip_address(client).is_loopback
    except ValueError:
        return False


class LoginThrottle:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}
        self._shared: deque[float] = deque()

    def _forget_before(self, cutoff: float) -> None:
        for key, failures in list(self._failures.items()):
            while failures and failures[0] < cutoff:
                failures.popleft()
            if not failures:
                del self._failures[key]
        while self._shared and self._shared[0] < cutoff:
            self._shared.popleft()

    def begin(self, client: str) -> float:
        """Admit one attempt from ``client`` or raise LoginThrottled.

        The attempt is booked as a failure up front, so parallel requests
        cannot all slip in before the first verdict; succeeded() takes it
        back. Returns the booking to hand to succeeded()."""
        shared = not _is_loopback(client)
        with self._lock:
            now = self._clock()
            self._forget_before(now - LOGIN_FAILURE_WINDOW_SECONDS)
            wait = _lock_remaining(self._failures.get(client, ()), LOGIN_FREE_FAILURES, now)
            if shared:
                wait = max(wait, _lock_remaining(self._shared, LOGIN_SHARED_FREE_FAILURES, now))
            if wait > 0:
                raise LoginThrottled(math.ceil(wait))
            self._failures.setdefault(client, deque()).append(now)
            if shared:
                self._shared.append(now)
            return now

    def succeeded(self, client: str, booked: float) -> None:
        with self._lock:
            self._failures.pop(client, None)
            if not _is_loopback(client):
                try:
                    self._shared.remove(booked)
                except ValueError:  # already aged out of the window
                    pass


login_throttle = LoginThrottle()


def login_client(request) -> str:
    """The address a login attempt is throttled under."""
    if "x-forwarded-for" in request.headers:
        return FORWARDED_CLIENT
    return request.client.host if request.client else "unknown"


def verify_login(request, password: str) -> bool:
    """verify_password() behind the brute-force throttle. Raises
    LoginThrottled, without looking at the password, while the caller is
    locked out."""
    client = login_client(request)
    booked = login_throttle.begin(client)
    if not verify_password(password):
        return False
    login_throttle.succeeded(client, booked)
    return True


def _session_version() -> int:
    try:
        return int(db.get_setting(SESSION_VERSION_KEY, "0") or 0)
    except (TypeError, ValueError):
        return 0


def revoke_sessions() -> int:
    with db.transaction():
        next_version = _session_version() + 1
        db.set_setting(SESSION_VERSION_KEY, str(next_version))
    return next_version


def _make_token() -> str:
    return _serializer().dumps({"a": True, "v": _session_version()})


def _token_valid(token: str) -> bool:
    try:
        data = _serializer().loads(token, max_age=idle_timeout_seconds())
        return (isinstance(data, dict)
                and data.get("a") is True
                and data.get("v", 0) == _session_version())
    except (BadSignature, SignatureExpired):
        return False


def is_authenticated(request) -> bool:
    """Whether this request carries a currently-valid session cookie. Used by
    the public /api/auth/status probe so the frontend can decide between the
    login screen and the app without tripping the 401 gate."""
    if test_mode_enabled():
        return True
    token = request.cookies.get(COOKIE_NAME)
    return bool(token and _token_valid(token))


def issue_cookie(response) -> None:
    response.set_cookie(
        COOKIE_NAME, _make_token(),
        max_age=idle_timeout_seconds(), httponly=True, samesite="strict",
    )


def clear_cookie(response) -> None:
    response.delete_cookie(COOKIE_NAME)


_LOCAL_HOSTNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.local)?$")
_ALLOWED_SPECIAL_HOSTS = frozenset({"localhost", "testserver", "testclient"})


def is_allowed_host(host_header: str | None) -> bool:
    """Reject public domains and public IPs in the HTTP Host header.

    Blocks DNS-rebinding pages (e.g. ``evil.com`` pointing at ``127.0.0.1``)
    while allowing loopback, private/link-local LAN IPs, single-label machine
    names, ``.local`` mDNS names, and FastAPI's ``testserver`` host.
    """
    if not host_header:
        return False
    raw = host_header.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False

    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return False
        host = raw[1:end]
        rest = raw[end + 1:]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return False
    else:
        if raw.count(":") > 1:
            return False
        if ":" in raw:
            host, port = raw.rsplit(":", 1)
            if not port.isdigit():
                return False
        else:
            host = raw

    host = host.rstrip(".").lower()
    if not host:
        return False
    if host in _ALLOWED_SPECIAL_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return bool(_LOCAL_HOSTNAME_RE.match(host))
    return (not ip.is_unspecified
            and (ip.is_loopback or ip.is_private or ip.is_link_local))


def install(app: FastAPI) -> None:
    @app.middleware("http")
    async def auth_gate(request: Request, call_next):
        path = request.url.path
        if test_mode_enabled() or not path.startswith("/api/") or path in PUBLIC_PATHS:
            return await call_next(request)

        token = request.cookies.get(COOKIE_NAME)
        if not token or not _token_valid(token):
            return JSONResponse({"detail": "unauthenticated"}, status_code=401)

        response = await call_next(request)
        issue_cookie(response)  # sliding expiration: touch renews the idle window
        return response
