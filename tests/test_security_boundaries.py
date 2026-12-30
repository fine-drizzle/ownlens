"""Regression tests for HTTP security boundaries: middleware ordering,
OpenAPI exposure, security response headers, and Host-header validation.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.auth as auth
import app.main as main
import app.minor_guard as minor_guard


@pytest.mark.parametrize("host", [
    "127.0.0.1",
    "127.0.0.1:8010",
    "localhost",
    "localhost:8010",
    "[::1]",
    "[::1]:8010",
    "192.168.1.20:8010",
    "10.0.0.5:8010",
    "172.16.0.8:8010",
    "[fd00::1]:8010",
    "my-desktop:8010",
    "my-desktop.local:8010",
    "testserver",
])
def test_is_allowed_host_accepts_local_and_private_hosts(host: str):
    assert auth.is_allowed_host(host) is True


@pytest.mark.parametrize("host", [
    None,
    "",
    "   ",
    "evil.com",
    "evil.com:8010",
    "127.0.0.1.nip.io:8010",
    "8.8.8.8:8010",
    "0.0.0.0:8010",
    "[::]:8010",
    "localhost:abc",
    "[::1",
    "localhost bad",
])
def test_is_allowed_host_rejects_public_and_malformed_hosts(host: str | None):
    assert auth.is_allowed_host(host) is False


def test_unauthenticated_blocked_video_returns_401_not_404(app_db, monkeypatch):
    auth.set_password("secret-pass")
    monkeypatch.setattr(minor_guard, "is_video_blocked", lambda vid: vid == 42)

    client = TestClient(main.app)
    unauth = client.get("/api/videos/42/frames")
    assert unauth.status_code == 401

    client.cookies.set(auth.COOKIE_NAME, auth._make_token())
    authed = client.get("/api/videos/42/frames")
    assert authed.status_code == 404


def test_openapi_schema_is_disabled(app_db):
    r = TestClient(main.app).get("/openapi.json")
    assert r.status_code == 404


def test_security_headers_and_host_rejection(app_db):
    client = TestClient(main.app)
    ok = client.get("/healthz")
    assert ok.status_code == 200
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["x-frame-options"] == "DENY"
    assert ok.headers["referrer-policy"] == "no-referrer"

    bad = client.get("/healthz", headers={"host": "evil.com:8010"})
    assert bad.status_code == 421
    assert bad.headers["x-content-type-options"] == "nosniff"
    assert bad.headers["x-frame-options"] == "DENY"
    assert bad.headers["referrer-policy"] == "no-referrer"
