"""Tests for LAN / phone access settings, interface filtering, mDNS, PWA shell, and auth boundaries."""
from __future__ import annotations

import asyncio
import socket
import struct
import urllib.request

import pytest
from fastapi.testclient import TestClient

import app.auth as auth
import app.lan_access as lan_access
import app.main as main


def _make_mdns_query(name: str, qtype: int = 1, qclass: int = 1) -> bytes:
    header = struct.pack("!HHHHHH", 0, 0x0000, 1, 0, 0, 0)
    return header + lan_access._encode_dns_name(name) + struct.pack("!HH", qtype, qclass)


def _fetch_healthz(port: int) -> tuple[int, bytes]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
        return resp.status, resp.read()


# ---------- interface filtering ----------

def test_select_lan_interfaces_filters_virtual_and_non_private():
    candidates = [
        lan_access.LanInterface("172.26.192.1", "vEthernet (WSL)", "Hyper-V Virtual Ethernet", "ethernet", False, True),
        lan_access.LanInterface("172.19.48.1", "vEthernet (Default Switch)", "Hyper-V Virtual Ethernet", "ethernet", False, True),
        lan_access.LanInterface("100.75.63.106", "Tailscale", "Tailscale Tunnel", "other", False, True),
        lan_access.LanInterface("169.254.12.34", "Ethernet 2", "Realtek", "ethernet", False, False),
        lan_access.LanInterface("192.168.3.12", "Wi-Fi 3", "Intel Wi-Fi 6", "wifi", True, False),
        lan_access.LanInterface("10.0.0.5", "Ethernet", "Intel Gigabit", "ethernet", True, False),
    ]
    selected = lan_access.select_lan_interfaces(candidates, preferred_ip="192.168.3.12")
    assert [i.ip for i in selected] == ["192.168.3.12", "10.0.0.5"]


def test_select_lan_interfaces_allows_offline_lan_without_gateway():
    candidates = [
        lan_access.LanInterface("172.26.192.1", "vEthernet (WSL)", "Hyper-V", "ethernet", False, True),
        lan_access.LanInterface("192.168.50.10", "Wi-Fi", "Intel Wi-Fi", "wifi", False, False),
    ]
    selected = lan_access.select_lan_interfaces(candidates)
    assert [i.ip for i in selected] == ["192.168.50.10"]


# ---------- RFC 6762 mDNS packet parsing & building ----------

def test_mdns_query_parse_and_response_build():
    pkt = _make_mdns_query("OwnLens.LOCAL", qtype=1, qclass=0x8001)
    parsed = lan_access.parse_mdns_queries(pkt)
    assert parsed == [("ownlens.local", 1, 0x8001)]

    resp = lan_access.build_mdns_a_response("ownlens.local", "192.168.3.12", ttl=120)
    txid, flags, qd, an, ns, ar = struct.unpack("!HHHHHH", resp[:12])
    assert (txid, flags, qd, an, ns, ar) == (0, 0x8400, 0, 1, 0, 0)
    # Response packets must be ignored by query parser
    assert lan_access.parse_mdns_queries(resp) == []
    # Encoded A record ends with TTL + rdlength(4) + IPv4 bytes
    assert resp[-4:] == socket.inet_aton("192.168.3.12")
    rtype, rclass, ttl, rdlen = struct.unpack("!HHIH", resp[-14:-4])
    assert (rtype, rclass, ttl, rdlen) == (1, 0x8001, 120, 4)

    goodbye = lan_access.build_mdns_a_response("ownlens.local", "192.168.3.12", ttl=0)
    _, _, gttl, _ = struct.unpack("!HHIH", goodbye[-14:-4])
    assert gttl == 0


def test_mdns_decode_guards_against_pointer_cycles():
    # Malformed self-referential compression pointer at offset 12
    bad_pkt = struct.pack("!HHHHHH", 0, 0, 1, 0, 0, 0) + b"\xC0\x0C\x00\x01\x00\x01"
    assert lan_access.parse_mdns_queries(bad_pkt) == []


# ---------- API & security boundaries ----------

def test_lan_endpoints_require_authentication(app_db):
    auth.set_password("secret-pass")
    client = TestClient(main.app)
    assert client.get("/api/lan/status").status_code == 401
    assert client.put("/api/lan/settings", json={"enabled": True}).status_code == 401
    assert client.post("/api/lan/refresh").status_code == 401


def test_lan_default_is_disabled_and_persists(api_client, monkeypatch):
    mgr = lan_access.LanAccessManager()
    monkeypatch.setattr(lan_access, "manager", mgr)
    monkeypatch.setattr(lan_access, "discover_lan_interfaces", lambda: [
        lan_access.LanInterface("192.168.3.12", "Wi-Fi", "Intel Wi-Fi", "wifi", True, False),
    ])

    st = api_client.get("/api/lan/status").json()
    assert st["enabled"] is False
    assert st["active"] is False
    assert st["test_mode"] is False
    assert st["urls"] == []

    # Simulate startup_forced=True (e.g., run_lan.bat) so active=True without binding real ports in TestClient
    mgr._runtime_host = "0.0.0.0"
    mgr._runtime_port = 8010
    upd = api_client.put("/api/lan/settings", json={"enabled": True}).json()
    assert upd["enabled"] is True
    assert upd["active"] is True
    assert lan_access.is_enabled() is True
    assert any(u["url"] == "http://192.168.3.12:8010" and u["qr_svg"] for u in upd["urls"])

    upd2 = api_client.put("/api/lan/settings", json={"enabled": False}).json()
    assert upd2["enabled"] is False
    assert lan_access.is_enabled() is False


def test_lan_is_refused_in_test_mode(app_db, monkeypatch):
    monkeypatch.setenv("LIS_TEST_MODE", "1")
    client = TestClient(main.app)
    st = client.get("/api/lan/status").json()
    assert st["test_mode"] is True
    assert st["enabled"] is False
    assert st["active"] is False

    r = client.put("/api/lan/settings", json={"enabled": True})
    assert r.status_code == 400


def test_live_hot_toggle_starts_and_stops_real_http_listener(app_db, monkeypatch):
    """End-to-end check that LanAccessManager hot-binds and tears down a real
    uvicorn listener on an ephemeral port without restarting the main server."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    free_port = probe.getsockname()[1]
    probe.close()

    mgr = lan_access.LanAccessManager()
    mgr._app = main.app
    mgr._runtime_host = "127.0.0.1"
    mgr._runtime_port = free_port

    # Use 127.0.0.1 in a stubbed interface list (bypass private-non-loopback check only via mock)
    monkeypatch.setattr(lan_access, "discover_lan_interfaces", lambda: [
        lan_access.LanInterface("127.0.0.1", "Loopback Test", "", "wifi", True, False),
    ])

    async def exercise():
        res = await mgr.set_enabled(True)
        assert res["enabled"] is True
        assert res["active"] is True
        await asyncio.sleep(0.15)
        status, body = await asyncio.to_thread(_fetch_healthz, free_port)
        assert status == 200
        assert b'"ok"' in body

        res_off = await mgr.set_enabled(False)
        assert res_off["enabled"] is False
        assert res_off["active"] is False
        await mgr.shutdown()

    asyncio.run(exercise())

    # Port must be closed cleanly after toggling off
    with pytest.raises(OSError):
        with socket.create_connection(("127.0.0.1", free_port), timeout=0.5):
            pass


# ---------- PWA manifest & icons ----------

def test_pwa_manifest_and_icons_served_and_linked(app_db):
    client = TestClient(main.app)
    shell = client.get("/").text
    assert 'rel="manifest" href="/manifest.webmanifest"' in shell
    assert 'rel="apple-touch-icon" sizes="180x180" href="/icons/icon-180.png"' in shell

    manifest = client.get("/manifest.webmanifest")
    assert manifest.status_code == 200
    assert "application/manifest+json" in manifest.headers["content-type"]
    data = manifest.json()
    assert data["name"] == "OwnLens"
    assert data["display"] == "standalone"

    for icon in ("/icons/icon-180.png", "/icons/icon-192.png", "/icons/icon-512.png"):
        r = client.get(icon)
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content.startswith(b"\x89PNG\r\n\x1a\n")
