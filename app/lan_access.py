"""LAN / phone access manager: persisted default, live hot-toggle listeners,
smart interface filtering, zero-dependency mDNS (``ownlens.local``), and
inline SVG QR codes.

Security posture (see SECURITY.md):
- Disabled by default (``lan_access_enabled = "0"``). On a fresh library, the
  server listens strictly on ``127.0.0.1``.
- Strictly refused in passwordless test mode (``LIS_TEST_MODE=1``).
- Never embeds secrets or login tokens in URLs or QR codes; password auth and
  login throttling stay enforced on every LAN request.
- Filters out virtual switches (WSL/Hyper-V/Docker), tunnels (Tailscale/VPN),
  and non-private addresses so only reachable home-LAN IPv4 interfaces are
  bound and shown.
"""
from __future__ import annotations

import asyncio
import ctypes
import errno
import gc
import ipaddress
import logging
import os
import re
import socket
import struct
import sys
from dataclasses import dataclass
from typing import Any

import qrcode
import uvicorn
from qrcode.image.svg import SvgPathFillImage

from . import auth, db

_log = logging.getLogger(__name__)

SETTING_ENABLED = "lan_access_enabled"
MDNS_HOST_LABEL = "ownlens"
MDNS_GROUP = "224.0.0.251"
MDNS_PORT = 5353
MDNS_TTL = 120
RECONCILE_INTERVAL_S = 30.0

_VALID_MDNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

_VIRTUAL_TOKENS = (
    "vethernet", "hyper-v", "wsl", "docker", "vmware", "virtualbox", "vbox",
    "tailscale", "zerotier", "wireguard", "wintun", "tap-windows", "tap adapter",
    "openvpn", "nordlynx", "npcap", "bluetooth", "km-test", "teredo", "isatap",
    "6to4", "loopback", "pseudo-interface", "hamachi", "radmin", "cscotun",
)


@dataclass(frozen=True)
class LanInterface:
    ip: str
    name: str
    description: str
    kind: str           # "wifi" | "ethernet" | "other"
    has_gateway: bool
    is_virtual: bool


def is_enabled() -> bool:
    """Persisted default: whether LAN access should be open automatically."""
    if auth.test_mode_enabled():
        return False
    return db.get_setting(SETTING_ENABLED, "0") == "1"


def set_enabled_setting(enabled: bool) -> bool:
    if auth.test_mode_enabled():
        return False
    db.set_setting(SETTING_ENABLED, "1" if enabled else "0")
    return enabled


def is_loopback_client(host: str | None) -> bool:
    if not host:
        return True
    if host in {"testclient", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_private_lan_ipv4(addr: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(addr)
    except ValueError:
        return False
    return (
        ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_unspecified
        and not ip.is_multicast
    )


def _looks_virtual(name: str, description: str, if_type: int = 0) -> bool:
    # MIB_IF_TYPE_LOOPBACK=24, IF_TYPE_PROP_VIRTUAL=53, IF_TYPE_TUNNEL=131
    if if_type in (24, 53, 131):
        return True
    text = f"{name} {description}".lower()
    return any(tok in text for tok in _VIRTUAL_TOKENS)


def _kind_from_if_type(if_type: int, name: str, description: str) -> str:
    # IF_TYPE_IEEE80211 = 71, IF_TYPE_ETHERNET_CSMACD = 6
    if if_type == 71:
        return "wifi"
    if if_type == 6:
        return "ethernet"
    text = f"{name} {description}".lower()
    if "wi-fi" in text or "wifi" in text or "wireless" in text or "wlan" in text:
        return "wifi"
    if "ethernet" in text or "乙太" in text or "以太" in text or "lan" in text:
        return "ethernet"
    return "other"


def _default_route_ipv4() -> str | None:
    """Return the local IPv4 chosen by the OS routing table (no packets sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 80))
        ip = s.getsockname()[0]
        return ip if _is_private_lan_ipv4(ip) else None
    except OSError:
        return None
    finally:
        s.close()


def _discover_windows_interfaces() -> list[LanInterface]:
    """Enumerate active IPv4 interfaces via Win32 GetAdaptersAddresses (no shell)."""
    from ctypes import wintypes

    AF_INET = 2
    GAA_FLAG_INCLUDE_GATEWAYS = 0x0080
    ERROR_BUFFER_OVERFLOW = 111
    IF_OPER_STATUS_UP = 1

    class SOCKADDR_IN(ctypes.Structure):
        _fields_ = [
            ("sin_family", ctypes.c_ushort),
            ("sin_port", ctypes.c_ushort),
            ("sin_addr", ctypes.c_ubyte * 4),
            ("sin_zero", ctypes.c_ubyte * 8),
        ]

    class SOCKET_ADDRESS(ctypes.Structure):
        _fields_ = [
            ("lpSockaddr", ctypes.c_void_p),
            ("iSockaddrLength", ctypes.c_int),
        ]

    class IP_ADAPTER_UNICAST_ADDRESS(ctypes.Structure):
        pass

    IP_ADAPTER_UNICAST_ADDRESS._fields_ = [
        ("Length", wintypes.ULONG),
        ("Flags", wintypes.DWORD),
        ("Next", ctypes.POINTER(IP_ADAPTER_UNICAST_ADDRESS)),
        ("Address", SOCKET_ADDRESS),
    ]

    class IP_ADAPTER_GATEWAY_ADDRESS(ctypes.Structure):
        pass

    IP_ADAPTER_GATEWAY_ADDRESS._fields_ = [
        ("Length", wintypes.ULONG),
        ("Reserved", wintypes.DWORD),
        ("Next", ctypes.POINTER(IP_ADAPTER_GATEWAY_ADDRESS)),
        ("Address", SOCKET_ADDRESS),
    ]

    class IP_ADAPTER_ADDRESSES(ctypes.Structure):
        pass

    IP_ADAPTER_ADDRESSES._fields_ = [
        ("Length", wintypes.ULONG),
        ("IfIndex", wintypes.DWORD),
        ("Next", ctypes.POINTER(IP_ADAPTER_ADDRESSES)),
        ("AdapterName", ctypes.c_char_p),
        ("FirstUnicastAddress", ctypes.POINTER(IP_ADAPTER_UNICAST_ADDRESS)),
        ("FirstAnycastAddress", ctypes.c_void_p),
        ("FirstMulticastAddress", ctypes.c_void_p),
        ("FirstDnsServerAddress", ctypes.c_void_p),
        ("DnsSuffix", ctypes.c_wchar_p),
        ("Description", ctypes.c_wchar_p),
        ("FriendlyName", ctypes.c_wchar_p),
        ("PhysicalAddress", ctypes.c_ubyte * 8),
        ("PhysicalAddressLength", wintypes.DWORD),
        ("Flags", wintypes.DWORD),
        ("Mtu", wintypes.DWORD),
        ("IfType", wintypes.DWORD),
        ("OperStatus", ctypes.c_int),
        ("Ipv6IfIndex", wintypes.DWORD),
        ("ZoneIndices", wintypes.DWORD * 16),
        ("FirstPrefix", ctypes.c_void_p),
        ("TransmitLinkSpeed", ctypes.c_uint64),
        ("ReceiveLinkSpeed", ctypes.c_uint64),
        ("FirstWinsServerAddress", ctypes.c_void_p),
        ("FirstGatewayAddress", ctypes.POINTER(IP_ADAPTER_GATEWAY_ADDRESS)),
    ]

    iphlpapi = ctypes.WinDLL("iphlpapi")
    iphlpapi.GetAdaptersAddresses.argtypes = [
        wintypes.ULONG, wintypes.ULONG, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.POINTER(wintypes.ULONG),
    ]
    iphlpapi.GetAdaptersAddresses.restype = wintypes.ULONG

    size = wintypes.ULONG(16384)
    buf = ctypes.create_string_buffer(size.value)
    ret = iphlpapi.GetAdaptersAddresses(AF_INET, GAA_FLAG_INCLUDE_GATEWAYS, None, buf, ctypes.byref(size))
    if ret == ERROR_BUFFER_OVERFLOW:
        buf = ctypes.create_string_buffer(size.value)
        ret = iphlpapi.GetAdaptersAddresses(AF_INET, GAA_FLAG_INCLUDE_GATEWAYS, None, buf, ctypes.byref(size))
    if ret != 0:
        return []

    found: list[LanInterface] = []
    ptr = ctypes.cast(buf, ctypes.POINTER(IP_ADAPTER_ADDRESSES))
    while ptr:
        a = ptr.contents
        if a.OperStatus == IF_OPER_STATUS_UP:
            name = a.FriendlyName or ""
            desc = a.Description or ""
            if_type = int(a.IfType)
            virtual = _looks_virtual(name, desc, if_type)
            kind = _kind_from_if_type(if_type, name, desc)

            has_gw = False
            gw_ptr = a.FirstGatewayAddress
            while gw_ptr:
                sa_ptr = gw_ptr.contents.Address.lpSockaddr
                if sa_ptr:
                    sa = ctypes.cast(sa_ptr, ctypes.POINTER(SOCKADDR_IN)).contents
                    if sa.sin_family == AF_INET and bytes(sa.sin_addr) != b"\x00\x00\x00\x00":
                        has_gw = True
                        break
                gw_ptr = gw_ptr.contents.Next

            u_ptr = a.FirstUnicastAddress
            while u_ptr:
                sa_ptr = u_ptr.contents.Address.lpSockaddr
                if sa_ptr:
                    sa = ctypes.cast(sa_ptr, ctypes.POINTER(SOCKADDR_IN)).contents
                    if sa.sin_family == AF_INET:
                        ip = socket.inet_ntoa(bytes(sa.sin_addr))
                        if _is_private_lan_ipv4(ip):
                            found.append(LanInterface(
                                ip=ip,
                                name=name or ip,
                                description=desc,
                                kind=kind,
                                has_gateway=has_gw,
                                is_virtual=virtual,
                            ))
                u_ptr = u_ptr.contents.Next
        ptr = a.Next
    return found


def _discover_fallback_interfaces() -> list[LanInterface]:
    ips: list[str] = []
    primary = _default_route_ipv4()
    if primary:
        ips.append(primary)
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if _is_private_lan_ipv4(ip) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return [
        LanInterface(
            ip=ip, name="LAN", description="", kind="other",
            has_gateway=(ip == primary), is_virtual=False,
        )
        for ip in ips
    ]


def select_lan_interfaces(candidates: list[LanInterface], preferred_ip: str | None = None) -> list[LanInterface]:
    """Filter out virtual/unreachable adapters and rank the best LAN IP first."""
    seen: set[str] = set()
    clean: list[LanInterface] = []
    for item in candidates:
        if item.ip in seen or not _is_private_lan_ipv4(item.ip):
            continue
        seen.add(item.ip)
        clean.append(item)

    physical = [i for i in clean if not i.is_virtual]
    with_gw = [i for i in physical if i.has_gateway]
    chosen = with_gw or physical

    def sort_key(i: LanInterface):
        return (
            0 if (preferred_ip and i.ip == preferred_ip) else 1,
            0 if i.has_gateway else 1,
            0 if i.kind == "wifi" else (1 if i.kind == "ethernet" else 2),
            i.name.lower(),
            i.ip,
        )

    return sorted(chosen, key=sort_key)


def discover_lan_interfaces() -> list[LanInterface]:
    """Return reachable private LAN IPv4 adapters, best first."""
    candidates: list[LanInterface] = []
    if sys.platform == "win32":
        try:
            candidates = _discover_windows_interfaces()
        except Exception as exc:
            _log.warning("Windows interface enumeration failed, falling back: %s", exc)
    if not candidates:
        candidates = _discover_fallback_interfaces()
    return select_lan_interfaces(candidates, preferred_ip=_default_route_ipv4())


def local_hostname_mdns() -> str | None:
    """Return ``<pc-name>.local`` if this machine's hostname is valid for mDNS."""
    try:
        raw = socket.gethostname().strip().lower().rstrip(".")
    except OSError:
        return None
    if raw.endswith(".local"):
        raw = raw[:-6]
    if not raw or raw == "localhost" or not _VALID_MDNS_LABEL_RE.match(raw):
        return None
    return f"{raw}.local"


def make_qr_svg(url: str) -> str:
    """Render an offline inline SVG QR code containing only ``url``."""
    qr = qrcode.make(url, image_factory=SvgPathFillImage, border=2)
    return qr.to_string(encoding="unicode")


# ---------- zero-dependency RFC 6762 mDNS responder (ownlens.local) ----------

def _encode_dns_name(name: str) -> bytes:
    parts = [p.encode("ascii") for p in name.rstrip(".").split(".") if p]
    return b"".join(bytes([len(p)]) + p for p in parts) + b"\x00"


def _decode_dns_name(packet: bytes, offset: int) -> tuple[str, int] | None:
    labels: list[str] = []
    jumped = False
    next_offset = offset
    seen_offsets: set[int] = set()
    n = len(packet)

    while offset < n:
        if offset in seen_offsets:
            return None
        seen_offsets.add(offset)
        length = packet[offset]
        if length == 0:
            if not jumped:
                next_offset = offset + 1
            break
        if (length & 0xC0) == 0xC0:
            if offset + 1 >= n:
                return None
            ptr = ((length & 0x3F) << 8) | packet[offset + 1]
            if not jumped:
                next_offset = offset + 2
                jumped = True
            offset = ptr
            continue
        if length & 0xC0:
            return None
        offset += 1
        if offset + length > n:
            return None
        try:
            labels.append(packet[offset:offset + length].decode("ascii"))
        except UnicodeDecodeError:
            return None
        offset += length
    else:
        return None

    return ".".join(labels).lower(), next_offset


def parse_mdns_queries(packet: bytes) -> list[tuple[str, int, int]]:
    """Parse ``(qname_lower, qtype, qclass)`` tuples from an mDNS query packet."""
    if len(packet) < 12:
        return []
    _txid, flags, qdcount, _ancount, _nscount, _arcount = struct.unpack("!HHHHHH", packet[:12])
    if flags & 0x8000:  # response, not a query
        return []
    offset = 12
    out: list[tuple[str, int, int]] = []
    for _ in range(min(qdcount, 32)):
        decoded = _decode_dns_name(packet, offset)
        if decoded is None:
            break
        qname, offset = decoded
        if offset + 4 > len(packet):
            break
        qtype, qclass = struct.unpack("!HH", packet[offset:offset + 4])
        offset += 4
        out.append((qname, qtype, qclass))
    return out


def build_mdns_a_response(fqdn: str, ipv4: str, ttl: int = MDNS_TTL) -> bytes:
    """Build an authoritative RFC 6762 mDNS A-record response packet."""
    header = struct.pack("!HHHHHH", 0, 0x8400, 0, 1, 0, 0)
    encoded = _encode_dns_name(fqdn)
    rdata = socket.inet_aton(ipv4)
    # 0x8001 = class IN with RFC 6762 cache-flush bit set
    answer = encoded + struct.pack("!HHIH", 1, 0x8001, max(0, int(ttl)), 4) + rdata
    return header + answer


class _MdnsProtocol(asyncio.DatagramProtocol):
    def __init__(self, responder: "MdnsResponder"):
        self._responder = responder

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._responder.handle_packet(data, addr)

    def error_received(self, exc: Exception) -> None:
        _log.debug("mDNS socket error: %s", exc)


class MdnsResponder:
    """Lightweight mDNS responder advertising ``ownlens.local`` -> primary LAN IP."""

    def __init__(self, label: str = MDNS_HOST_LABEL):
        self.fqdn = f"{label.lower()}.local"
        self._ips: list[str] = []
        self._transport: asyncio.DatagramTransport | None = None
        self._sock: socket.socket | None = None
        self._joined_ips: set[str] = set()

    @property
    def running(self) -> bool:
        return self._transport is not None and not self._transport.is_closing()

    @property
    def primary_ip(self) -> str | None:
        return self._ips[0] if self._ips else None

    async def start(self, ips: list[str]) -> bool:
        clean_ips = [ip for ip in ips if _is_private_lan_ipv4(ip)]
        if not clean_ips:
            await self.stop()
            return False
        if self.running:
            self.update_ips(clean_ips)
            return True

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("", MDNS_PORT))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)

            joined: set[str] = set()
            for ip in clean_ips:
                try:
                    mreq = struct.pack("4s4s", socket.inet_aton(MDNS_GROUP), socket.inet_aton(ip))
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                    joined.add(ip)
                except OSError as exc:
                    _log.debug("mDNS IP_ADD_MEMBERSHIP failed on %s: %s", ip, exc)
            if not joined:
                sock.close()
                return False

            sock.setblocking(False)
            loop = asyncio.get_running_loop()
            transport, _ = await loop.create_datagram_endpoint(
                lambda: _MdnsProtocol(self), sock=sock,
            )
            self._sock = sock
            self._transport = transport
            self._joined_ips = joined
            self._ips = clean_ips
            self._send_multicast(ttl=MDNS_TTL)
            _log.info("mDNS responder active: %s -> %s", self.fqdn, clean_ips[0])
            return True
        except OSError as exc:
            _log.warning("mDNS responder unavailable (falling back to hostname/IP): %s", exc)
            try:
                sock.close()
            except OSError:
                pass
            return False

    def update_ips(self, ips: list[str]) -> None:
        clean_ips = [ip for ip in ips if _is_private_lan_ipv4(ip)]
        if not self.running or not self._sock or not clean_ips:
            return
        changed = clean_ips != self._ips
        for ip in clean_ips:
            if ip not in self._joined_ips:
                try:
                    mreq = struct.pack("4s4s", socket.inet_aton(MDNS_GROUP), socket.inet_aton(ip))
                    self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                    self._joined_ips.add(ip)
                except OSError:
                    pass
        self._ips = clean_ips
        if changed:
            self._send_multicast(ttl=MDNS_TTL)

    def _send_multicast(self, ttl: int) -> None:
        if not self.running or not self._sock or not self._ips:
            return
        for ip in self._ips:
            pkt = build_mdns_a_response(self.fqdn, ip, ttl=ttl)
            try:
                self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip))
                self._transport.sendto(pkt, (MDNS_GROUP, MDNS_PORT))
            except OSError as exc:
                _log.debug("mDNS announce on %s failed: %s", ip, exc)

    def handle_packet(self, data: bytes, addr: tuple[str, int]) -> None:
        if not self.running or not self._ips:
            return
        queries = parse_mdns_queries(data)
        if not queries:
            return
        want_unicast = False
        matched = False
        for qname, qtype, qclass in queries:
            if qname == self.fqdn and qtype in (1, 255) and (qclass & 0x7FFF) in (1, 255):
                matched = True
                if qclass & 0x8000:
                    want_unicast = True
        if not matched:
            return
        # Pick the LAN interface on the same /24 subnet as the querier if possible,
        # otherwise use the primary LAN IP.
        sender_ip = addr[0]
        reply_ip = self._pick_ip_for_sender(sender_ip)
        pkt = build_mdns_a_response(self.fqdn, reply_ip, ttl=MDNS_TTL)
        try:
            if want_unicast:
                self._transport.sendto(pkt, addr)
            else:
                if self._sock:
                    self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(reply_ip))
                self._transport.sendto(pkt, (MDNS_GROUP, MDNS_PORT))
        except OSError as exc:
            _log.debug("mDNS reply failed: %s", exc)

    def _pick_ip_for_sender(self, sender_ip: str) -> str:
        sender_prefix = ".".join(sender_ip.split(".")[:3])
        for ip in self._ips:
            if ".".join(ip.split(".")[:3]) == sender_prefix:
                return ip
        return self._ips[0]

    async def stop(self) -> None:
        if self.running:
            self._send_multicast(ttl=0)  # RFC 6762 goodbye
        transport, self._transport = self._transport, None
        self._sock = None
        self._joined_ips.clear()
        self._ips = []
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass


# ---------- Live LAN listener manager ----------

@dataclass
class _ManagedListener:
    ip: str
    port: int
    server: uvicorn.Server
    sock: socket.socket
    task: asyncio.Task


class LanAccessManager:
    """Coordinates persisted LAN settings, hot-toggled uvicorn listeners, and mDNS."""

    def __init__(self) -> None:
        self._app: Any = None
        self._lock = asyncio.Lock()
        self._listeners: dict[str, _ManagedListener] = {}
        self._mdns = MdnsResponder(MDNS_HOST_LABEL)
        self._reconcile_task: asyncio.Task | None = None
        self._deferred_stop_task: asyncio.Task | None = None
        self._runtime_host: str | None = None
        self._runtime_port: int | None = None
        self._last_error: str | None = None
        self._read_env_runtime()

    def _read_env_runtime(self) -> None:
        host = os.environ.get("LIS_SERVER_HOST", "").strip()
        port_raw = os.environ.get("LIS_SERVER_PORT", "").strip()
        if host:
            self._runtime_host = host
        if port_raw.isdigit() and 1 <= int(port_raw) <= 65535:
            self._runtime_port = int(port_raw)

    def _managed_socket_ids(self) -> set[int]:
        return {id(entry.sock) for entry in self._listeners.values() if entry.sock is not None}

    def _primary_owns_lan_port(self, port: int) -> bool:
        """Return True when the primary server already bound wildcard or a LAN IP on ``port``."""
        ifaces = discover_lan_interfaces()
        lan_ips = {i.ip for i in ifaces if _is_private_lan_ipv4(i.ip)}

        # 1. Inspect active asyncio Server sockets on the running event loop (if any)
        #    so SO_REUSEADDR wildcard binds (e.g. uvicorn --host 0.0.0.0) are detected
        #    accurately on Windows as well as POSIX.
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None:
            managed_ids = self._managed_socket_ids()
            server_cls = getattr(asyncio, "AbstractServer", asyncio.base_events.Server)
            for obj in gc.get_objects():
                if not issubclass(type(obj), server_cls):
                    continue
                get_loop = getattr(obj, "get_loop", None)
                try:
                    obj_loop = get_loop() if callable(get_loop) else getattr(obj, "_loop", None)
                except NotImplementedError:
                    obj_loop = getattr(obj, "_loop", None)
                if obj_loop is not running_loop:
                    continue
                for sock in getattr(obj, "sockets", None) or ():
                    if id(sock) in managed_ids:
                        continue
                    try:
                        addr = sock.getsockname()
                    except OSError:
                        continue
                    if not addr or len(addr) < 2 or addr[1] != port:
                        continue
                    bound_host = addr[0]
                    if bound_host in {"0.0.0.0", "::", "::ffff:0.0.0.0"}:
                        return True
                    if bound_host in lan_ips or _is_private_lan_ipv4(bound_host):
                        return True

        # 2. Probe non-loopback LAN IPv4 bindability (never probe 0.0.0.0, which
        #    collides with 127.0.0.1 on POSIX).
        for ip in sorted(lan_ips):
            if ip in self._listeners and not self._listeners[ip].task.done():
                continue
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                probe.bind((ip, port))
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if exc.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", 10048)) or winerr in (10048, 10013):
                    return True
            finally:
                probe.close()
        return False

    def note_request_server(self, server_tuple: tuple[str, int] | None) -> bool:
        """Fallback runtime host/port discovery when uvicorn was started manually.

        Returns True when ``_runtime_port`` was newly discovered from a real listener.
        """
        if not server_tuple or len(server_tuple) < 2:
            return False
        host, port = server_tuple[0], server_tuple[1]
        if not isinstance(host, str) or not host or not isinstance(port, int) or not (1 <= port <= 65535):
            return False
        if host == "testserver":
            return False

        newly_discovered = False
        if self._runtime_host is None:
            self._runtime_host = host
        if self._runtime_port is None:
            self._runtime_port = port
            newly_discovered = True

        if newly_discovered and not self.startup_forced:
            if self._primary_owns_lan_port(port):
                self._runtime_host = "0.0.0.0"
        return newly_discovered

    async def ensure_runtime_synced(
        self, server_tuple: tuple[str, int] | None, app: Any = None
    ) -> None:
        """Discover runtime server host/port and reconcile LAN listeners/mDNS if needed."""
        if auth.test_mode_enabled():
            return
        async with self._lock:
            if self._app is None and app is not None:
                self._app = app
            newly_discovered = self.note_request_server(server_tuple)
            if self._runtime_port is None and not self.startup_forced:
                return
            if not (is_enabled() or self.startup_forced):
                return
            needs_sync = newly_discovered or not self.is_listening_on_lan()
            if not needs_sync and self.startup_forced and not self._mdns.running:
                needs_sync = True
            if not needs_sync:
                return
            await self._sync_listeners_locked()
            self._ensure_reconcile_loop()

    @property
    def startup_forced(self) -> bool:
        """True when the primary uvicorn process itself is bound to all interfaces (0.0.0.0 / ::)."""
        return (self._runtime_host or "") in {"0.0.0.0", "::"}

    @property
    def port(self) -> int:
        return self._runtime_port or 8010

    def _can_manage_listeners(self) -> bool:
        return self._app is not None and self._runtime_port is not None and not self.startup_forced

    async def startup(self, app: Any) -> None:
        self._app = app
        self._read_env_runtime()
        if auth.test_mode_enabled():
            return
        async with self._lock:
            if self.startup_forced:
                ifaces = discover_lan_interfaces()
                if ifaces:
                    await self._mdns.start([i.ip for i in ifaces])
                self._ensure_reconcile_loop()
            elif is_enabled():
                await self._sync_listeners_locked()
                self._ensure_reconcile_loop()

    async def shutdown(self) -> None:
        if self._deferred_stop_task is not None:
            self._deferred_stop_task.cancel()
            self._deferred_stop_task = None
        await self._stop_reconcile_loop()
        async with self._lock:
            await self._stop_all_locked()

    def _ensure_reconcile_loop(self) -> None:
        if self._reconcile_task is None or self._reconcile_task.done():
            self._reconcile_task = asyncio.create_task(self._reconcile_loop(), name="lan-reconcile")

    async def _stop_reconcile_loop(self) -> None:
        task, self._reconcile_task = self._reconcile_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _reconcile_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(RECONCILE_INTERVAL_S)
                if auth.test_mode_enabled():
                    return
                async with self._lock:
                    if self.startup_forced:
                        ifaces = discover_lan_interfaces()
                        if ifaces:
                            await self._mdns.start([i.ip for i in ifaces])
                        else:
                            await self._mdns.stop()
                    elif is_enabled():
                        await self._sync_listeners_locked()
                    else:
                        return
        except asyncio.CancelledError:
            return

    def _bind_tcp_socket(self, ip: str, port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # On Windows, avoid SO_REUSEADDR (allows port hijacking);
            # SO_EXCLUSIVEADDRUSE protects the bound LAN socket.
            if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((ip, port))
            sock.listen(2048)
            sock.setblocking(False)
            return sock
        except OSError:
            sock.close()
            raise

    async def _start_one_locked(self, ip: str, port: int) -> bool:
        if ip in self._listeners and not self._listeners[ip].task.done():
            return True
        if ip in self._listeners:
            await self._stop_one_locked(ip)
        try:
            sock = self._bind_tcp_socket(ip, port)
        except OSError as exc:
            _log.warning("Could not bind LAN listener on %s:%s: %s", ip, port, exc)
            self._last_error = str(exc)
            return False

        config = uvicorn.Config(
            self._app,
            host=ip,
            port=port,
            lifespan="off",
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        server.install_signal_handlers = lambda: None  # keep main uvicorn's handlers
        task = asyncio.create_task(server.serve(sockets=[sock]), name=f"lan-http-{ip}:{port}")
        self._listeners[ip] = _ManagedListener(ip=ip, port=port, server=server, sock=sock, task=task)
        _log.info("LAN listener started on http://%s:%s", ip, port)
        return True

    async def _stop_one_locked(self, ip: str) -> None:
        entry = self._listeners.pop(ip, None)
        if entry is None:
            return
        entry.server.should_exit = True
        try:
            await asyncio.wait_for(entry.task, timeout=3.0)
        except asyncio.TimeoutError:
            entry.server.force_exit = True
            entry.task.cancel()
            try:
                await entry.task
            except (asyncio.CancelledError, Exception):
                pass
        except Exception:
            pass
        try:
            entry.sock.close()
        except OSError:
            pass
        _log.info("LAN listener stopped on %s:%s", entry.ip, entry.port)

    async def _stop_all_locked(self) -> None:
        await self._mdns.stop()
        for ip in list(self._listeners):
            await self._stop_one_locked(ip)
        self._last_error = None

    async def _sync_listeners_locked(self) -> list[LanInterface]:
        self._last_error = None
        ifaces = discover_lan_interfaces()
        target_ips = [i.ip for i in ifaces]

        if not self._can_manage_listeners():
            if self.startup_forced and target_ips:
                await self._mdns.start(target_ips)
            return ifaces

        port = self._runtime_port
        # Stop listeners whose IP disappeared or whose port changed
        for ip in list(self._listeners):
            if ip not in target_ips or self._listeners[ip].port != port or self._listeners[ip].task.done():
                await self._stop_one_locked(ip)

        bound_ips: list[str] = []
        for ip in target_ips:
            if await self._start_one_locked(ip, port):
                bound_ips.append(ip)

        if bound_ips:
            self._last_error = None
            await self._mdns.start(bound_ips)
        else:
            await self._mdns.stop()
        return ifaces

    async def set_enabled(self, enabled: bool, defer_stop: bool = False) -> dict:
        """Persist preference and immediately start/stop LAN listeners."""
        if auth.test_mode_enabled():
            raise PermissionError("LAN access is disabled in test mode")

        if self._deferred_stop_task is not None:
            self._deferred_stop_task.cancel()
            self._deferred_stop_task = None

        set_enabled_setting(enabled)

        if enabled:
            async with self._lock:
                await self._sync_listeners_locked()
            self._ensure_reconcile_loop()
        else:
            if not self.startup_forced:
                if defer_stop:
                    # Allow the HTTP response to flush back to the LAN client first.
                    async def _delayed_stop():
                        await asyncio.sleep(0.25)
                        await self._stop_reconcile_loop()
                        async with self._lock:
                            if not is_enabled() and not self.startup_forced:
                                await self._stop_all_locked()

                    self._deferred_stop_task = asyncio.create_task(_delayed_stop(), name="lan-deferred-stop")
                else:
                    await self._stop_reconcile_loop()
                    async with self._lock:
                        await self._stop_all_locked()

        return self.status_payload(via_lan=defer_stop, include_qr=True)

    async def refresh(self, via_lan: bool = False) -> dict:
        """Re-scan network adapters and reconcile active LAN listeners + mDNS."""
        if not auth.test_mode_enabled():
            async with self._lock:
                if is_enabled() or self.startup_forced:
                    await self._sync_listeners_locked()
        return self.status_payload(via_lan=via_lan, include_qr=True)

    def is_listening_on_lan(self) -> bool:
        if auth.test_mode_enabled():
            return False
        if self.startup_forced:
            return True
        return any(not entry.task.done() for entry in self._listeners.values())

    def status_payload(self, via_lan: bool = False, include_qr: bool = True) -> dict:
        test_mode = auth.test_mode_enabled()
        enabled = False if test_mode else is_enabled()
        active = False if test_mode else self.is_listening_on_lan()
        port = self.port
        ifaces = [] if test_mode else discover_lan_interfaces()

        listening_ips = (
            {i.ip for i in ifaces} if self.startup_forced
            else {ip for ip, e in self._listeners.items() if not e.task.done()}
        )

        addresses = []
        for iface in ifaces:
            url = f"http://{iface.ip}:{port}"
            addresses.append({
                "ip": iface.ip,
                "name": iface.name,
                "kind": iface.kind,
                "has_gateway": iface.has_gateway,
                "url": url,
                "listening": iface.ip in listening_ips,
                "qr_svg": make_qr_svg(url) if (include_qr and active) else None,
            })

        mdns_active = bool(active and self._mdns.running and addresses)
        mdns_url = f"http://{self._mdns.fqdn}:{port}" if mdns_active else None
        hostname_mdns = local_hostname_mdns()
        hostname_url = f"http://{hostname_mdns}:{port}" if (hostname_mdns and hostname_mdns != self._mdns.fqdn) else None

        urls = []
        if active and addresses:
            if mdns_url:
                urls.append({
                    "id": "mdns",
                    "kind": "mdns",
                    "label": f"{self._mdns.fqdn}",
                    "url": mdns_url,
                    "recommended": True,
                    "qr_svg": make_qr_svg(mdns_url) if include_qr else None,
                })
            elif hostname_url:
                urls.append({
                    "id": "hostname",
                    "kind": "hostname",
                    "label": hostname_mdns,
                    "url": hostname_url,
                    "recommended": True,
                    "qr_svg": make_qr_svg(hostname_url) if include_qr else None,
                })

            for addr in addresses:
                if not addr["listening"] and not self.startup_forced:
                    continue
                urls.append({
                    "id": f"ip:{addr['ip']}",
                    "kind": "ip",
                    "label": addr["name"],
                    "ip": addr["ip"],
                    "adapter_kind": addr["kind"],
                    "url": addr["url"],
                    "recommended": len(urls) == 0,
                    "qr_svg": addr["qr_svg"],
                })

        primary_url = urls[0]["url"] if urls else None

        return {
            "enabled": enabled,
            "active": active,
            "startup_forced": self.startup_forced,
            "test_mode": test_mode,
            "via_lan": via_lan,
            "port": port,
            "mdns_active": mdns_active,
            "mdns_host": self._mdns.fqdn,
            "mdns_url": mdns_url,
            "hostname_url": hostname_url,
            "primary_url": primary_url,
            "addresses": addresses,
            "urls": urls,
            "error": self._last_error if (enabled and not active) else None,
        }


manager = LanAccessManager()
