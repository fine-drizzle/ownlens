"""Targeted regression tests for Milestone 2 (API routers, Auth/LAN, and media serving)."""
from __future__ import annotations

import asyncio
import gc
import inspect
import io
import mimetypes
import socket
import threading
import time
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.auth as auth
import app.axis_map as axis_map
import app.db as db
import app.downloads as downloads
import app.jobs as jobs
import app.lan_access as lan_access
import app.main as main
import app.models as models
import app.routers.moments as moments_router
import app.uploads as uploads
import app.video_bookmarks as video_bookmarks
from app.routers._shared import attachment_header


def _make_png_bytes(color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# BUG-09: _lifespan joins axis-map-warm thread before releasing library_lock
# ---------------------------------------------------------------------------


def test_bug09_lifespan_joins_axis_warm_thread_before_lock_release(
    app_db, monkeypatch
):
    entered = threading.Event()
    proceed = threading.Event()
    events: list[str] = []

    class FakeLock:
        def __init__(self, _path):
            pass

        def acquire(self):
            events.append("acquire")

        def release(self):
            events.append("release")

    def fake_warm():
        entered.set()
        assert proceed.wait(timeout=3.0)
        events.append("warm_done")

    async def noop_async(*_a, **_kw):
        return None

    monkeypatch.setattr(main, "LibraryProcessLock", FakeLock)
    monkeypatch.setattr(auth, "test_mode_enabled", lambda: False)
    monkeypatch.setattr(downloads, "apply", lambda: None)
    monkeypatch.setattr(jobs, "bootstrap_handlers", lambda: None)
    monkeypatch.setattr(jobs, "ensure_worker_started", lambda: None)
    monkeypatch.setattr(jobs, "runner", lambda: SimpleNamespace(started=False))
    monkeypatch.setattr(models, "retire_removed_models", lambda: None)
    monkeypatch.setattr(models, "start_lifecycle_manager", lambda: None)
    monkeypatch.setattr(models, "stop_lifecycle_manager", lambda: True)
    monkeypatch.setattr(main.collection_recommender, "reconcile_all", lambda: None)
    monkeypatch.setattr(main.classifiers, "reconcile_gate_versions", lambda: None)
    monkeypatch.setattr(main.face, "status", lambda: {"enabled": False, "indexed": 0, "total": 0})
    monkeypatch.setattr(main.job_schedule, "start", lambda: None)
    monkeypatch.setattr(main.job_schedule, "stop", lambda: None)
    monkeypatch.setattr(main.regions, "rescore_coverage_from_nudenet", lambda: None)
    monkeypatch.setattr(main.pose, "ensure_orientation_rules", lambda: None)
    monkeypatch.setattr(main.trash_mod, "purge_expired", lambda: None)
    monkeypatch.setattr(lan_access.manager, "startup", noop_async)
    monkeypatch.setattr(lan_access.manager, "shutdown", noop_async)
    monkeypatch.setattr(axis_map, "warm", fake_warm)
    import app.moment_sync as moment_sync
    monkeypatch.setattr(moment_sync, "schedule_if_needed", lambda: None)

    async def run_lifespan():
        async with main._lifespan(main.app):
            assert entered.wait(timeout=3.0)
            # Release warm thread slightly after teardown starts so join() must wait.
            timer = threading.Timer(0.05, proceed.set)
            timer.start()

    asyncio.run(run_lifespan())
    assert events == ["acquire", "warm_done", "release"]


# ---------------------------------------------------------------------------
# BUG-12: register_mime_types and _IMAGE_MIME under polluted Windows registry
# ---------------------------------------------------------------------------


def test_bug12_register_mime_types_overrides_polluted_registry(app_db, api_client, tmp_path, monkeypatch):
    # Simulate polluted HKCR mappings inside mimetypes._db.types_map
    if not mimetypes.inited:
        mimetypes.init()
    db_obj = mimetypes._db
    orig_strict = dict(db_obj.types_map[True])
    orig_common = dict(db_obj.types_map[False])
    try:
        db_obj.types_map[True][".js"] = "text/plain"
        db_obj.types_map[True].pop(".webp", None)
        db_obj.types_map[True][".avif"] = "application/octet-stream"
        db_obj.types_map[True].pop(".jxl", None)

        main.register_mime_types()

        assert mimetypes.guess_type("app.js")[0] == "text/javascript"
        assert mimetypes.guess_type("photo.webp")[0] == "image/webp"
        assert mimetypes.guess_type("photo.avif")[0] == "image/avif"
        assert mimetypes.guess_type("photo.jxl")[0] == "image/jxl"

        r_js = api_client.get("/app.js")
        assert r_js.status_code == 200
        assert r_js.headers["content-type"].startswith("text/javascript")

        # Simulate HKCR still poisoned for FileResponse guess_type fallback while
        # /api/file/{id} uses explicit _IMAGE_MIME table.
        db_obj.types_map[True][".webp"] = "application/octet-stream"
        db_obj.types_map[True][".avif"] = "application/octet-stream"
        for ext, expected_mime in ((".webp", "image/webp"), (".avif", "image/avif")):
            p = tmp_path / f"sample{ext}"
            p.write_bytes(_make_png_bytes())
            img_id = app_db.execute(
                "INSERT INTO images(path, missing) VALUES (?,0)", (str(p),)
            )
            r = api_client.get(f"/api/file/{img_id}")
            assert r.status_code == 200
            assert r.headers["content-type"].startswith(expected_mime)
    finally:
        db_obj.types_map[True].clear()
        db_obj.types_map[True].update(orig_strict)
        db_obj.types_map[False].clear()
        db_obj.types_map[False].update(orig_common)
        main.register_mime_types()


# ---------------------------------------------------------------------------
# BUG-13: Auth setup < 4 chars -> HTTP 400 localized; login 401 localized
# ---------------------------------------------------------------------------


def test_bug13_auth_setup_short_password_and_login_localized_detail(app_db):
    client = TestClient(main.app)

    bad_setup = client.post("/api/auth/setup", json={"password": "123"})
    assert bad_setup.status_code == 400
    assert bad_setup.json()["detail"] == "密碼至少需要 4 個字元。"

    ok_setup = client.post("/api/auth/setup", json={"password": "valid-pass"})
    assert ok_setup.status_code == 200

    bad_login = client.post("/api/auth/login", json={"password": "wrong"})
    assert bad_login.status_code == 401
    assert bad_login.json()["detail"] == "密碼錯誤。"


# ---------------------------------------------------------------------------
# BUG-15: POST /api/uploads/file forwards use_builtin query param
# ---------------------------------------------------------------------------


def test_bug15_upload_router_forwards_use_builtin(api_client, app_db, tmp_path, monkeypatch):
    seen_calls: list[tuple[int | None, bool]] = []
    target_dir = tmp_path / "builtin_target"
    target_dir.mkdir()
    dir_id = app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(target_dir.resolve()), app_db.now()),
    )

    def spy_resolve(directory_id=None, *, use_builtin=False):
        seen_calls.append((directory_id, use_builtin))
        return dir_id, target_dir.resolve()

    monkeypatch.setattr(uploads, "resolve_target_directory", spy_resolve)

    raw = _make_png_bytes()
    r_true = api_client.post(
        "/api/uploads/file",
        params={"filename": "a.png", "use_builtin": "true", "organize_by_date": "false"},
        content=raw,
    )
    assert r_true.status_code == 200, r_true.text
    r_false = api_client.post(
        "/api/uploads/file",
        params={"filename": "b.png", "organize_by_date": "false"},
        content=raw,
    )
    assert r_false.status_code == 200, r_false.text
    assert seen_calls == [(None, True), (None, False)]


def test_bug15_upload_builtin_end_to_end_when_backend_ready(api_client, app_db, tmp_path):
    if "use_builtin" not in inspect.signature(uploads.resolve_target_directory).parameters:
        pytest.skip("M1 uploads.resolve_target_directory(use_builtin=...) not merged yet")

    custom_dir = tmp_path / "custom_uploads"
    custom_dir.mkdir()
    custom_id = app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(custom_dir.resolve()), app_db.now()),
    )
    api_client.put("/api/uploads/config", json={"directory_id": custom_id, "organize_by_date": False})

    r = api_client.post(
        "/api/uploads/file",
        params={"filename": "builtin.png", "use_builtin": "true", "organize_by_date": "false"},
        content=_make_png_bytes(),
    )
    assert r.status_code == 200, r.text
    saved = Path(r.json()["path"])
    assert saved.parent == app_db.UPLOAD_DIR.resolve()


# ---------------------------------------------------------------------------
# BUG-18: parse_ids() ValueError -> HTTP 400 library_invalid
# ---------------------------------------------------------------------------


def test_bug18_malformed_csv_ids_return_400_library_invalid(api_client):
    for param in ("require", "any_of", "exclude", "dirs", "collections", "persons"):
        r = api_client.get("/api/search", params={param: "abc"})
        assert r.status_code == 400, f"{param}: {r.status_code} {r.text}"
        assert r.json()["detail"]["code"] == "library_invalid"

    r_img = api_client.post(
        "/api/search/by-image",
        params={"library": "require=abc"},
        content=_make_png_bytes(),
        headers={"Content-Type": "image/png"},
    )
    assert r_img.status_code == 400
    assert r_img.json()["detail"]["code"] == "library_invalid"


# ---------------------------------------------------------------------------
# BUG-19: Manual uvicorn launch without LIS_SERVER_* & async LAN sync
# ---------------------------------------------------------------------------


def test_bug19_ensure_runtime_synced_loopback_vs_wildcard(app_db, monkeypatch):
    monkeypatch.delenv("LIS_SERVER_HOST", raising=False)
    monkeypatch.delenv("LIS_SERVER_PORT", raising=False)
    lan_access.set_enabled_setting(True)

    # (a) Only 127.0.0.1:port is bound while LAN IP (mocked to 127.0.0.1 on a
    # separate free port? Wait: if 127.0.0.1:port is already bound, mocking
    # discover_lan_interfaces -> 127.0.0.1 would collide! Instead bind 127.0.0.1
    # on port_a and probe a bindable loopback/LAN IP, OR bind a dummy socket on
    # 127.0.0.1:port_a while LAN IP 127.0.0.2 is bindable!)
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    # Bind 127.0.0.1:port as the simulated primary loopback server
    primary_loopback = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    primary_loopback.bind(("127.0.0.1", port))
    primary_loopback.listen(1)

    mgr = lan_access.LanAccessManager()
    mgr._app = main.app
    monkeypatch.setattr(
        lan_access,
        "discover_lan_interfaces",
        lambda: [lan_access.LanInterface("127.0.0.2", "Test LAN", "", "wifi", True, False)],
    )
    # Treat 127.0.0.2 as a bindable private IPv4 for this test
    orig_is_priv = lan_access._is_private_lan_ipv4
    monkeypatch.setattr(
        lan_access,
        "_is_private_lan_ipv4",
        lambda ip: True if ip == "127.0.0.2" else orig_is_priv(ip),
    )

    try:
        async def run_a():
            await mgr.ensure_runtime_synced(("192.168.1.50", port))
            assert mgr.startup_forced is False
            payload = mgr.status_payload()
            assert payload["port"] == port
            assert payload["active"] is True
            await mgr.shutdown()

        asyncio.run(run_a())
    finally:
        primary_loopback.close()

    # (b) When LAN IP:port (or 0.0.0.0:port) is already bound -> startup_forced=True, no OSError
    probe2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe2.bind(("127.0.0.2", 0))
    port2 = probe2.getsockname()[1]
    probe2.close()

    bound_lan = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    bound_lan.bind(("127.0.0.2", port2))
    bound_lan.listen(1)

    mgr2 = lan_access.LanAccessManager()
    mgr2._app = main.app
    try:
        async def run_b():
            await mgr2.ensure_runtime_synced(("192.168.1.50", port2))
            assert mgr2.startup_forced is True
            payload = mgr2.status_payload()
            assert payload["port"] == port2
            assert payload["active"] is True
            await mgr2.shutdown()

        asyncio.run(run_b())
    finally:
        bound_lan.close()

    # (b2) Real asyncio.Server bound to 0.0.0.0:port (uvicorn --host 0.0.0.0 with SO_REUSEADDR)
    mgr3 = lan_access.LanAccessManager()
    mgr3._app = main.app

    async def run_b2():
        srv = await asyncio.start_server(lambda _r, _w: None, "0.0.0.0", 0)
        try:
            wildcard_port = srv.sockets[0].getsockname()[1]
            await mgr3.ensure_runtime_synced(("127.0.0.1", wildcard_port))
            assert mgr3.startup_forced is True
            payload = mgr3.status_payload()
            assert payload["port"] == wildcard_port
            assert payload["active"] is True
        finally:
            await mgr3.shutdown()
            srv.close()
            await srv.wait_closed()

    asyncio.run(run_b2())


def test_bug19_lan_status_reconciles_and_first_request_hook(app_db, api_client, monkeypatch):
    import httpx

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    free_port = probe.getsockname()[1]
    probe.close()

    mgr = lan_access.LanAccessManager()
    mgr._app = main.app
    mgr._runtime_host = "127.0.0.1"
    mgr._runtime_port = free_port
    monkeypatch.setattr(lan_access, "manager", mgr)
    monkeypatch.setattr(
        lan_access,
        "discover_lan_interfaces",
        lambda: [lan_access.LanInterface("127.0.0.1", "Loopback", "", "wifi", True, False)],
    )
    lan_access.set_enabled_setting(True)

    async def exercise_status():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            cookies=api_client.cookies,
        ) as client:
            try:
                res = await client.get("/api/lan/status")
                assert res.status_code == 200
                body = res.json()
                assert body["enabled"] is True
                assert body["active"] is True
                assert body["port"] == free_port
            finally:
                await mgr.shutdown()

    asyncio.run(exercise_status())

    # First-request hook in main.py triggers ensure_runtime_synced when _runtime_port is None
    mgr_hook = lan_access.LanAccessManager()
    synced_calls: list[tuple[str, int] | None] = []

    async def fake_sync(server_tuple, app=None):
        synced_calls.append(server_tuple)
        mgr_hook._runtime_port = 18099

    monkeypatch.setattr(mgr_hook, "ensure_runtime_synced", fake_sync)
    monkeypatch.setattr(lan_access, "manager", mgr_hook)

    r_home = api_client.get("/")
    assert r_home.status_code == 200
    assert len(synced_calls) == 1
    # Subsequent request does not re-trigger since _runtime_port is now set
    api_client.get("/")
    assert len(synced_calls) == 1


def test_bug19_primary_owns_lan_port_skips_dunder_class_descriptors(app_db, monkeypatch):
    """Scanning gc.get_objects() must not invoke __class__ descriptors (e.g. torch.distributed.reduce_op)."""
    monkeypatch.delenv("LIS_SERVER_HOST", raising=False)
    monkeypatch.delenv("LIS_SERVER_PORT", raising=False)
    lan_access.set_enabled_setting(True)

    # Also exercise real torch GC objects when torch is installed in the environment.
    try:
        import torch  # noqa: F401
    except ImportError:
        pass

    class _ClassWarningTrap:
        @property
        def __class__(self):
            warnings.warn("trap __class__ evaluated", FutureWarning, stacklevel=2)
            return object

    trap = _ClassWarningTrap()
    assert any(obj is trap for obj in gc.get_objects())

    # Mock discover_lan_interfaces to a bindable local IP so 127.0.0.1 vs 0.0.0.0 is unambiguous
    # even on machines with active LAN interfaces or firewalls.
    monkeypatch.setattr(
        lan_access,
        "discover_lan_interfaces",
        lambda: [lan_access.LanInterface("127.0.0.2", "Test LAN", "", "wifi", True, False)],
    )
    orig_is_priv = lan_access._is_private_lan_ipv4
    monkeypatch.setattr(
        lan_access,
        "_is_private_lan_ipv4",
        lambda ip: True if ip == "127.0.0.2" else orig_is_priv(ip),
    )

    async def exercise():
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)

            # 1. Wildcard 0.0.0.0 asyncio server -> detected as primary-owned without FutureWarning
            srv_wild = await asyncio.start_server(lambda _r, _w: None, "0.0.0.0", 0)
            mgr_wild = lan_access.LanAccessManager()
            mgr_wild._app = main.app
            try:
                wild_port = srv_wild.sockets[0].getsockname()[1]
                assert mgr_wild._primary_owns_lan_port(wild_port) is True
                await mgr_wild.ensure_runtime_synced(("127.0.0.1", wild_port))
                assert mgr_wild.startup_forced is True
                assert mgr_wild.status_payload()["active"] is True
            finally:
                await mgr_wild.shutdown()
                srv_wild.close()
                await srv_wild.wait_closed()

            # 2. Loopback-only 127.0.0.1 asyncio server -> NOT primary-owned, starts managed LAN listener
            srv_loop = await asyncio.start_server(lambda _r, _w: None, "127.0.0.1", 0)
            mgr_loop = lan_access.LanAccessManager()
            mgr_loop._app = main.app
            try:
                loop_port = srv_loop.sockets[0].getsockname()[1]
                assert mgr_loop._primary_owns_lan_port(loop_port) is False
                await mgr_loop.ensure_runtime_synced(("127.0.0.1", loop_port))
                assert mgr_loop.startup_forced is False
                payload = mgr_loop.status_payload()
                assert payload["port"] == loop_port
                assert payload["active"] is True
            finally:
                await mgr_loop.shutdown()
                srv_loop.close()
                await srv_loop.wait_closed()

    asyncio.run(exercise())
    assert trap is not None


# ---------------------------------------------------------------------------
# BUG-20: download=True on /api/file and /api/video-file + /api/media/download-zip
# ---------------------------------------------------------------------------


def test_bug20_file_and_video_download_disposition_and_zip(app_db, api_client, tmp_path):
    img1 = tmp_path / "sunset.png"
    img1.write_bytes(_make_png_bytes((255, 0, 0)))
    img2_dir = tmp_path / "sub"
    img2_dir.mkdir()
    img2 = img2_dir / "sunset.png"  # duplicate basename to test unique arcnames
    img2.write_bytes(_make_png_bytes((0, 255, 0)))
    img_blocked = tmp_path / "blocked.png"
    img_blocked.write_bytes(_make_png_bytes((0, 0, 255)))

    id1 = app_db.execute("INSERT INTO images(path, missing) VALUES (?,0)", (str(img1),))
    id2 = app_db.execute("INSERT INTO images(path, missing) VALUES (?,0)", (str(img2),))
    id_blk = app_db.execute("INSERT INTO images(path, missing) VALUES (?,0)", (str(img_blocked),))
    app_db.execute(
        "INSERT INTO minor_blocks(image_id, score, model, blocked_at, allowed) VALUES (?,?,?,?,0)",
        (id_blk, 0.99, "age-v2", app_db.now()),
    )

    vid_file = tmp_path / "clip.mp4"
    vid_file.write_bytes(b"0123456789abcdef")
    vid_blk_file = tmp_path / "blocked.mp4"
    vid_blk_file.write_bytes(b"secretvideo")
    vid_id = app_db.execute("INSERT INTO videos(path, missing) VALUES (?,0)", (str(vid_file),))
    vid_blk = app_db.execute("INSERT INTO videos(path, missing) VALUES (?,0)", (str(vid_blk_file),))
    app_db.execute(
        "INSERT INTO minor_video_blocks(video_id, score, model, blocked_at, allowed) VALUES (?,?,?,?,0)",
        (vid_blk, 0.99, "age-v2", app_db.now()),
    )

    # Inline vs download=1 on /api/file
    r_inline = api_client.get(f"/api/file/{id1}")
    assert r_inline.status_code == 200
    assert "attachment" not in (r_inline.headers.get("content-disposition") or "").lower()

    r_dl = api_client.get(f"/api/file/{id1}", params={"download": "1"})
    assert r_dl.status_code == 200
    assert r_dl.headers["content-disposition"].startswith("attachment;")
    assert "sunset.png" in r_dl.headers["content-disposition"]

    # All 3 branches of _serve_with_range on /api/video-file?download=1
    r_v_full = api_client.get(f"/api/video-file/{vid_id}", params={"download": "1"})
    assert r_v_full.status_code == 200
    assert r_v_full.headers["content-disposition"].startswith("attachment;")
    assert "clip.mp4" in r_v_full.headers["content-disposition"]

    import app.routers.videos as videos_router

    # Branch 2 of _serve_with_range (invalid Range fallback returns FileResponse with Content-Disposition)
    fake_req = SimpleNamespace(headers={"range": "items=0-5"})
    branch2_resp = videos_router._serve_with_range(
        fake_req, vid_file, "video/mp4", content_disposition=attachment_header("clip.mp4")
    )
    assert branch2_resp.headers["content-disposition"].startswith("attachment;")
    assert "clip.mp4" in branch2_resp.headers["content-disposition"]

    # Also verify multi-range (falls into Branch 2 FileResponse) over HTTP keeps Content-Disposition
    r_v_multi_rng = api_client.get(
        f"/api/video-file/{vid_id}",
        params={"download": "1"},
        headers={"Range": "bytes=0-1, 2-3"},
    )
    assert r_v_multi_rng.status_code in (200, 206)
    assert r_v_multi_rng.headers["content-disposition"].startswith("attachment;")

    r_v_206 = api_client.get(
        f"/api/video-file/{vid_id}",
        params={"download": "1"},
        headers={"Range": "bytes=0-3"},
    )
    assert r_v_206.status_code == 206
    assert r_v_206.content == b"0123"
    assert r_v_206.headers["content-disposition"].startswith("attachment;")
    assert "clip.mp4" in r_v_206.headers["content-disposition"]

    # POST /api/media/download-zip
    r_empty = api_client.post("/api/media/download-zip", json={"image_ids": [], "video_ids": []})
    assert r_empty.status_code == 400

    r_only_blocked = api_client.post(
        "/api/media/download-zip",
        json={"image_ids": [id_blk], "video_ids": [vid_blk]},
    )
    assert r_only_blocked.status_code == 404

    r_zip = api_client.post(
        "/api/media/download-zip",
        json={"image_ids": [id1, id2, id_blk], "video_ids": [vid_id, vid_blk]},
    )
    assert r_zip.status_code == 200
    assert r_zip.headers["content-type"].startswith("application/zip")
    assert r_zip.headers["content-disposition"].startswith("attachment;")
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        infos = zf.infolist()
        assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)
        names = [info.filename for info in infos]
        assert names == ["sunset.png", "sunset (2).png", "clip.mp4"]
        assert zf.read("sunset.png") == img1.read_bytes()
        assert zf.read("sunset (2).png") == img2.read_bytes()
        assert zf.read("clip.mp4") == vid_file.read_bytes()


# ---------------------------------------------------------------------------
# BUG-22: Sanitize Content-Disposition for moments (stem, label, _attachment)
# ---------------------------------------------------------------------------


def test_bug22_moment_filename_and_attachment_sanitization(app_db, api_client, tmp_path, monkeypatch):
    bad_stem = 'a";\r\n\\b\x7f'
    bad_label = 'lbl";\r\n\\/\x00\x1f\x7f'
    frame_name = video_bookmarks._frame_name(f"/tmp/{bad_stem}.mp4", 1234, bad_label)
    for forbidden in ('"', ";", "\\", "/", "\r", "\n", "\x00", "\x1f", "\x7f"):
        assert forbidden not in frame_name
    assert "00m01s234" in frame_name

    # Pure unsafe stem falls back to "moment"
    fallback_name = video_bookmarks._frame_name('/tmp/";\\\r\n.mp4', 0, "")
    assert fallback_name == "moment 00m00s000.jpg"

    header = moments_router._attachment(f'{bad_stem} 00m01s234.jpg')
    assert header.startswith('attachment; filename="')
    # Everything after 'attachment; filename="' must not inject extra header chars
    assert "\r" not in header and "\n" not in header and "\x7f" not in header
    assert header.count('"') == 2
    assert header.count(";") == 2
    assert "\\" not in header and "/" not in header

    assert attachment_header('\r\n\";\\/').startswith('attachment; filename="download"')

    # End-to-end /api/videos/{vid}/moment-frame/{ts_ms} with unsafe stem stored in DB
    real_vid = tmp_path / "safe_disk.mp4"
    real_vid.write_bytes(b"video-bytes")
    stat = real_vid.stat()
    vid = app_db.execute(
        "INSERT INTO videos(path, size, mtime, duration, missing) VALUES (?,?,?,?,0)",
        (str(real_vid), stat.st_size, stat.st_mtime, 10.0),
    )
    monkeypatch.setattr(video_bookmarks, "_extract_jpeg", lambda *_a, **_kw: b"\xff\xd8jpeg")
    # Inject a crafted stem into moment_frame's path lookup via DB update after/during call
    monkeypatch.setattr(
        video_bookmarks,
        "_keeps_at",
        lambda _vid, _ts: [],
    )
    orig_video = video_bookmarks._video

    def crafted_video(video_id):
        row = dict(orig_video(video_id))
        row["path"] = str(tmp_path / 'bad";\r\nname.mp4')
        return row

    monkeypatch.setattr(video_bookmarks, "_video", crafted_video)
    monkeypatch.setattr(
        video_bookmarks,
        "_moment_source",
        lambda video_id, ts_ms: (crafted_video(video_id), "sig", ts_ms / 1000.0),
    )

    resp = api_client.get(f"/api/videos/{vid}/moment-frame/1000")
    assert resp.status_code == 200
    disp = resp.headers["content-disposition"]
    assert disp.startswith('attachment; filename="')
    assert "\r" not in disp and "\n" not in disp
    assert disp.count('"') == 2
    assert disp.count(";") == 2
