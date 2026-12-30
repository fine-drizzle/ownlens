"""Targeted unit regression tests for the 30 bugs verified in the full bug hunt.

Does not spawn TestClient (avoids loopback socketpair hangs in restricted sandboxes)
and runs purely against isolated tmp_path SQLite DBs + monkeypatches.
"""
from __future__ import annotations

import contextlib
import io
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import app.minor_guard as _minor_guard_mod

_REAL_FACE_CHILD_PROBABILITY = _minor_guard_mod.face_child_probability


def _run_coro(coro):
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("unexpected suspension in synchronous unit test coroutine")


# ---------------------------------------------------------------------------
# C2: minor_guard bypasses (+id path regex, bookmarks/export, replay_lists,
#     pose_analyze/clothing_debug, invalidate_video_cache clearing snapshots)
# ---------------------------------------------------------------------------

def test_c2_minor_guard_bypasses_and_snapshot_invalidation(app_db, tmp_path):
    from fastapi import HTTPException
    import app.main as main
    import app.replay_lists as replay_lists
    import app.search as search
    import app.video_bookmarks as video_bookmarks

    d_id = app_db.execute("INSERT INTO directories(path, added_at) VALUES (?,?)", (str(tmp_path), app_db.now()))

    # Blocked video with bookmark & replay list
    vid = app_db.execute(
        "INSERT INTO videos(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,1)",
        (str(tmp_path / "blocked.mp4"), d_id, 100, 1.0),
    )
    app_db.execute(
        "INSERT INTO minor_video_blocks(video_id, size, mtime, score, model, blocked_at, allowed) "
        "VALUES (?,?,?,?,?,?,0)",
        (vid, 100, 1.0, 0.99, "age-v2", app_db.now()),
    )
    bm_id = app_db.execute(
        "INSERT INTO video_bookmarks(video_id, ts_ms, label, source_signature, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?)",
        (vid, 1000, "secret", "100:1.0", app_db.now(), app_db.now()),
    )
    rl_id = app_db.execute(
        "INSERT INTO replay_lists(name, created_at, updated_at) VALUES (?,?,?)",
        ("list1", app_db.now(), app_db.now()),
    )
    app_db.execute("INSERT INTO replay_list_items(list_id, bookmark_id, position) VALUES (?,?,0)", (rl_id, bm_id))

    # 1. Middleware _hide_blocked_videos blocks +<id> as well as <id>
    async def ok_call_next(_req):
        return main.JSONResponse({"ok": True})

    for test_path in (f"/api/video-file/{vid}", f"/api/video-file/+{vid}", f"/api/videos/+{vid}/bookmarks"):
        req = SimpleNamespace(url=SimpleNamespace(path=test_path))
        resp = _run_coro(main._hide_blocked_videos(req, ok_call_next))
        assert resp.status_code == 404, f"expected 404 for {test_path}, got {resp.status_code}"

    # 2. video_bookmarks.list_all & export exclude minor-blocked videos
    assert video_bookmarks.list_all()["total"] == 0
    assert video_bookmarks.list_all(q="secret", content=True)["total"] == 0
    files, skipped = video_bookmarks.export([bm_id])
    assert files == [] and skipped == 1

    # 3. replay_lists.get excludes minor-blocked video bookmarks
    rl = replay_lists.get(rl_id)
    assert rl["bookmark_ids"] == []
    assert rl["items"] == []

    # 4. Blocked image endpoints (pose_analyze & clothing_debug) refuse blocked images
    img_file = tmp_path / "blocked.png"
    Image.new("RGB", (32, 32), (10, 20, 30)).save(img_file)
    img_id = app_db.execute(
        "INSERT INTO images(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,1)",
        (str(img_file), d_id, img_file.stat().st_size, 1.0),
    )
    app_db.execute(
        "INSERT INTO minor_blocks(image_id, size, mtime, score, model, blocked_at, allowed) "
        "VALUES (?,?,?,?,?,?,0)",
        (img_id, img_file.stat().st_size, 1.0, 0.99, "age-v2", app_db.now()),
    )
    with pytest.raises(HTTPException) as exc1:
        main.pose_analyze(img_id)
    assert exc1.value.status_code == 404
    with pytest.raises(HTTPException) as exc2:
        main.clothing_debug(img_id)
    assert exc2.value.status_code == 404

    # 5. invalidate_video_cache() clears pagination snapshots
    with search._snapshot_lock:
        search._snapshots["k"] = (time.monotonic(), {"items": []})
    search.invalidate_video_cache()
    with search._snapshot_lock:
        assert len(search._snapshots) == 0


# ---------------------------------------------------------------------------
# H1: minor_guard.release() race while face_child_probability is in flight
# ---------------------------------------------------------------------------

def test_h1_minor_guard_concurrent_release_safe(monkeypatch):
    import app.minor_guard as minor_guard

    entered = threading.Event()
    proceed = threading.Event()

    class Scalar:
        def __init__(self, v: float):
            self._v = float(v)

        def max(self):
            return self

        def item(self) -> float:
            return self._v

    class FakeLogits:
        def __getitem__(self, _idx):
            return Scalar(0.05)

    class FakeTorch:
        cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)

        @staticmethod
        def no_grad():
            return contextlib.nullcontext()

        @staticmethod
        def softmax(logits, dim=-1):
            return logits

    class SlowModel:
        def __call__(self, **_kw):
            entered.set()
            assert proceed.wait(timeout=3.0)
            return SimpleNamespace(logits=FakeLogits())

    class DummyProcessor:
        def __call__(self, images, return_tensors="pt"):
            return SimpleNamespace(to=lambda _dev: {"pixel_values": images})

    monkeypatch.setattr(minor_guard, "face_child_probability", _REAL_FACE_CHILD_PROBABILITY)
    monkeypatch.setattr(minor_guard, "_load", lambda progress_cb=None: dict(minor_guard._state))
    monkeypatch.setattr(minor_guard, "_state", {
        "detector": object(),
        "processor": DummyProcessor(),
        "model": SlowModel(),
        "device": "cpu",
        "torch": FakeTorch,
    })
    monkeypatch.setattr(minor_guard, "_in_flight", 0)
    monkeypatch.setattr(minor_guard, "_release_pending", False)
    monkeypatch.setattr(minor_guard, "detect_faces", lambda _rgb, _det: [(0.0, 0.0, 40.0, 40.0)])

    results = []
    errors = []

    def worker():
        try:
            results.append(minor_guard.face_child_probability(Image.new("RGB", (64, 64))))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(timeout=3.0), f"worker failed to enter model: {errors}"
    minor_guard.release()  # must defer clear while worker is in-flight
    assert len(minor_guard._state) > 0
    proceed.set()
    t.join(timeout=3.0)
    assert not errors
    assert len(results) == 1 and 0.0 <= results[0] <= 0.1
    assert minor_guard._state == {}  # now cleared once worker finished


# ---------------------------------------------------------------------------
# H2 & H7: downloads scheme validation and HTTP 416 .part recovery
# ---------------------------------------------------------------------------

def test_h2_and_h7_downloads_validation_and_416_recovery(app_db, tmp_path, monkeypatch):
    import app.downloads as downloads

    # H2: non-http/https schemes must be rejected by probe()
    with pytest.raises(ValueError):
        downloads.probe("file:///C:/Windows/win.ini")
    with pytest.raises(ValueError):
        downloads.probe("ftp://example.com/model")

    # H7: fetch() deletes oversized .part after HTTP 416 and succeeds on clean retry
    dest = tmp_path / "weights.bin"
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(b"stale-extra-bytes-longer-than-upstream")

    calls = []
    payload = b"fresh"

    class FakeResp:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)
            self.status = 200
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_urlopen(req, timeout=30):
        calls.append(dict(req.header_items()))
        if any(k.lower() == "range" for k in calls[-1]):
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
        return FakeResp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = downloads.fetch("https://example.com/weights.bin", dest, expected_bytes=len(payload), retries=1, sleep=lambda _s: None)
    assert out == dest and dest.read_bytes() == payload
    assert len(calls) == 2
    assert any(k.lower() == "range" for k in calls[0])
    assert not any(k.lower() == "range" for k in calls[1])


# ---------------------------------------------------------------------------
# H3: db.transaction() rolls back on BaseException
# ---------------------------------------------------------------------------

def test_h3_transaction_rolls_back_on_base_exception(app_db):
    class AbortBase(BaseException):
        pass

    with pytest.raises(AbortBase):
        with app_db.transaction():
            app_db.execute("INSERT INTO settings(key, value) VALUES ('k_base', 'v')")
            raise AbortBase()
    assert app_db.get_setting("k_base") is None
    # Next transaction on the same thread must not raise "cannot start a transaction within a transaction"
    with app_db.transaction():
        app_db.execute("INSERT INTO settings(key, value) VALUES ('k_base_ok', '1')")
    assert app_db.get_setting("k_base_ok") == "1"


# ---------------------------------------------------------------------------
# H5: chunked SQL IN queries (>1000 IDs)
# ---------------------------------------------------------------------------

def test_h5_chunked_sql_in_queries(app_db):
    import app.nudenet_index as nudenet_index
    import app.trash as trash

    big_ids = list(range(1, 1505))
    assert nudenet_index.kept_by_person(nudenet_index.SCOPE_IMAGE, big_ids) == {}
    assert trash._video_durations(big_ids) == {}


# ---------------------------------------------------------------------------
# H6, M2, M3, M13: range requests, settings ValueError, dirs/pick auth, session revocation
# ---------------------------------------------------------------------------

def test_h6_m2_m3_m13_api_fixes(app_db, tmp_path, monkeypatch):
    from fastapi import HTTPException
    import app.auth as auth
    import app.main as main

    # H6: suffix byte range bytes=-N (verify synchronously without anyio socketpair)
    f = tmp_path / "sample.bin"
    f.write_bytes(b"0123456789ABCDEF")
    captured = {}

    def fake_streaming(gen, status_code=200, media_type=None, headers=None):
        captured["body"] = b"".join(gen)
        return SimpleNamespace(status_code=status_code, media_type=media_type, headers=headers, body=captured["body"])

    monkeypatch.setattr(main, "StreamingResponse", fake_streaming)
    req = SimpleNamespace(headers={"range": "bytes=-4"})
    resp = main._serve_with_range(req, f, "application/octet-stream")
    assert resp.status_code == 206
    assert resp.headers["Content-Range"] == "bytes 12-15/16"
    assert resp.headers["Content-Length"] == "4"
    assert captured["body"] == b"CDEF"
    assert main._serve_with_range(SimpleNamespace(headers={"range": "bytes=-0"}), f, "application/octet-stream").status_code == 416

    # M2: invalid idle timeout returns 400 rather than unhandled 500
    with pytest.raises(HTTPException) as exc:
        main.update_settings(main.SettingsIn(idle_timeout_seconds=10))
    assert exc.value.status_code == 400

    # M3: /api/dirs/pick refuses non-loopback LAN clients
    with pytest.raises(HTTPException) as exc_lan:
        main.pick_dir(SimpleNamespace(client=SimpleNamespace(host="192.168.1.55")))
    assert exc_lan.value.status_code == 403

    # M13: auth.revoke_sessions invalidates old tokens
    auth.set_password("secret-pass")
    tok1 = auth._make_token()
    assert auth._token_valid(tok1) is True
    auth.revoke_sessions()
    assert auth._token_valid(tok1) is False
    tok2 = auth._make_token()
    assert auth._token_valid(tok2) is True


# ---------------------------------------------------------------------------
# M5: collections.list_collections() excludes missing=1 items
# ---------------------------------------------------------------------------

def test_m5_collections_count_excludes_missing(app_db, tmp_path):
    import app.collections as collections

    d_id = app_db.execute("INSERT INTO directories(path, added_at) VALUES (?,?)", (str(tmp_path), app_db.now()))
    col_id = app_db.execute("INSERT INTO collections(name, created_at) VALUES (?,?)", ("album", app_db.now()))
    i1 = app_db.execute("INSERT INTO images(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,0)", ("a.jpg", d_id, 1, 1.0))
    i2 = app_db.execute("INSERT INTO images(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,1)", ("b.jpg", d_id, 1, 1.0))
    v1 = app_db.execute("INSERT INTO videos(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,1)", ("c.mp4", d_id, 1, 1.0))
    app_db.execute("INSERT INTO collection_items(collection_id, image_id, added_at) VALUES (?,?,?)", (col_id, i1, app_db.now()))
    app_db.execute("INSERT INTO collection_items(collection_id, image_id, added_at) VALUES (?,?,?)", (col_id, i2, app_db.now()))
    app_db.execute("INSERT INTO collection_video_items(collection_id, video_id, added_at) VALUES (?,?,?)", (col_id, v1, app_db.now()))

    rows = collections.list_collections(manual_only=True)
    assert len(rows) == 1
    assert rows[0]["image_count"] == 1
    assert rows[0]["video_count"] == 0
    assert rows[0]["count"] == 1


# ---------------------------------------------------------------------------
# M14: video.probe swaps width/height when ffmpeg stderr reports +-90 rotation
# ---------------------------------------------------------------------------

def test_m14_video_probe_rotation_swap(monkeypatch):
    import subprocess
    import app.video as video

    stderr = (
        "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'portrait.mp4':\n"
        "  Duration: 00:00:10.50, start: 0.000000, bitrate: 1000 kb/s\n"
        "  Stream #0:0[0x1](und): Video: h264 (High), yuv420p, 1920x1080, 30 fps\n"
        "    Side data:\n"
        "      displaymatrix: rotation of -90.00 degrees\n"
        "  Stream #0:1[0x2](und): Audio: aac, 48000 Hz, stereo\n"
    )
    monkeypatch.setattr(video, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stderr=stderr, stdout=""))
    info = video.probe("portrait.mp4")
    assert info is not None
    assert info["width"] == 1080 and info["height"] == 1920


# ---------------------------------------------------------------------------
# M11: axis_map layered build ensures layer["anchor"] is always in tiles & info
# ---------------------------------------------------------------------------

def test_m11_axis_map_anchor_present_when_all_near_duplicate(monkeypatch):
    import app.axis_map as axis_map

    # Build synthetic library where all 12 items are identical / near-duplicate vectors
    n = 12
    base_vec = np.array([1.0] + [0.0] * 15, dtype=np.float32)
    dino = np.tile(base_vec, (n, 1))
    pct = {
        "warmth": np.linspace(0.0, 1.0, n),
        "brightness": np.linspace(0.0, 1.0, n),
        "exposure": np.linspace(0.0, 1.0, n),
        "facing": np.linspace(-1.0, 1.0, n),
        "shot": np.linspace(0.0, 1.0, n),
    }
    ids = [100 + i for i in range(n)]
    lib = axis_map._Library(ids, {i: r for r, i in enumerate(ids)}, dino, pct)
    monkeypatch.setattr(axis_map, "library", lambda: lib)
    monkeypatch.setattr(axis_map, "_maps", axis_map.OrderedDict())

    out = axis_map.build(ids[0], "light", 48, dedupe=0.98)
    for layer in out["layers"]:
        tile_ids = {t[0] for t in layer["tiles"]}
        assert layer["anchor"] in tile_ids
        assert str(layer["anchor"]) in out["info"]
