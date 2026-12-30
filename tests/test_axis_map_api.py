"""app/axis_map.py build()/start() and the two /api/axis-map routes.

The heavy part (`_build_library`: DINO matrix, thumbnails, poses, NudeNet) is replaced by
a hand-made `_Library` with synthetic data, so these tests exercise only the layout
logic. The real data/ directory is never touched.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest

from app import axis_map, media_views

N = 300
DIM = 32
ID0 = 1000                      # image id = ID0 + row, so ids are never equal to rows
KEYS = ("warmth", "brightness", "exposure", "facing", "shot")

# Rows with NaN data. Test centres are chosen from rows that are NaN for none of them.
NAN_EXPOSURE = lambda r: r % 7 == 3
NAN_FACING = lambda r: r % 11 == 4
NAN_SHOT = lambda r: r % 13 == 6
GOOD_ROWS = [5, 100, 250]


def rid(row: int) -> int:
    return ID0 + row


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def make_lib(seed: int = 7, n: int = N, with_nan: bool = True) -> axis_map._Library:
    rng = np.random.default_rng(seed)
    dino = _unit(rng.normal(size=(n, DIM)))
    pct = {}
    for k in KEYS:
        raw = rng.normal(size=n)
        if with_nan:
            nan = {"exposure": NAN_EXPOSURE, "facing": NAN_FACING, "shot": NAN_SHOT}.get(k)
            if nan:
                raw[[r for r in range(n) if nan(r)]] = np.nan
        pct[k] = axis_map.percentiles(raw)
    ids = [rid(r) for r in range(n)]
    return axis_map._Library(ids, {i: r for r, i in enumerate(ids)}, dino, pct)


@pytest.fixture
def lib(monkeypatch):
    """The synthetic library, installed in place of the real one, with a clean cache."""
    library = make_lib()
    install(monkeypatch, library)
    return library


def install(monkeypatch, library: axis_map._Library) -> None:
    monkeypatch.setattr(axis_map, "library", lambda: library)
    monkeypatch.setattr(axis_map, "_lib_key", None)
    monkeypatch.setattr(axis_map, "_maps", OrderedDict())


def tiles_of(out: dict) -> list[list]:
    return [t for layer in out["layers"] for t in layer["tiles"]]


# ---------------------------------------------------------------------------
# 1. light map structure
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row", GOOD_ROWS)
def test_light_map_structure(lib, row):
    center = rid(row)
    out = axis_map.build(center, "light", 100)

    assert "unavailable" not in out
    assert out["layered"] is True
    assert out["map"] == "light" and out["center"] == center
    assert out["layers_n"] == axis_map.LAYERS == 5
    assert len(out["layers"]) == 5

    levels = np.linspace(0, 1, 5)
    assert out["home"] == int(np.argmin(np.abs(levels - lib.pct["exposure"][row])))
    for i, layer in enumerate(out["layers"]):
        assert layer["level"] == pytest.approx(i / (axis_map.LAYERS - 1), abs=1e-3)

    cap = out["cap"]
    assert cap == axis_map.quadrant_cap(100, axis_map.CAP)
    for layer in out["layers"]:
        tiles = layer["tiles"]
        assert tiles[0] == [center, 0, 0]
        positions = [(t[1], t[2]) for t in tiles]
        assert len(set(positions)) == len(positions), "two tiles share a cell"
        ids = [t[0] for t in tiles]
        assert len(set(ids)) == len(ids), "duplicate id within a layer"
        assert len(tiles) <= 100 + 1
        assert sum(layer["fill"]) == len(tiles) - 1
        assert len(layer["fill"]) == 4
        assert all(f <= cap for f in layer["fill"])
        assert all(a >= f for a, f in zip(layer["available"], layer["fill"]))
        # nothing without a measured exposure is ever shown
        for t in tiles[1:]:
            assert not np.isnan(lib.pct["exposure"][lib.row_of[t[0]]])


def test_light_map_center_pct_and_ranges(lib):
    out = axis_map.build(rid(100), "light", 100)
    assert out["center_pct"]["x"] == pytest.approx(lib.pct["warmth"][100], abs=1e-3)
    assert out["center_pct"]["y"] == pytest.approx(lib.pct["brightness"][100], abs=1e-3)
    assert out["center_pct"]["layer"] == pytest.approx(lib.pct["exposure"][100], abs=1e-3)
    for layer in out["layers"]:
        lo, hi = layer["range"]
        assert 0 <= lo <= hi <= 1


# ---------------------------------------------------------------------------
# 2. off-home layers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row", GOOD_ROWS)
def test_off_home_layer_anchor_is_shown_and_histo_is_sane(lib, row):
    center = rid(row)
    out = axis_map.build(center, "light", 100)
    for i, layer in enumerate(out["layers"]):
        if i == out["home"]:
            assert layer["anchor"] == center
            continue
        assert layer["anchor"] != center
        assert layer["anchor"] in [t[0] for t in layer["tiles"]]
    histo = out["histo"]
    assert len(histo) == 5
    assert all(isinstance(h, int) for h in histo)
    assert all(0 <= h <= axis_map.HISTO_TOP == 200 for h in histo)


def test_off_home_anchor_sits_next_to_the_centre(lib):
    """The anchor has the top score, so it is placed close to the centre cell (the
    assignment and the pull toward the neighbouring layer can nudge it a few cells)."""
    out = axis_map.build(rid(100), "light", 100)
    for i, layer in enumerate(out["layers"]):
        if i == out["home"]:
            continue
        tile = next(t for t in layer["tiles"] if t[0] == layer["anchor"])
        assert max(abs(tile[1]), abs(tile[2])) <= 4


# ---------------------------------------------------------------------------
# 3. facing map
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row", GOOD_ROWS)
def test_facing_map_is_one_flat_layer(lib, row):
    center = rid(row)
    out = axis_map.build(center, "facing", 100)
    assert "unavailable" not in out
    assert out["layered"] is False
    assert out["layers_n"] == 1
    assert out["home"] == 0
    assert "histo" not in out
    assert len(out["layers"]) == 1
    layer = out["layers"][0]
    assert layer["anchor"] == center
    assert layer["tiles"][0] == [center, 0, 0]
    assert sum(layer["fill"]) == len(layer["tiles"]) - 1
    assert len(layer["tiles"]) <= 101
    positions = [(t[1], t[2]) for t in layer["tiles"]]
    assert len(set(positions)) == len(positions)
    assert all(f <= out["cap"] for f in layer["fill"])
    assert set(out["center_pct"]) == {"x", "y"}


# ---------------------------------------------------------------------------
# 4. unavailable
# ---------------------------------------------------------------------------

def test_center_without_exposure_light_unavailable_facing_still_works(lib):
    row = 3                                             # exposure NaN, facing/shot present
    assert NAN_EXPOSURE(row) and not NAN_FACING(row) and not NAN_SHOT(row)
    light = axis_map.build(rid(row), "light", 100)
    assert isinstance(light["unavailable"], str) and light["unavailable"]
    assert "layers" not in light
    assert light["map"] == "light" and light["center"] == rid(row)
    facing = axis_map.build(rid(row), "facing", 100)
    assert "unavailable" not in facing
    assert len(facing["layers"]) == 1


def test_center_without_facing_facing_map_unavailable(lib):
    row = 4                                             # facing NaN (4 % 11), exposure present
    assert NAN_FACING(row) and not NAN_EXPOSURE(row)
    out = axis_map.build(rid(row), "facing", 100)
    assert isinstance(out["unavailable"], str) and out["unavailable"]
    assert "layers" not in out


def test_center_without_shot_facing_map_unavailable(lib):
    row = 6                                             # shot NaN (6 % 13)
    assert NAN_SHOT(row) and not NAN_FACING(row)
    out = axis_map.build(rid(row), "facing", 100)
    assert isinstance(out["unavailable"], str)


def test_unknown_image_is_unavailable_for_both_maps(lib):
    for key in ("light", "facing"):
        out = axis_map.build(999_999, key, 100)
        assert isinstance(out["unavailable"], str) and out["unavailable"]
        assert out["center"] == 999_999


def test_unavailable_result_carries_the_base_fields(lib):
    out = axis_map.build(999_999, "light", 60)
    assert out["count"] == 60 and out["layers_n"] == 5 and out["even"] == 15
    assert out["cap"] == axis_map.quadrant_cap(60, axis_map.CAP)


# ---------------------------------------------------------------------------
# 5. view covers every tile
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("map_key", ["light", "facing"])
@pytest.mark.parametrize("row", GOOD_ROWS)
def test_view_covers_every_tile(lib, map_key, row):
    out = axis_map.build(rid(row), map_key, 100)
    view = out["view"]
    assert view["span"] >= 3
    for _, dx, dy in tiles_of(out):
        assert view["left"] < dx < view["left"] + view["span"]
        assert view["top"] - view["span"] < dy < view["top"]


@pytest.mark.parametrize("count", [axis_map.MIN_COUNT, axis_map.MAX_COUNT])
def test_view_covers_every_tile_at_extreme_counts(lib, count):
    out = axis_map.build(rid(100), "light", count)
    view = out["view"]
    for _, dx, dy in tiles_of(out):
        assert view["left"] < dx < view["left"] + view["span"]
        assert view["top"] - view["span"] < dy < view["top"]


# ---------------------------------------------------------------------------
# 6. near-duplicates
# ---------------------------------------------------------------------------

def _lib_with_duplicates(row: int, twin_a: int, twin_b: int, copy_of_center: int):
    library = make_lib(with_nan=False)
    c = library.dino[row].copy()
    # a photo with the centre's own vector (cosine 1.0)
    library.dino[copy_of_center] = c
    # two photos identical to each other, alike (cos ~0.9) but not identical to the centre
    rng = np.random.default_rng(99)
    orth = rng.normal(size=DIM)
    orth -= orth @ c * c
    orth /= np.linalg.norm(orth)
    twin = _unit((0.9 * c + np.sqrt(1 - 0.81) * orth)[None, :])[0]
    library.dino[twin_a] = twin
    library.dino[twin_b] = twin
    for k in KEYS:                                   # same place on every axis too
        library.pct[k][twin_b] = library.pct[k][twin_a]
        library.pct[k][twin_a] = library.pct[k][row]
        library.pct[k][twin_b] = library.pct[k][row]
    return library


@pytest.mark.parametrize("map_key", ["light", "facing"])
def test_copy_of_center_never_appears(monkeypatch, map_key):
    row, copy = 100, 7
    library = _lib_with_duplicates(row, 20, 21, copy)
    install(monkeypatch, library)
    out = axis_map.build(rid(row), map_key, 100)
    assert float(library.dino[copy] @ library.dino[row]) == pytest.approx(1.0, abs=1e-5)
    for layer in out["layers"]:
        assert rid(copy) not in [t[0] for t in layer["tiles"]]


@pytest.mark.parametrize("map_key", ["light", "facing"])
def test_identical_twins_appear_at_most_once_per_layer(monkeypatch, map_key):
    row, a, b = 100, 20, 21
    library = _lib_with_duplicates(row, a, b, 7)
    install(monkeypatch, library)
    out = axis_map.build(rid(row), map_key, 100)
    seen_any = False
    for layer in out["layers"]:
        ids = [t[0] for t in layer["tiles"]]
        shown = [i for i in (rid(a), rid(b)) if i in ids]
        assert len(shown) <= 1
        seen_any |= bool(shown)
    assert seen_any, "twins should rank high enough to show somewhere (test not vacuous)"


def test_centre_duplicate_that_would_be_an_anchor_does_not_break_the_layer(monkeypatch):
    """A near-copy of the centre in another exposure level is that level's best anchor
    (most like the centre), but dedupe against the centre seed removes it from the
    layer. The layer must still be built (centre tile + others)."""
    row, copy = 100, 7
    library = _lib_with_duplicates(row, 20, 21, copy)
    library.pct["exposure"][copy] = 0.0 if library.pct["exposure"][row] > 0.5 else 1.0
    install(monkeypatch, library)
    out = axis_map.build(rid(row), "light", 100)
    for layer in out["layers"]:
        assert layer["tiles"][0][0] == rid(row)
        assert rid(copy) not in [t[0] for t in layer["tiles"]]
        assert len(layer["tiles"]) > 1


# ---------------------------------------------------------------------------
# 7. count clamping and invalid map
# ---------------------------------------------------------------------------

def test_count_is_clamped(lib):
    low = axis_map.build(rid(100), "light", 5)
    assert low["count"] == axis_map.MIN_COUNT
    assert all(len(layer["tiles"]) <= axis_map.MIN_COUNT + 1 for layer in low["layers"])
    high = axis_map.build(rid(100), "light", 99_999)
    assert high["count"] == axis_map.MAX_COUNT
    assert all(len(layer["tiles"]) <= axis_map.MAX_COUNT + 1 for layer in high["layers"])
    neg = axis_map.build(rid(100), "facing", -10)
    assert neg["count"] == axis_map.MIN_COUNT
    assert neg["even"] == axis_map.MIN_COUNT // 4


def test_count_clamp_shares_cache_entry(lib):
    assert axis_map.build(rid(100), "light", 1) is axis_map.build(rid(100), "light", 2)


def test_invalid_map_raises_value_error(lib):
    with pytest.raises(ValueError):
        axis_map.build(rid(100), "bogus", 100)
    with pytest.raises(ValueError):
        axis_map.build(rid(100), "", 100)


def test_invalid_map_is_checked_before_the_library_is_touched(monkeypatch):
    def boom():
        raise AssertionError("library() must not be called for a bad map")
    monkeypatch.setattr(axis_map, "library", boom)
    with pytest.raises(ValueError):
        axis_map.build(1, "nope", 100)


# ---------------------------------------------------------------------------
# 8. dedupe_ranked
# ---------------------------------------------------------------------------

def basis(n: int, dim: int = 8) -> np.ndarray:
    return np.eye(dim, dtype=np.float32)[:n]


def test_dedupe_threshold_zero_passes_through():
    vectors = basis(6)
    vectors[2] = vectors[1]                           # a duplicate, which must not matter
    rows = np.array([1, 2, 3, 4, 5])
    kept, avail = axis_map.dedupe_ranked(rows, vectors, 0, 3, np.array([0]))
    assert kept.tolist() == [1, 2, 3]
    assert avail == 5


def test_dedupe_empty_rows():
    kept, avail = axis_map.dedupe_ranked(np.array([], dtype=np.int64), basis(3), 0.98, 5,
                                         np.array([0]))
    assert len(kept) == 0 and avail == 0


def test_dedupe_seed_blocks_rows():
    vectors = basis(5)
    vectors[1] = vectors[0]                           # row 1 is a copy of the seed
    kept, avail = axis_map.dedupe_ranked(np.array([1, 2, 3]), vectors, 0.98, 10, np.array([0]))
    assert kept.tolist() == [2, 3]
    assert avail == 2


def test_dedupe_drops_later_copy_of_a_kept_row():
    vectors = basis(5)
    vectors[3] = vectors[2]
    kept, avail = axis_map.dedupe_ranked(np.array([2, 3, 4]), vectors, 0.98, 10,
                                         np.zeros(0, dtype=np.int64))
    assert kept.tolist() == [2, 4]
    assert avail == 2


def test_dedupe_stops_at_keep_and_counts_unchecked_tail():
    kept, avail = axis_map.dedupe_ranked(np.array([1, 2, 3, 4]), basis(6), 0.98, 2,
                                         np.array([0]))
    assert kept.tolist() == [1, 2]
    assert avail == 2 + 2                              # kept + rows never looked at


def test_dedupe_available_is_kept_plus_unchecked_tail_with_skips():
    vectors = basis(6)
    vectors[1] = vectors[0]                           # skipped (seed copy)
    # rows 1(skip) 2(keep) -> keep reached, tail = rows 3, 4
    kept, avail = axis_map.dedupe_ranked(np.array([1, 2, 3, 4]), vectors, 0.98, 1,
                                         np.array([0]))
    assert kept.tolist() == [2]
    assert avail == 1 + 2


def test_dedupe_threshold_is_inclusive():
    v = np.array([[1, 0], [0.98, np.sqrt(1 - 0.98 ** 2)], [0, 1]], dtype=np.float64)
    kept, _ = axis_map.dedupe_ranked(np.array([1, 2]), v, float(v[1] @ v[0]), 5, np.array([0]))
    assert kept.tolist() == [2]


def test_dedupe_returns_int_array():
    kept, _ = axis_map.dedupe_ranked(np.array([1, 2]), basis(4), 0.98, 5, np.array([0]))
    assert kept.dtype == np.int64


# ---------------------------------------------------------------------------
# 9. start()
# ---------------------------------------------------------------------------

def _recent(*pairs):
    return [{"media": m, "media_id": i, "last_at": f"2026-10-0{k + 1}T00:00:00"}
            for k, (m, i) in enumerate(pairs)]


@pytest.fixture
def start_env(lib, monkeypatch):
    monkeypatch.setattr(axis_map, "_name", lambda image_id: f"photo-{image_id}.jpg")
    return lib


def test_start_uses_the_most_recent_viewed_photo(start_env, monkeypatch):
    rows = _recent(("image", rid(5)), ("image", rid(100)))
    monkeypatch.setattr(media_views, "recent_engagement", lambda limit=200: rows)
    out = axis_map.start()
    assert out["source"] == "viewed"
    assert out["center"] == {"id": rid(5), "name": f"photo-{rid(5)}.jpg"}
    assert out["viewed_at"] == rows[0]["last_at"]


def test_start_skips_recent_without_exposure_videos_and_unknown_ids(start_env, monkeypatch):
    assert NAN_EXPOSURE(3)
    rows = _recent(("video", rid(5)),                 # not an image
                   ("image", rid(3)),                 # no exposure -> light map can't answer
                   ("image", 999_999),                # not in the library
                   ("image", rid(100)))
    monkeypatch.setattr(media_views, "recent_engagement", lambda limit=200: rows)
    out = axis_map.start()
    assert out["source"] == "viewed"
    assert out["center"]["id"] == rid(100)
    assert out["viewed_at"] == rows[3]["last_at"]


def test_start_requires_all_three_light_axes(monkeypatch):
    library = make_lib()
    library.pct["warmth"][5] = np.nan                  # first recent lacks warmth
    install(monkeypatch, library)
    monkeypatch.setattr(axis_map, "_name", lambda i: "x.jpg")
    monkeypatch.setattr(media_views, "recent_engagement",
                        lambda limit=200: _recent(("image", rid(5)), ("image", rid(100))))
    assert axis_map.start()["center"]["id"] == rid(100)


def test_start_falls_back_to_lucky_when_nothing_viewed_qualifies(start_env, monkeypatch):
    monkeypatch.setattr(media_views, "recent_engagement",
                        lambda limit=200: _recent(("image", rid(3))))
    out = axis_map.start()
    assert out["source"] == "lucky"
    row = start_env.row_of[out["center"]["id"]]
    for k in ("warmth", "brightness", "exposure"):
        assert not np.isnan(start_env.pct[k][row])


def test_start_lucky_ignores_history_and_respects_exclude(start_env, monkeypatch):
    def history(limit=200):
        raise AssertionError("lucky must not read the viewing history")
    monkeypatch.setattr(media_views, "recent_engagement", history)
    for _ in range(40):
        out = axis_map.start(lucky=True, exclude=rid(5))
        assert out["source"] == "lucky"
        assert out["center"]["id"] != rid(5)
        assert out["center"]["name"] == f"photo-{out['center']['id']}.jpg"


def test_start_lucky_returns_exclude_when_it_is_the_only_choice(monkeypatch):
    library = make_lib()
    for k in KEYS:
        library.pct[k][:] = np.nan
        library.pct[k][50] = 0.5
    install(monkeypatch, library)
    monkeypatch.setattr(axis_map, "_name", lambda i: "only.jpg")
    out = axis_map.start(lucky=True, exclude=rid(50))
    assert out["center"]["id"] == rid(50) and out["source"] == "lucky"


def test_start_with_no_mappable_photo_returns_a_message(monkeypatch):
    library = make_lib()
    library.pct["exposure"][:] = np.nan
    install(monkeypatch, library)
    monkeypatch.setattr(media_views, "recent_engagement", lambda limit=200: [])
    for lucky in (False, True):
        out = axis_map.start(lucky=lucky)
        assert out["center"] is None and out["source"] is None
        assert isinstance(out["message"], str) and out["message"]


def test_start_with_empty_library(monkeypatch):
    empty = axis_map._Library([], {}, np.zeros((0, 1), dtype=np.float32),
                              {k: np.zeros(0) for k in KEYS})
    install(monkeypatch, empty)
    out = axis_map.start()
    assert out["center"] is None and out["message"]


def test_name_reads_images_path(app_db):
    from tests.conftest import make_image, unit_vec
    win = make_image(app_db, "D:\\photos\\sub\\win.jpg", unit_vec(8, 0))
    posix = make_image(app_db, "/home/u/pics/posix.png", unit_vec(8, 1))
    assert axis_map._name(win) == "win.jpg"
    assert axis_map._name(posix) == "posix.png"
    assert axis_map._name(424242) is None


# ---------------------------------------------------------------------------
# 10. caching
# ---------------------------------------------------------------------------

def test_same_args_return_the_same_object(lib):
    first = axis_map.build(rid(100), "light", 100)
    assert axis_map.build(rid(100), "light", 100) is first
    flat = axis_map.build(rid(100), "facing", 100)
    assert axis_map.build(rid(100), "facing", 100) is flat
    assert flat is not first


def test_different_args_are_different_entries(lib):
    a = axis_map.build(rid(100), "light", 100)
    assert axis_map.build(rid(100), "light", 60) is not a
    assert axis_map.build(rid(5), "light", 100) is not a


def test_cache_is_bounded(lib, monkeypatch):
    monkeypatch.setattr(axis_map, "_MAPS_CACHE", 2)
    first = axis_map.build(rid(5), "facing", 40)
    axis_map.build(rid(100), "facing", 40)
    axis_map.build(rid(250), "facing", 40)
    assert len(axis_map._maps) == 2
    assert axis_map.build(rid(5), "facing", 40) is not first      # evicted, rebuilt


def test_build_is_deterministic_across_cache_clears(lib):
    a = axis_map.build(rid(100), "light", 100)
    axis_map._maps.clear()
    b = axis_map.build(rid(100), "light", 100)
    assert a is not b
    assert a == b


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

def test_route_returns_a_light_map(api_client, lib):
    r = api_client.get(f"/api/axis-map/{rid(100)}", params={"map": "light", "count": 60})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["layered"] is True and body["count"] == 60
    assert len(body["layers"]) == 5
    assert body["layers"][0]["tiles"][0] == [rid(100), 0, 0]


def test_route_defaults_to_light_and_default_count(api_client, lib):
    body = api_client.get(f"/api/axis-map/{rid(100)}").json()
    assert body["map"] == "light" and body["count"] == axis_map.DEFAULT_COUNT


def test_route_facing_map(api_client, lib):
    body = api_client.get(f"/api/axis-map/{rid(250)}", params={"map": "facing"}).json()
    assert body["layered"] is False and len(body["layers"]) == 1 and "histo" not in body


def test_route_unavailable_is_still_200(api_client, lib):
    r = api_client.get("/api/axis-map/999999")
    assert r.status_code == 200
    assert isinstance(r.json()["unavailable"], str)


def test_route_invalid_map_is_400(api_client, lib):
    r = api_client.get(f"/api/axis-map/{rid(100)}", params={"map": "bogus"})
    assert r.status_code == 400


def test_route_count_is_clamped(api_client, lib):
    body = api_client.get(f"/api/axis-map/{rid(100)}", params={"count": 1}).json()
    assert body["count"] == axis_map.MIN_COUNT


def test_start_route_is_not_swallowed_by_the_image_id_route(api_client, start_env, monkeypatch):
    rows = _recent(("image", rid(100)))
    monkeypatch.setattr(media_views, "recent_engagement", lambda limit=200: rows)
    r = api_client.get("/api/axis-map/start")
    assert r.status_code == 200, r.text
    assert r.json()["center"]["id"] == rid(100) and r.json()["source"] == "viewed"


def test_start_route_lucky_and_exclude(api_client, start_env):
    for _ in range(10):
        r = api_client.get("/api/axis-map/start", params={"lucky": "true", "exclude": rid(5)})
        assert r.status_code == 200
        body = r.json()
        assert body["source"] == "lucky" and body["center"]["id"] != rid(5)


# Fixed 2026-10-07: a burst near-duplicate of the centre could be picked as an anchor and then dropped by dedupe, leaving the anchor off the map.
def test_anchor_is_always_in_its_layer_even_when_it_duplicates_the_centre(monkeypatch):
    row, copy = 100, 7
    library = _lib_with_duplicates(row, 20, 21, copy)
    library.pct["exposure"][copy] = 0.0 if library.pct["exposure"][row] > 0.5 else 1.0
    install(monkeypatch, library)
    out = axis_map.build(rid(row), "light", 100)
    for layer in out["layers"]:
        assert layer["anchor"] in [t[0] for t in layer["tiles"]]


# ---------------------------------------------------------------------------
# DINO 0.6 + CLIP 0.4 similarity (2026-10-07)
# ---------------------------------------------------------------------------

def test_fuse_sims_keeps_dino_scale_and_weights():
    rng = np.random.default_rng(3)
    d = rng.uniform(0.1, 0.9, size=50)
    c = 0.5 + 0.1 * d                       # same ordering, very different scale
    has = np.ones(50, dtype=bool)
    out = axis_map.fuse_sims(d, c, has)
    assert out.mean() == pytest.approx(d.mean())
    assert out == pytest.approx(d)          # CLIP aligned onto DINO = identical here
    assert np.array_equal(np.argsort(out), np.argsort(d))


def test_fuse_sims_mixes_point_six_point_four():
    d = np.array([0.0, 1.0, 0.0, 1.0])
    c = np.array([0.0, 0.0, 1.0, 1.0])       # same mean / std as d, so aligned == c
    out = axis_map.fuse_sims(d, c, np.ones(4, dtype=bool))
    assert out == pytest.approx(0.6 * d + 0.4 * c)


def test_fuse_sims_rows_without_clip_keep_dino():
    d = np.array([0.2, 0.4, 0.6, 0.8])
    c = np.array([0.9, 0.1, 0.5, 0.0])
    has = np.array([True, True, True, False])
    out = axis_map.fuse_sims(d, c, has)
    assert out[3] == d[3]
    assert not np.allclose(out[:3], d[:3])


def test_fuse_sims_needs_two_clip_rows():
    d = np.array([0.2, 0.4])
    out = axis_map.fuse_sims(d, np.array([0.9, 0.1]), np.array([True, False]))
    assert np.array_equal(out, d)


def test_build_uses_clip_when_present(monkeypatch):
    base = make_lib()
    rng = np.random.default_rng(9)
    clip = _unit(rng.normal(size=(N, DIM)))
    with_clip = axis_map._Library(base.ids, base.row_of, base.dino, base.pct,
                                  clip, np.ones(N, dtype=bool))
    install(monkeypatch, base)
    plain = axis_map.build(rid(100), "facing", 60)
    install(monkeypatch, with_clip)
    fused = axis_map.build(rid(100), "facing", 60)
    assert {t[0] for t in plain["layers"][0]["tiles"]} != {t[0] for t in fused["layers"][0]["tiles"]}
    # the centre lacking CLIP falls back to DINO only
    no_centre = axis_map._Library(base.ids, base.row_of, base.dino, base.pct, clip,
                                  np.arange(N) != 100)
    install(monkeypatch, no_centre)
    assert axis_map.build(rid(100), "facing", 60)["layers"] == plain["layers"]


# ---------------------------------------------------------------------------
# radius: axes mostly, similarity a little (2026-10-08)
# ---------------------------------------------------------------------------

def test_radial_key_axes_dominate_similarity_breaks_ties():
    dx = np.array([0.1, 0.1, 0.5, 0.5])
    dy = np.zeros(4)
    sims = np.array([0.2, 0.9, 0.95, 0.1])
    key = axis_map.radial_key(sims, dx, dy, 0.3)
    assert key[1] > key[0]                  # same axis distance: the more alike is nearer
    assert min(key[0], key[1]) > max(key[2], key[3])  # but axis distance wins over similarity


def test_radial_key_weight_extremes():
    rng = np.random.default_rng(2)
    dx, dy, sims = rng.normal(size=20), rng.normal(size=20), rng.uniform(size=20)
    only_axes = axis_map.radial_key(sims, dx, dy, 0.0)
    only_sims = axis_map.radial_key(sims, dx, dy, 1.0)
    assert np.array_equal(np.argsort(-only_axes), np.argsort(np.hypot(dx, dy)))
    assert np.array_equal(np.argsort(only_sims), np.argsort(sims))


def test_radial_key_tiny_inputs():
    assert len(axis_map.radial_key(np.array([]), np.array([]), np.array([]), 0.3)) == 0
    assert axis_map.radial_key(np.array([0.5]), np.array([1.0]), np.array([0.0]), 0.3).tolist() == [0.0]


def test_layer_anchor_still_nearest(lib):
    out = axis_map.build(rid(100), "light", 100)
    for layer in out["layers"]:
        if layer["anchor"] == rid(100):
            continue
        # neighbouring layers pull photos halfway back to their old cells, so
        # "nearest" is loose: among the closest tenth of the layer
        d = {t[0]: float(np.hypot(t[1], t[2])) for t in layer["tiles"][1:]}
        assert d[layer["anchor"]] <= np.quantile(list(d.values()), 0.1)


# ---------------------------------------------------------------------------
# 11. zero-preserving facing calibration, focal crop, coverage preset, dedupe
# ---------------------------------------------------------------------------

def test_signed_percentiles_preserves_zero_and_nan():
    vals = np.array([-0.8, -0.2, 0.0, 0.1, 0.5, 0.9, np.nan])
    out = axis_map.signed_percentiles(vals)
    assert np.isnan(out[6])
    assert out[2] == pytest.approx(0.5)
    assert 0.0 <= out[0] < out[1] < 0.5
    assert 0.5 < out[3] < out[4] < out[5] <= 1.0

    pos_only = axis_map.signed_percentiles(np.array([0.2, 0.8]))
    assert pos_only.tolist() == pytest.approx([0.75, 1.0])
    neg_only = axis_map.signed_percentiles(np.array([-0.2]))
    assert neg_only.tolist() == pytest.approx([0.0])


def test_person_focal_uses_keypoints_and_bbox_fallback():
    kp = np.zeros((19, 3), dtype=np.float32)
    kp[axis_map.KP_NOSE] = [0.25, 0.20, 0.9]
    kp[5] = [0.20, 0.35, 0.9]
    kp[6] = [0.30, 0.35, 0.9]
    fx, fy = axis_map.person_focal(kp, [0.1, 0.1, 0.4, 0.9])
    assert 20 <= fx <= 30
    assert 20 <= fy <= 30

    # No confident keypoints -> bbox upper third
    kp_empty = np.zeros((19, 3), dtype=np.float32)
    assert axis_map.person_focal(kp_empty, [0.2, 0.1, 0.6, 0.9]) == (40, 34)

    # Extreme corner coordinates are clamped to [8, 92]
    kp_corner = np.zeros((19, 3), dtype=np.float32)
    kp_corner[axis_map.KP_NOSE] = [0.01, 0.99, 0.9]
    assert axis_map.person_focal(kp_corner, [0.0, 0.0, 1.0, 1.0]) == (8, 92)


def test_cross_quadrant_dedupe_blocks_twins_across_axis_boundary(monkeypatch):
    row, a, b = 100, 20, 21
    library = _lib_with_duplicates(row, a, b, 7)
    # Place twin_a slightly left (-x) and twin_b slightly right (+x) of centre
    cx = library.pct["facing"][row]
    library.pct["facing"][a] = max(0.0, cx - 0.01)
    library.pct["facing"][b] = min(1.0, cx + 0.01)
    library.pct["shot"][a] = library.pct["shot"][row] + 0.05
    library.pct["shot"][b] = library.pct["shot"][row] + 0.05
    install(monkeypatch, library)
    out = axis_map.build(rid(row), "facing", 100)
    ids = [t[0] for t in out["layers"][0]["tiles"]]
    shown = [i for i in (rid(a), rid(b)) if i in ids]
    assert len(shown) <= 1


def test_dedupe_parameter_clamping_and_diverse_mode(monkeypatch):
    library = make_lib(with_nan=False)
    row, near_a, near_b = 100, 30, 31
    rng = np.random.default_rng(123)
    c = library.dino[row]
    orth = rng.normal(size=DIM)
    orth -= orth @ c * c
    orth /= np.linalg.norm(orth)
    base = _unit((0.6 * c + 0.8 * orth)[None, :])[0]
    orth2 = rng.normal(size=DIM)
    orth2 -= (orth2 @ c) * c
    orth2 -= (orth2 @ base) * base
    orth2 /= np.linalg.norm(orth2)
    # ~0.94 cosine similarity to base: kept at dedupe=0.98, dropped at dedupe=0.90
    twin_94 = _unit((0.94 * base + np.sqrt(1 - 0.94 ** 2) * orth2)[None, :])[0]
    library.dino[near_a] = base
    library.dino[near_b] = twin_94
    for k in KEYS:
        library.pct[k][near_a] = min(1.0, library.pct[k][row] + 0.05)
        library.pct[k][near_b] = min(1.0, library.pct[k][row] + 0.06)
    install(monkeypatch, library)

    strict = axis_map.build(rid(row), "facing", 100, dedupe=0.98)
    diverse = axis_map.build(rid(row), "facing", 100, dedupe=0.90)
    assert strict is not diverse
    assert diverse["dedupe"] == 0.9
    diverse_ids = [t[0] for t in diverse["layers"][0]["tiles"]]
    assert len([i for i in (rid(near_a), rid(near_b)) if i in diverse_ids]) <= 1
    assert axis_map.build(rid(row), "facing", 100, dedupe=5.0)["dedupe"] == 1.0
    assert axis_map.build(rid(row), "facing", 100, dedupe=-1.0)["dedupe"] == 0.0


def test_coverage_map_structure_and_unavailable(lib):
    out = axis_map.build(rid(100), "coverage", 100)
    assert "unavailable" not in out
    assert out["layered"] is False
    assert out["map"] == "coverage"
    assert len(out["layers"]) == 1
    assert out["layers"][0]["tiles"][0] == [rid(100), 0, 0]

    # Missing shot or exposure makes coverage unavailable
    assert NAN_SHOT(6)
    assert isinstance(axis_map.build(rid(6), "coverage", 100)["unavailable"], str)
    assert NAN_EXPOSURE(3)
    assert isinstance(axis_map.build(rid(3), "coverage", 100)["unavailable"], str)


def test_off_home_layer_quadrant_matches_displayed_center(lib):
    out = axis_map.build(rid(100), "light", 100)
    cx, cy = lib.pct["warmth"][100], lib.pct["brightness"][100]
    for layer in out["layers"]:
        for img_id, dx, dy in layer["tiles"][1:]:
            row = lib.row_of[img_id]
            px, py = lib.pct["warmth"][row], lib.pct["brightness"][row]
            if dx > 0:
                assert px >= cx - 1e-9
            elif dx < 0:
                assert px <= cx + 1e-9
            if dy > 0:
                assert py >= cy - 1e-9
            elif dy < 0:
                assert py <= cy + 1e-9


def test_info_payload_includes_coords_focal_and_name(monkeypatch):
    base = make_lib(with_nan=False)
    focal = {rid(100): (42, 28), rid(5): (61, 35)}
    names = {rid(100): "center.jpg", rid(5): "five.jpg"}
    lib_rich = axis_map._Library(base.ids, base.row_of, base.dino, base.pct,
                                  focal=focal, names=names)
    install(monkeypatch, lib_rich)
    out = axis_map.build(rid(100), "light", 60)
    info = out["info"]
    c_info = info[str(rid(100))]
    assert c_info["fx"] == 42 and c_info["fy"] == 28
    assert c_info["name"] == "center.jpg"
    assert "x" in c_info and "y" in c_info and "layer" in c_info
    for layer in out["layers"]:
        for tile in layer["tiles"]:
            assert len(tile) == 3
            assert str(tile[0]) in info


def test_route_coverage_map_and_dedupe_param(api_client, lib):
    r = api_client.get(f"/api/axis-map/{rid(100)}",
                       params={"map": "coverage", "count": 48, "dedupe": 0.9})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["map"] == "coverage" and body["count"] == 48 and body["dedupe"] == 0.9
    assert body["layered"] is False and len(body["layers"]) == 1
