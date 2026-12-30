"""Visual neighborhood map (explore page): places photos on a 2D semantic
plane centered on one photo, with a third "exposure" axis split into 5 layers.

Pure math functions shared with tools/research/axis_map.py. Serves three maps:

* ``light``: cool <-> warm (x) x dark <-> bright (y), 5 exposure layers;
* ``facing``: back <-> front (x) x wide <-> close-up (y), single layer;
* ``coverage``: wide <-> close-up (x) x less <-> more covered (y), single layer.

Geometry matches the prototype (quadrant quotas, quota redistribution, 2x cap,
per-quadrant scaling, polar targets + linear sum assignment, pulling adjacent
layers toward previous positions) using axis-based placement. Differences:

* Each layer's center cell is **pinned to the clicked photo**; when it belongs to
  another layer, the most similar photo in the layer (the anchor) sits closest
  to the center and defines directions.
* Near-identical photos (DINO >= 0.98) keep only the closest match per quadrant
  instead of building a full library N x N matrix (which would take hundreds of MB).
* Returns all layers in one payload so layer switching stays client-side.

Images only; read-only.
"""
from __future__ import annotations

import json
import math
import random
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from . import db, i18n, util

SIMILARITY_MODEL = "dinov2-base"
# Similarity = 0.6 * DINO + 0.4 * CLIP/SigLIP (configured primary model).
# Because the two cosine distributions differ, CLIP is aligned to the library's
# DINO mean and std (against the same center) before weighting so the fused
# score stays on DINO's scale and BETA needs no retuning. DEDUPE uses DINO only.
DINO_WEIGHT = 0.6
CLIP_WEIGHT = 0.4
DEFAULT_COUNT = 100
MIN_COUNT, MAX_COUNT = 40, 200
LAYERS = 5           # 5 discrete exposure levels
BETA = 1.5          # per-layer score: similarity - beta * |exposure_pct - level|
BAND = 0.2          # initially sample within +/-0.2 percentile, widen if short
CAP = 2.0           # max photos per quadrant relative to an even share
DEDUPE = 0.98       # DINO-only threshold for treating two photos as duplicates
MIN_DEDUPE, MAX_DEDUPE = 0.0, 1.0
DIVERSE_DEDUPE = 0.90
RADIAL_SIM = 0.3    # radial rank blend: 0.7 axis distance + 0.3 similarity
HISTO_TOP = 200     # layer histogram counts over the top 200 matches to center
COLOR_GRID = 4

# (x_axis, y_axis, layer_axis); left/bottom = low
MAPS = {
    "light": ("warmth", "brightness", "exposure"),
    "facing": ("facing", "shot", None),
    "coverage": ("shot", "exposure", None),
}

# User-facing reasons when an axis cannot be computed (translated by i18n.tr before sending)
_MISSING = {
    "warmth": i18n.N_("這張照片沒有縮圖,量不到色彩。"),
    "brightness": i18n.N_("這張照片沒有縮圖,量不到色彩。"),
    "exposure": i18n.N_("這張照片沒有偵測到人物,或量不到穿著程度。"),
    "facing": i18n.N_("這張照片沒有偵測到人物,答不出朝向。"),
    "shot": i18n.N_("這張照片沒有偵測到人物,答不出景別。"),
}

# Halpe-26 keypoints, and roughly where each sits on a standing body
# (fraction of full height from the top of the head)
KP_HEAD_TOP, KP_NOSE, KP_LEYE, KP_REYE, KP_NECK = 17, 0, 1, 2, 18
BODY_CHAIN = [((15, 16), 0.95), ((13, 14), 0.73), ((11, 12), 0.50), ((5, 6), 0.18)]
TOP_CHAIN = [((KP_HEAD_TOP,), 0.0), ((KP_NOSE,), 0.06), ((KP_NECK,), 0.13)]
KP_MIN_CONF = 0.4
EXPOSURE_REGIONS = ("upper", "lower")


# ---------------------------------------------------------------------------
# pure functions: axes
# ---------------------------------------------------------------------------

def percentiles(values: np.ndarray) -> np.ndarray:
    """Library percentile in [0, 1] (ties share their average rank); NaN stays NaN."""
    out = np.full(len(values), np.nan)
    ok = ~np.isnan(values)
    if ok.sum() > 1:
        out[ok] = (rankdata(values[ok]) - 1) / (ok.sum() - 1)
    elif ok.sum() == 1:
        out[ok] = 0.5
    return out


def signed_percentiles(values: np.ndarray) -> np.ndarray:
    """Percentile preserving zero at 0.5: negatives -> [0, 0.5), 0 -> 0.5, positives -> (0.5, 1]."""
    out = np.full(len(values), np.nan)
    ok = ~np.isnan(values)
    zero = ok & (values == 0)
    neg = ok & (values < 0)
    pos = ok & (values > 0)
    out[zero] = 0.5
    if neg.any():
        out[neg] = 0.5 * (rankdata(values[neg]) - 1) / int(neg.sum())
    if pos.any():
        out[pos] = 0.5 + 0.5 * rankdata(values[pos]) / int(pos.sum())
    return out


def person_focal(kp: np.ndarray, bbox: list[float]) -> tuple[int, int]:
    """Smart object-position focal point (fx%, fy%) anchored on the person's head/upper body."""
    def visible_mean(indices: tuple[int, ...]) -> tuple[float, float] | None:
        pts = [
            kp[i, :2] for i in indices
            if i < len(kp) and kp[i, 2] >= KP_MIN_CONF
            and 0.0 <= kp[i, 0] <= 1.0 and 0.0 <= kp[i, 1] <= 1.0
        ]
        if not pts:
            return None
        m = np.mean(pts, axis=0)
        return float(m[0]), float(m[1])

    head = visible_mean((KP_NOSE, KP_LEYE, KP_REYE, KP_HEAD_TOP, KP_NECK))
    shoulders = visible_mean((5, 6))
    if head is not None:
        if shoulders is not None:
            fx = 0.7 * head[0] + 0.3 * shoulders[0]
            fy = 0.7 * head[1] + 0.3 * shoulders[1]
        else:
            fx, fy = head[0], head[1] + 0.05
    elif len(bbox) >= 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        fx = 0.5 * (bbox[0] + bbox[2])
        fy = bbox[1] + 0.30 * (bbox[3] - bbox[1])
    else:
        return 50, 50
    fx = min(0.92, max(0.08, float(fx)))
    fy = min(0.92, max(0.08, float(fy)))
    return int(round(fx * 100)), int(round(fy * 100))


def shot_scale(kp: np.ndarray, bbox: list[float], aspect: float) -> float | None:
    """How big a whole standing body would be in this frame, in frame heights
    (log). Close-ups give large values, distant full-body shots small ones.

    Distance from the highest visible head point to the lowest visible point of
    the body chain, divided by the share of body height between those two
    landmarks. Distances, not heights, so a lying person works too. A keypoint
    counts only if confident and inside the frame: the model extrapolates
    ankles below the frame edge, and those say nothing about framing."""
    def visible(idx: tuple[int, ...]) -> np.ndarray | None:
        pts = [kp[i, :2] for i in idx
               if kp[i, 2] >= KP_MIN_CONF and -0.02 <= kp[i, 1] <= 1.02
               and -0.02 <= kp[i, 0] <= 1.02]
        return np.mean(pts, axis=0) if pts else None

    top = next(((p, f) for idx, f in TOP_CHAIN if (p := visible(idx)) is not None), None)
    low = next(((p, f) for idx, f in BODY_CHAIN if (p := visible(idx)) is not None), None)
    if top and low and low[1] - top[1] >= 0.1:
        d = (low[0] - top[0]) * np.array([aspect, 1.0])     # in frame heights
        length = float(np.hypot(*d))
        if length > 0:
            return math.log(length / (low[1] - top[1]))
    if top:     # head only: the box is roughly a head, about 13% of a body
        height = float(bbox[3] - bbox[1])
        if height > 0:
            return math.log(height / 0.13)
    return None


def region_coverage(boxes: list[dict]) -> dict[str, float]:
    """Exposure coverage v2 per region from one person's kept NudeNet boxes, exactly as
    the app computes it; regions NudeNet did not box are absent."""
    from . import nudenet_index, regions
    parts = nudenet_index.part_coverage(boxes)
    return {r: v for r in EXPOSURE_REGIONS if (v := regions.nudenet_ratio(parts, r)) is not None}


def exposure_value(nudenet_regions: dict[str, float],
                   skin: dict[str, float]) -> float:
    """Mean covered share of torso and hips: NudeNet's value where it boxed the
    region, the stored skin ratio elsewhere; NaN when neither has anything."""
    vals = [nudenet_regions.get(r, skin.get(r)) for r in EXPOSURE_REGIONS]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1], shape (..., 3) -> CIE Lab (D65)."""
    lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


# ---------------------------------------------------------------------------
# pure functions: layout
# ---------------------------------------------------------------------------

_QUADRANT_EPS = 1e-6


def quadrant_of(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """0 right-up, 1 left-up, 2 left-down, 3 right-down, by angle.

    A tiny rotation sends each half-axis to exactly one quadrant (the +x ray
    to 0, +y to 1, −x to 2, −y to 3), so the four quarters of a grid are the
    same size. Applied the same way to photos and to cells."""
    theta = np.mod(np.arctan2(dy, dx) + _QUADRANT_EPS, 2 * np.pi)
    return np.minimum((theta // (np.pi / 2)).astype(int), 3)


def quadrant_cap(total: int, factor: float) -> int | None:
    """Most photos one quadrant may take: `factor` × the even share; None = no cap."""
    return None if factor <= 0 else max(1, math.ceil(factor * total / 4))


def allocate_quotas(available: list[int], total: int, cap: int | None = None) -> list[int]:
    """Split `total` over four quadrants as evenly as their photo counts allow.
    A quadrant with too few photos passes the rest of its share on, but no
    quadrant takes more than `cap` (a lopsided centre shows fewer photos rather
    than packing one direction with tiny tiles)."""
    limit = [a if cap is None else min(a, cap) for a in available]
    quota = [0, 0, 0, 0]
    remaining = min(total, sum(limit))
    while remaining > 0:
        open_q = [q for q in range(4) if quota[q] < limit[q]]
        share = max(1, remaining // len(open_q))
        for q in open_q:
            give = min(share, limit[q] - quota[q], remaining)
            quota[q] += give
            remaining -= give
            if remaining == 0:
                break
    return quota


def quadrant_radius(n: int) -> float:
    """Radius of a quarter disc holding n unit cells."""
    return math.sqrt(4 * n / math.pi)


def grid_side(quotas: list[int]) -> int:
    """Odd grid side large enough for every quadrant's quarter disc."""
    g = 2 * math.ceil(quadrant_radius(max(max(quotas), 1))) + 3
    while True:
        q = _cell_quadrants(g)
        counts = np.bincount(q[q >= 0], minlength=4)
        if all(counts[q] >= quotas[q] for q in range(4)):
            return g
        g += 2


def _cell_quadrants(g: int) -> np.ndarray:
    """Quadrant of every cell but the centre (centre gets -1)."""
    mid = g // 2
    rows, cols = np.divmod(np.arange(g * g), g)
    q = quadrant_of((cols - mid).astype(float), (mid - rows).astype(float))
    q[mid * g + mid] = -1
    return q


def quadrant_cells(g: int, q: int, n: int) -> np.ndarray:
    """The n cells of quadrant q nearest the centre (ties by angle)."""
    mid = g // 2
    rows, cols = np.divmod(np.arange(g * g), g)
    dx, dy = (cols - mid).astype(float), (mid - rows).astype(float)
    cells = np.flatnonzero(_cell_quadrants(g) == q)
    order = np.lexsort((np.arctan2(dy[cells], dx[cells]), np.hypot(dx[cells], dy[cells])))
    return cells[order[:n]]


def polar_target(dx: float, dy: float, rank: int, n_q: int, q: int, mid: float) -> tuple[float, float]:
    """(row, col) a photo aims for: radius by its rank in its quadrant (equal
    area per photo inside that quadrant's quarter disc), angle from (dx, dy)
    kept 3° inside the quadrant so it does not aim across the axis line."""
    r = quadrant_radius(n_q) * math.sqrt((rank + 0.5) / n_q)
    lo, hi = q * math.pi / 2 + math.radians(3), (q + 1) * math.pi / 2 - math.radians(3)
    # the same epsilon rotation as quadrant_of, or a hair-below-zero dy wraps to
    # ~360° and aims at the far edge of quadrant 0 (found by tests/test_axis_map.py)
    theta = (math.atan2(dy, dx) + _QUADRANT_EPS) % (2 * math.pi) - _QUADRANT_EPS
    theta = min(max(theta, lo), hi)
    return mid - r * math.sin(theta), mid + r * math.cos(theta)


def radial_key(sims: np.ndarray, dx: np.ndarray, dy: np.ndarray, w: float) -> np.ndarray:
    """How near the centre each photo should sit (higher = nearer): mostly how
    little it differs on the two axes, `w` of it how alike it is. Both as ranks
    within these photos, so the two parts weigh what `w` says."""
    n = len(sims)
    if n < 2:
        return np.zeros(n)
    near = (rankdata(-np.hypot(dx, dy)) - 1) / (n - 1)
    alike = (rankdata(sims) - 1) / (n - 1)
    return (1 - w) * near + w * alike


def place(dx: np.ndarray, dy: np.ndarray, order_score: np.ndarray, members: list[np.ndarray],
          g: int, prev_rc: dict[int, tuple[float, float]] | None = None,
          keys: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cells and targets for the photos of each quadrant ("axis only").

    members[q] = indices (into dx/dy/order_score) of quadrant q's photos.
    prev_rc: key -> (row, col) the photo had in a neighbouring layer; its target
    is then pulled halfway back there, so layers do not reshuffle.
    Returns (cell per index, target (row, col) per index), NaN-free for members."""
    mid = g // 2
    n = len(dx)
    cells = np.full(n, -1, dtype=np.int64)
    targets = np.full((n, 2), np.nan)
    for q, idx in enumerate(members):
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(-order_score[idx], kind="stable")]
        for rank, i in enumerate(idx):
            t = polar_target(dx[i], dy[i], rank, len(idx), q, mid)
            if prev_rc is not None and keys is not None and int(keys[i]) in prev_rc:
                pr = prev_rc[int(keys[i])]
                t = (0.5 * t[0] + 0.5 * pr[0], 0.5 * t[1] + 0.5 * pr[1])
            targets[i] = t
        own = quadrant_cells(g, q, len(idx))
        rc = np.stack(np.divmod(own, g), axis=1).astype(float)
        cost = np.sum((targets[idx][:, None, :] - rc[None, :, :]) ** 2, axis=2)
        r_idx, c_idx = linear_sum_assignment(cost)
        cells[idx[r_idx]] = own[c_idx]
    return cells, targets


def view_box(cell_lists: list[list[int]], g: int, pad: int = 1) -> list[int]:
    """[row0, col0, span]: the smallest square of cells holding every occupied
    cell (plus `pad`), so a lopsided map fills the stage instead of sitting in
    one corner of a mostly empty square (2026-10-04, centre #1311 at the 96th
    brightness percentile used a quarter of a 29×29 stage)."""
    cells = np.unique(np.concatenate([np.asarray(c, dtype=np.int64) for c in cell_lists]))
    rows, cols = np.divmod(cells, g)
    r0, r1, c0, c1 = rows.min() - pad, rows.max() + pad, cols.min() - pad, cols.max() + pad
    span = int(max(r1 - r0, c1 - c0) + 1)
    r0 -= (span - (r1 - r0 + 1)) // 2
    c0 -= (span - (c1 - c0 + 1)) // 2
    return [int(r0), int(c0), span]


def layer_pool(pool: np.ndarray, layer_pct: np.ndarray, level: float, band: float,
               need: int) -> np.ndarray:
    """The candidates of one slider layer: within ±band of its level, widened
    in steps of 0.05 until there are `need` of them (or nothing is left out).

    Without a band, a direction with few photos takes all of them whatever
    their exposure (2026-10-04: centre #1311's most-covered layer showed
    photos from the 7th percentile up), so the layers stop meaning anything."""
    while True:
        inside = pool[np.abs(layer_pct[pool] - level) <= band]
        if len(inside) >= need or band >= 1:
            return inside
        band += 0.05


def layer_anchor(c: int, candidates: np.ndarray, layer_pct: np.ndarray, level: float,
                 half_step: float, sims_c: np.ndarray) -> int:
    """The centre of one slider layer: `c` itself when it is in the layer,
    else the candidate most like `c` among those really in it (exposure within
    half a layer step of its level, widened 0.05 at a time while there are
    none). Each layer is anchored on a photo belonging to that layer."""
    if abs(layer_pct[c] - level) <= half_step:
        return c
    band = half_step
    while band < 1 + half_step:
        inside = candidates[np.abs(layer_pct[candidates] - level) <= band]
        if len(inside):
            return int(inside[np.argmax(sims_c[inside])])
        band += 0.05
    return c


def layer_scores(sims: np.ndarray, layer_pct: np.ndarray, level: float, beta: float) -> np.ndarray:
    """How well a photo fits one slider layer: alike the layer's centre, and
    near that exposure level. NaN exposure never fits."""
    out = sims - beta * np.abs(layer_pct - level)
    return np.where(np.isnan(layer_pct), -np.inf, out)


def fuse_sims(dino_s: np.ndarray, clip_s: np.ndarray, has_clip: np.ndarray,
              dino_w: float = DINO_WEIGHT, clip_w: float = CLIP_WEIGHT) -> np.ndarray:
    """DINO and CLIP cosines mixed dino_w : clip_w. CLIP is first mapped onto
    DINO's mean / std over the photos that have both, so the mix stays on
    DINO's scale; photos without a CLIP vector keep their DINO value."""
    out = dino_s.astype(np.float64, copy=True)
    m = has_clip
    if np.count_nonzero(m) < 2:
        return out
    cs, ds = clip_s[m].astype(np.float64), dino_s[m].astype(np.float64)
    sd = cs.std()
    aligned = ds.mean() + (cs - cs.mean()) * (ds.std() / sd) if sd > 1e-9 else np.full_like(cs, ds.mean())
    out[m] = (dino_w * ds + clip_w * aligned) / (dino_w + clip_w)
    return out


def dedupe_ranked(rows: np.ndarray, vectors: np.ndarray, threshold: float, keep: int,
                  seeds: np.ndarray) -> tuple[np.ndarray, int]:
    """Walk `rows` best-first and drop any row at least `threshold` alike (cosine
    of the unit `vectors`) to a row already kept or to one of `seeds`; stop once
    `keep` rows are kept. Returns (kept rows, how many the list counts as
    available): the kept ones plus the unchecked tail, which is never shown
    because a quadrant never takes more than `keep`."""
    if threshold <= 0 or len(rows) == 0:
        return rows[:keep], len(rows)
    kept: list[int] = []
    ref = vectors[seeds] if len(seeds) else np.zeros((0, vectors.shape[1]), vectors.dtype)
    i = 0
    while i < len(rows) and len(kept) < keep:
        r = int(rows[i])
        i += 1
        if len(ref) and float(np.max(ref @ vectors[r])) >= threshold:
            continue
        kept.append(r)
        ref = np.vstack([ref, vectors[r][None, :]])
    return np.asarray(kept, dtype=np.int64), len(kept) + (len(rows) - i)


# ---------------------------------------------------------------------------
# library: ids, DINO, axis percentiles — cached behind a cheap fingerprint
# ---------------------------------------------------------------------------

@dataclass
class _Library:
    ids: list[int]
    row_of: dict[int, int]
    dino: np.ndarray                      # unit rows, float32
    pct: dict[str, np.ndarray]            # axis -> library percentile (NaN = no data)
    clip: np.ndarray | None = None        # unit rows aligned to ids; zero row = no vector
    has_clip: np.ndarray | None = None    # bool per row
    focal: dict[int, tuple[int, int]] | None = None
    names: dict[int, str] | None = None
    cache_key: tuple | None = None

    def sims(self, row: int) -> np.ndarray:
        """Fused similarity of every photo to `row` (DINO scale)."""
        d = self.dino @ self.dino[row]
        if self.clip is None or not self.has_clip[row]:
            return d
        return fuse_sims(d, self.clip @ self.clip[row], self.has_clip)


_lib: _Library | None = None
_lib_key: tuple | None = None
_lib_lock = threading.Lock()
_color_cache: dict[int, tuple[int, tuple[float, float]] | None] = {}
_maps: OrderedDict = OrderedDict()
_maps_lock = threading.Lock()
_MAPS_CACHE = 48


def _fingerprint() -> tuple:
    from . import models, nudenet_index, search
    clip_key = models.primary_model()
    images = db.query("SELECT COUNT(*) c, COALESCE(MAX(id), 0) m FROM images WHERE missing=0")[0]
    poses = db.query("SELECT COUNT(*) c, COALESCE(MAX(id), 0) m, "
                     "COALESCE(SUM(orientation_confidence), 0) s FROM pose_instances")[0]
    nn = db.query("SELECT COUNT(*) c, COALESCE(MAX(indexed_at), '') m FROM nudenet_persons "
                  "WHERE scope = 'pose_instance'")[0]
    return (search.cache_generation(), search.region_cache_generation(),
            clip_key, tuple(images), tuple(poses), tuple(nn),
            repr(nudenet_index.rules()), i18n.current_lang())


def _color(image_id: int) -> tuple[float, float] | None:
    """(mean L*, mean b*) of the centre-cropped thumbnail; cached by file mtime."""
    from PIL import Image, ImageOps
    path = db.THUMB_DIR / f"{image_id}.jpg"
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None
    hit = _color_cache.get(image_id)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    try:
        with Image.open(path) as img:
            img = ImageOps.fit(img.convert("RGB"), (64, 64))
            small = img.resize((COLOR_GRID, COLOR_GRID), Image.Resampling.BOX)
    except OSError:
        return None
    lab = rgb_to_lab(np.asarray(small, dtype=np.float64) / 255).reshape(-1, 3)
    value = (float(lab[:, 0].mean()), float(lab[:, 2].mean()))
    _color_cache[image_id] = (mtime, value)
    return value


def _main_people(ids: list[int]) -> dict[int, dict]:
    """image id -> its main person (largest box among good-quality poses), with
    that person's NudeNet boxes kept by the app's own rules."""
    from . import nudenet_index, pose
    min_quality = float(pose.strictness_params(None)["min_quality"])
    index = set(ids)
    best: dict[int, dict] = {}
    for r in db.query(
            """SELECT p.id, p.image_id, p.bbox, p.kp2d, i.width, i.height
                 FROM pose_instances p JOIN images i ON i.id = p.image_id
                WHERE i.missing = 0 AND p.quality2d >= ?""", (min_quality,)):
        image_id = int(r["image_id"])
        if image_id not in index or not r["bbox"]:
            continue
        bbox = json.loads(r["bbox"])
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if image_id not in best or area > best[image_id]["area"]:
            best[image_id] = {"instance": int(r["id"]), "bbox": bbox, "area": area,
                              "kp": np.frombuffer(r["kp2d"], dtype=np.float32).reshape(-1, 3),
                              "aspect": (r["width"] or 1) / (r["height"] or 1), "boxes": []}
    by_instance = {p["instance"]: p for p in best.values()}
    settings = nudenet_index.rules()
    for r in db.query("SELECT ref_id, crop, boxes FROM nudenet_persons "
                      "WHERE scope = 'pose_instance' AND boxes IS NOT NULL"):
        p = by_instance.get(int(r["ref_id"]))
        if p is not None:
            p["boxes"] = nudenet_index.kept_boxes(json.loads(r["boxes"]), json.loads(r["crop"]),
                                                  settings)
    return best


def _person_axes(ids: list[int], people: dict[int, dict]) -> dict[str, np.ndarray]:
    """shot, facing (pose.facing_evidence) and exposure v2 per photo."""
    from . import pose, regions, search

    def read(space, model):
        refs, matrix = search.region_matrix(space, model, scope=regions.SCOPE_POSE_INSTANCE)
        return {int(r): matrix[i] for i, r in enumerate(refs)}
    stored_tables = ((read(regions.COVER_SPACE_SAM2, regions.COVER_MODEL_SAM2), regions.COVER_PARTS_SAM2),
                     (read(regions.COVER_SPACE, regions.COVER_MODEL), regions.COVER_PARTS))
    shot = np.full(len(ids), np.nan)
    facing = np.full(len(ids), np.nan)
    exposure = np.full(len(ids), np.nan)
    for k, image_id in enumerate(ids):
        p = people.get(image_id)
        if p is None:
            continue
        s = shot_scale(p["kp"], p["bbox"], p["aspect"])
        if s is not None:
            shot[k] = s
        kp = p["kp"].astype(np.float64)
        geometry = pose.classify_orientation(kp[:, 2], kp2d=kp[:, :2], aspect=p["aspect"])
        facing[k] = pose.facing_evidence(geometry, p["kp"][:, 2], p["boxes"])[0]
        skin: dict[str, float] = {}
        for table, parts in stored_tables:
            vec = table.get(p["instance"])
            if vec is None or len(vec) != 2 * len(parts):
                continue
            skin = {part: float(vec[parts.index(part)]) for part in EXPOSURE_REGIONS
                    if float(vec[len(parts) + parts.index(part)]) >= 0.5}
            break
        exposure[k] = exposure_value(region_coverage(p["boxes"]), skin)
    return {"shot": shot, "facing": facing, "exposure": exposure}


def _clip_rows(ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The primary CLIP/SigLIP model's unit vectors aligned to `ids`."""
    from . import models, search
    c_ids, c_matrix = search.embedding_matrix(models.primary_model())
    has = np.zeros(len(ids), dtype=bool)
    if not len(c_ids) or not ids:
        return np.zeros((len(ids), 1), dtype=np.float32), has
    at = {int(i): r for r, i in enumerate(c_ids)}
    clip = np.zeros((len(ids), c_matrix.shape[1]), dtype=np.float32)
    for k, image_id in enumerate(ids):
        r = at.get(image_id)
        if r is not None:
            clip[k] = c_matrix[r]
            has[k] = True
    clip[has] /= np.linalg.norm(clip[has], axis=1, keepdims=True) + 1e-12
    return clip, has


def _build_library() -> _Library:
    from . import search
    ids, matrix = search.embedding_matrix(SIMILARITY_MODEL)
    colors = {}
    keep = []
    for r, image_id in enumerate(ids):
        c = _color(int(image_id))
        if c is not None:
            colors[int(image_id)] = c
            keep.append(r)
    ids = [int(ids[r]) for r in keep]
    if ids:
        dino = matrix[keep].astype(np.float32)
        dino /= np.linalg.norm(dino, axis=1, keepdims=True) + 1e-12
    else:
        dino = np.zeros((0, 1), dtype=np.float32)
    raw = {"brightness": np.array([colors[i][0] for i in ids], dtype=np.float64),
           "warmth": np.array([colors[i][1] for i in ids], dtype=np.float64)}
    people = _main_people(ids)
    raw.update(_person_axes(ids, people))
    focal = {img_id: person_focal(p["kp"], p["bbox"]) for img_id, p in people.items()}
    names = {
        int(r["id"]): util.basename(r["path"])
        for r in db.query("SELECT id, path FROM images WHERE missing = 0")
    }
    clip, has_clip = _clip_rows(ids)
    pct = {k: (signed_percentiles(v) if k == "facing" else percentiles(v)) for k, v in raw.items()}
    return _Library(ids, {i: r for r, i in enumerate(ids)}, dino, pct, clip, has_clip, focal, names)


def library() -> _Library:
    global _lib, _lib_key
    with _lib_lock:
        key = _fingerprint()
        if _lib is None or key != _lib_key:
            built = _build_library()
            built.cache_key = key
            _lib = built
            _lib_key = key
            with _maps_lock:
                _maps.clear()
        return _lib


# ---------------------------------------------------------------------------
# one map around one centre
# ---------------------------------------------------------------------------

def _select(center: int, pool: np.ndarray, score: np.ndarray, dx: np.ndarray, dy: np.ndarray,
            dino: np.ndarray, count: int, seeds: list[int], dedupe: float = DEDUPE) -> dict:
    """Pick one layer's photos: per quadrant best-first, with cross-quadrant deduplication."""
    cap = quadrant_cap(count, CAP)
    quad = quadrant_of(dx[pool], dy[pool])
    seed_arr = np.asarray(seeds, dtype=np.int64)
    m_sorted, chosen, available = [], [], []
    for q in range(4):
        m = pool[quad == q]
        m = m[np.argsort(-score[m], kind="stable")]
        m_sorted.append(m)
        kept, avail = dedupe_ranked(m, dino, dedupe, cap or len(m), seed_arr)
        chosen.append(kept)
        available.append(avail)
    quotas = allocate_quotas(available, count, cap)
    by_q = [m[:n] for m, n in zip(chosen, quotas)]

    if dedupe > 0:
        candidates = []
        for q, arr in enumerate(by_q):
            for r in arr:
                candidates.append((float(score[r]), q, int(r)))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        ref = dino[seed_arr] if len(seed_arr) else np.zeros((0, dino.shape[1]), dino.dtype)
        seen = {int(r) for _, _, r in candidates}
        kept_q: list[list[int]] = [[] for _ in range(4)]
        for _, q, r in candidates:
            if len(ref) and float(np.max(ref @ dino[r])) >= dedupe:
                continue
            kept_q[q].append(r)
            ref = np.vstack([ref, dino[r][None, :]])

        for q in range(4):
            need = quotas[q]
            if len(kept_q[q]) >= need:
                continue
            for r_np in m_sorted[q]:
                r = int(r_np)
                if r in seen:
                    continue
                seen.add(r)
                if len(ref) and float(np.max(ref @ dino[r])) >= dedupe:
                    continue
                kept_q[q].append(r)
                ref = np.vstack([ref, dino[r][None, :]])
                if len(kept_q[q]) >= need:
                    break
            else:
                available[q] = len(kept_q[q])

        by_q = [np.asarray(k, dtype=np.int64) for k in kept_q]
        quotas = [len(k) for k in kept_q]
        available = [max(a, f) for a, f in zip(available, quotas)]

    return {"center": center, "by_q": by_q, "fill": quotas, "available": available}


def _place_layer(sel: dict, sims: np.ndarray, dx: np.ndarray, dy: np.ndarray, g: int,
                 prev_rc: dict[int, tuple[float, float]] | None,
                 anchor: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cells for one layer. Radius by radial_key (axes mostly, similarity to the
    layer's anchor a little); a layer's anchor always sits nearest the centre."""
    rows = np.concatenate([[sel["center"]]] + [np.asarray(m, dtype=np.int64) for m in sel["by_q"]]
                          ).astype(np.int64)
    key = np.zeros(len(dx))
    key[rows[1:]] = radial_key(sims[rows[1:]], dx[rows[1:]], dy[rows[1:]], RADIAL_SIM)
    if anchor is not None and anchor != sel["center"]:
        key[anchor] = np.inf
        if prev_rc is not None and int(anchor) in prev_rc:
            prev_rc = {k: v for k, v in prev_rc.items() if k != int(anchor)}
    members, start = [], 1
    for m in sel["by_q"]:
        members.append(np.arange(start, start + len(m)))
        start += len(m)
    cells, _ = place(dx[rows], dy[rows], key[rows], members, g, prev_rc=prev_rc, keys=rows)
    cells[0] = (g // 2) * g + g // 2
    return rows, cells


def _layer_out(lib: _Library, rows: np.ndarray, cells: np.ndarray, g: int, sel: dict,
               anchor: int, sims_anchor: np.ndarray) -> dict:
    mid = g // 2
    r, col = np.divmod(cells, g)
    tiles = [[lib.ids[int(row)], int(cc - mid), int(mid - rr)] for row, rr, cc in zip(rows, r, col)]
    best, start = [], 1
    for n in sel["fill"]:
        part = rows[start:start + n]
        best.append(round(float(np.max(sims_anchor[part])), 3) if n else None)
        start += n
    return {"anchor": lib.ids[anchor], "tiles": tiles, "fill": sel["fill"],
            "available": sel["available"], "best_sim": best}


def _view(cell_lists: list[np.ndarray], g: int) -> dict:
    """The stage in tile coordinates: left / top edge and side (dx right, dy up)."""
    # Omit outer padding so thumbnails render larger.
    r0, c0, span = view_box([c.tolist() for c in cell_lists], g, pad=0)
    mid = g // 2
    return {"left": c0 - mid - 0.5, "top": mid - r0 + 0.5, "span": span}


def build(image_id: int, map_key: str = "light", count: int = DEFAULT_COUNT,
          dedupe: float = DEDUPE) -> dict:
    if map_key not in MAPS:
        raise ValueError(i18n.tr("map 必須是 light、facing 或 coverage"))
    count = int(min(MAX_COUNT, max(MIN_COUNT, count)))
    dedupe = round(float(min(MAX_DEDUPE, max(MIN_DEDUPE, dedupe))), 3)
    lib = library()
    lib_key = getattr(lib, "cache_key", None)
    if lib_key is None:
        with _lib_lock:
            lib_key = _lib_key if _lib is lib else id(lib)
    ck = (lib_key, image_id, map_key, count, dedupe)
    with _maps_lock:
        if ck in _maps:
            _maps.move_to_end(ck)
            return _maps[ck]
    out = _build(lib, image_id, map_key, count, dedupe=dedupe)
    with _maps_lock:
        _maps[ck] = out
        while len(_maps) > _MAPS_CACHE:
            _maps.popitem(last=False)
    return out


def _tiles_info(lib: _Library, layers: list[dict], xk: str, yk: str, lk: str | None) -> dict[str, dict]:
    xp, yp = lib.pct[xk], lib.pct[yk]
    lp = lib.pct.get(lk) if lk else None
    info: dict[str, dict] = {}
    for layer in layers:
        for tile in layer["tiles"]:
            img_id = int(tile[0])
            key = str(img_id)
            if key in info:
                continue
            row = lib.row_of[img_id]
            entry: dict[str, object] = {
                "x": round(float(xp[row]), 3),
                "y": round(float(yp[row]), 3),
            }
            if lp is not None and not np.isnan(lp[row]):
                entry["layer"] = round(float(lp[row]), 3)
            if lib.focal and img_id in lib.focal:
                fx, fy = lib.focal[img_id]
                entry["fx"] = fx
                entry["fy"] = fy
            if lib.names and img_id in lib.names:
                entry["name"] = lib.names[img_id]
            info[key] = entry
    return info


def _build(lib: _Library, image_id: int, map_key: str, count: int, dedupe: float = DEDUPE) -> dict:
    xk, yk, lk = MAPS[map_key]
    base = {"map": map_key, "center": image_id, "count": count, "dedupe": dedupe,
            "layers_n": LAYERS if lk else 1,
            "even": count // 4, "cap": quadrant_cap(count, CAP)}
    c = lib.row_of.get(image_id)
    if c is None:
        return {**base, "unavailable": i18n.tr("這張照片還沒有視覺向量或縮圖。")}
    lacking = [k for k in (xk, yk, lk) if k and np.isnan(lib.pct[k][c])]
    if lacking:
        return {**base, "unavailable": i18n.tr(_MISSING[lacking[0]])}
    xp, yp = lib.pct[xk], lib.pct[yk]
    ok = ~np.isnan(xp) & ~np.isnan(yp)
    if lk:
        ok &= ~np.isnan(lib.pct[lk])
    ok[c] = False
    pool = np.flatnonzero(ok)
    dino = lib.dino
    sims_c = lib.sims(c)
    pct_c = {"x": round(float(xp[c]), 3), "y": round(float(yp[c]), 3)}
    dx_c, dy_c = xp - xp[c], yp - yp[c]

    if lk is None:
        sel = _select(c, pool, sims_c, dx_c, dy_c, dino, count, [c], dedupe=dedupe)
        g = grid_side(sel["fill"])
        rows, cells = _place_layer(sel, sims_c, dx_c, dy_c, g, None)
        layer = _layer_out(lib, rows, cells, g, sel, c, sims_c)
        layers_out = [layer]
        return {**base, "layered": False, "home": 0, "center_pct": pct_c,
                "view": _view([cells], g), "layers": layers_out,
                "info": _tiles_info(lib, layers_out, xk, yk, lk)}

    lp = lib.pct[lk]
    pct_c["layer"] = round(float(lp[c]), 3)
    levels = np.linspace(0, 1, LAYERS)
    half = 0.5 / (LAYERS - 1)
    home = int(np.argmin(np.abs(levels - lp[c])))
    # Near-duplicates of the center (bursts) cannot anchor a layer: _select would dedupe them away.
    distinct = pool[(dino @ dino[c])[pool] < dedupe] if dedupe > 0 else pool
    anchors = [c if i == home else layer_anchor(c, distinct if len(distinct) else pool, lp,
                                                 float(lv), half, sims_c)
               for i, lv in enumerate(levels)]
    sels, anchor_sims = [], []
    for i, (a, lv) in enumerate(zip(anchors, levels)):
        sims_a = sims_c if a == c else lib.sims(a)
        layer_rows = layer_pool(pool, lp, float(lv), BAND, count)
        score = layer_scores(sims_a, lp, float(lv), BETA)
        if a != c:
            # Keep the clicked photo pinned at center; place this layer's anchor closest to it.
            layer_rows = np.union1d(layer_rows, [a])
            score = score.copy()
            score[a] = np.inf
        sels.append(_select(c, layer_rows, score, dx_c, dy_c, dino, count, [c], dedupe=dedupe))
        anchor_sims.append(sims_a)
    g = max(grid_side(s["fill"]) for s in sels)        # keep scale fixed when scrubbing layers
    order = [home] + [i for d in range(1, LAYERS) for i in (home - d, home + d) if 0 <= i < LAYERS]
    placed: list[tuple[np.ndarray, np.ndarray] | None] = [None] * LAYERS
    layers: list[dict | None] = [None] * LAYERS
    for i in order:
        prev_rc = None
        if i != home:
            p_rows, p_cells = placed[i + 1 if i < home else i - 1]
            prev_rc = {int(r): divmod(int(cell), g) for r, cell in zip(p_rows, p_cells)}
        sims_a = anchor_sims[i]
        rows, cells = _place_layer(sels[i], sims_a, dx_c, dy_c, g, prev_rc, anchors[i])
        placed[i] = (rows, cells)
        chosen = rows[1:]
        anchor_row = anchors[i] if int(anchors[i]) in {int(r) for r in rows} else int(rows[0])
        layer = _layer_out(lib, rows, cells, g, sels[i], anchor_row, sims_a)
        layer.update({
            "level": round(float(levels[i]), 3),
            "anchor_sim": round(float(sims_c[anchor_row]), 3),
            "range": ([round(float(lp[chosen].min()), 3), round(float(lp[chosen].max()), 3)]
                      if len(chosen) else None),
        })
        layers[i] = layer
    top = pool[np.argsort(-sims_c[pool], kind="stable")[:HISTO_TOP]]
    histo = [int(np.sum(np.abs(lp[top] - lv) <= half)) for lv in levels]
    return {**base, "layered": True, "home": home, "center_pct": pct_c, "histo": histo,
            "view": _view([cells for _, cells in placed], g), "layers": layers,
            "info": _tiles_info(lib, layers, xk, yk, lk)}


# ---------------------------------------------------------------------------
# where to start
# ---------------------------------------------------------------------------

def start(lucky: bool = False, exclude: int | None = None) -> dict:
    """The first centre: the most recently opened photo the light map can answer
    for (it has a person and an exposure value); else, or when `lucky`, a random one."""
    from . import media_views
    lib = library()
    xk, yk, lk = MAPS["light"]
    good = np.flatnonzero(~np.isnan(lib.pct[xk]) & ~np.isnan(lib.pct[yk]) & ~np.isnan(lib.pct[lk]))
    if not len(good):
        return {"center": None, "source": None,
                "message": i18n.tr("圖庫裡還沒有能畫地圖的照片:需要有人物、而且量得到穿著程度。")}
    good_ids = {lib.ids[r] for r in good}
    if not lucky:
        for row in media_views.recent_engagement(200):
            if row["media"] == "image" and int(row["media_id"]) in good_ids:
                image_id = int(row["media_id"])
                return {"center": {"id": image_id, "name": _name(image_id)},
                        "source": "viewed", "viewed_at": row["last_at"]}
    choices = [i for i in good_ids if i != exclude] or list(good_ids)
    image_id = random.choice(choices)
    return {"center": {"id": image_id, "name": _name(image_id)}, "source": "lucky"}


def _name(image_id: int) -> str | None:
    rows = db.query("SELECT path FROM images WHERE id = ?", (image_id,))
    if not rows:
        return None
    return util.basename(rows[0]["path"])


def warm() -> None:
    """Build the library once in the background (app start)."""
    import logging
    try:
        library()
    except Exception:
        logging.getLogger(__name__).exception("axis map warm-up failed")
    finally:
        db.close_current_thread()
