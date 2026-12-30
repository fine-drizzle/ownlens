"""Region-scoped embedding spaces — the axes of the visual neighborhood.

"Find similar" is underdetermined: the user may mean similar pose, similar
clothing, similar scene, similar interaction, or similar overall look. Instead
of one mysterious similarity score, each of those is its own vector space and
the UI says which direction it is moving in.

This module owns the *derivation* of those vectors from an image plus the pose
detector's output, and their storage in the single `region_embeddings` table
(scope, ref_id, space, model). Ranking lives in search.py; the background job
lives in indexer.py.

Implemented so far: **scene**, **clothing**, **interaction** (stage 4a) and
**exposure** — how covered each body region is, because "similar
clothing" collapses into "similar amount of skin" exactly when someone is
wearing very little. NudeNet's covered/exposed boxes answer for the torso and
hips; arms and lower legs, which it has no class for, keep the original
measurement — the share of sampled pixels that is not this person's own skin. A scene vector must not contain the
people, so the person patches are dropped at the feature level — masked
average pooling over DINOv2's patch tokens, from the same forward pass that
produces the whole-frame vector. Filling the person boxes with blur or a mean
color instead (the obvious approach) paints a rectangle into the pixels, and
DINO reads that rectangle as structure: "similar scene" quietly degenerates
into "similar person layout".
"""
import base64
import io
import json

import numpy as np
from PIL import Image

from . import axes as axis_registry, db, licenses, util, visual_model
from .i18n import N_, tr

SCOPE_IMAGE = "image"
SCOPE_POSE_INSTANCE = "pose_instance"
# One person in one sampled video frame. Same shape as SCOPE_POSE_INSTANCE and
# addressed the same way (ref_id = video_pose_instances.id) — which is only safe
# because `forget_video_frame_instances` runs before every re-detection of a
# frame's poses. Those rows are DELETEd and reinserted with new ids on every
# rescan, and region_embeddings.ref_id carries no foreign key.
SCOPE_VIDEO_POSE_INSTANCE = "video_pose_instance"
SCENE_SPACE = "scene_dino_patch"          # never comparable to the CLS space
# The SAM2-silhouette scene space. A separate space, not a new revision of the
# one above: the two are built from different masks and a query answered from a
# mixture of them would be silently wrong. Nothing reads or writes it yet — the
# backfill that fills it is the next slice.
SCENE_SPACE_SAM2 = "scene_dino_patch_sam2"

# Clothing is stored per person (scope=pose_instance), split into upper and
# lower body, in three families that answer different questions:
#   dino  — how the garment looks (cut, texture, folds)
#   clip  — what it would be called ("black dress", "denim jacket")
#   color — the actual hue histogram, because both embeddings are unreliable at
#           exactly the distinction the user cares about most: black vs navy.
CLOTH_PARTS = ("upper", "lower")
CLOTH_FAMILIES = ("dino", "clip", "color")
# Shape of the joint-less fallback crop (see body_boxes). A torso is about
# 0.3–0.4 of standing height; a person box wider than 0.8 of its own height is
# not one standing person, and no vertical split of it means anything.
FALLBACK_TORSO_WIDTH = 0.38
FALLBACK_MAX_ASPECT = 0.8
COLOR_MODEL = "hsv-mask-16-8-8-v1"        # mask-aware algorithm, not a checkpoint
# Rank-level weights when the three families are combined (search.py does the
# fusion; the numbers live here next to the vectors they describe).
CLOTH_FAMILY_WEIGHTS = {"dino": 0.50, "clip": 0.40, "color": 0.10}
# How much a garment crop is worth as evidence *about a garment*, taken from
# the exposure axis: a crop of a bare torso says a great deal about the body
# and almost nothing about what is worn, so it must not carry the same weight
# as a crop of a jacket. Both numbers are starting points.
#   MIN  a floor, so that comparing two bare torsos still degenerates to the
#        old unweighted average instead of dividing by zero.
#   LOW  below this the axis says out loud that it is ranking skin, not cloth.
CLOTH_MIN_CONFIDENCE = 0.05
CLOTH_LOW_CONFIDENCE = 0.35
# The SAM2 silhouette is a person mask, not a clothing parser.  Colour is the
# family most easily dominated by the bare waist/thigh pixels that remain
# inside it, so its mask carries one *soft* reliability weight: the original
# NudeNet covered box is the high-confidence core; pixels added only by
# genital-box -> hip expansion still vote, but less.
#
# Recipe v3 also softened pixels close to the person's face chroma.  Removed
# in v4 (2026-09-30): in practice it misjudged beige/brown cloth and shadowed
# skin often enough that the preview kept greying out the wrong pixels.  Inside
# the silhouette every pixel now counts; telling skin from cloth is left to the
# exposure-axis coverage weighting in search.py.
CLOTH_COLOR_EXPANDED_WEIGHT = 0.35
# A low-coverage query also reduces the colour family's RRF route weight.  The
# candidate-side reliability is applied before ranking in search.py.
CLOTH_COLOR_MIN_ROUTE_SCALE = 0.15

# Interaction, stage 4a: the *cheapest* thing that could work — one DINO
# vector over the union box of the closest pair of people in the frame. No
# pair table and no geometry descriptor yet, deliberately: RTMPose is top-down,
# so the tighter the interaction the less trustworthy the per-person skeletons
# are, and building a 300-d pair descriptor first would be polishing a bad
# input. 4b only happens if evaluation shows this baseline is insufficient.
PAIR_SPACE = "pair_union_dino"

# Exposure: how much of the body is covered by *something*, measured
# rather than learned. The clothing axis fails exactly where it matters most —
# when someone wears very little, DINO(person crop) is encoding skin and body
# shape, so two photos of quite different outfits look identical to it, and
# "same clothes" quietly becomes "same amount of bare skin". This axis answers
# the smaller question honestly, and needs no checkpoint at all: the reference
# skin tone comes from the person's own face.
#
# The vector is 4 covered-fractions followed by 4 present flags, one per body
# region. The flags are not redundant with a 0.0 ratio: "this arm is bare" and
# "no arm was measurable" must never average together, and a distance that
# cannot tell them apart would rank every cropped-off body as naked.
COVER_SPACE = "cloth_coverage"
COVER_MODEL = "nudenet-parts+skin-ycbcr-v2"   # NudeNet's boxes, skin ratio elsewhere
COVER_PARTS = ("upper", "arms", "lower", "legs")
COVER_DIM = 2 * len(COVER_PARTS)
# Which NudeNet parts answer for which region, and how much each counts
# towards its region's covered share (exposure v2, 2026-10-04: the breast
# decides the torso and the belly only leans on it). Arms and legs are absent
# on purpose: NudeNet has no class for them, so they stay on the skin ratio.
NUDENET_REGIONS = {"upper": {"breast": 1.0, "belly": 0.4},
                   "lower": {"genitalia": 1.0, "buttocks": 0.8, "anus": 1.0}}
# The SAM2 silhouette version of the same axis (arms and lower legs are
# excluded from exposure scoring). Two regions only — torso and
# hips/thighs, the two NudeNet has classes for — so the vector is 2 ratios + 2
# flags. Where NudeNet boxed the region its judgement stands; elsewhere the
# skin ratio is measured only on pixels inside this person's own silhouette,
# which is what removes the "background counted as garment" error. Its own
# space and model name: the box version keeps serving until the user switches.
COVER_SPACE_SAM2 = "cloth_coverage_sam2"
COVER_MODEL_SAM2 = "nudenet-parts+skin-ycbcr-sam2-v1"
COVER_PARTS_SAM2 = ("upper", "lower")
COVER_DIM_SAM2 = 2 * len(COVER_PARTS_SAM2)
EXPOSURE_SAM2_LABEL = N_("穿著程度・SAM2 人物輪廓(只評軀幹與臀腿,膚色只在輪廓內取樣)")

AXIS_SCENE = "scene"
AXIS_CLOTHING = "clothing"
AXIS_INTERACTION = "interaction"
AXIS_EXPOSURE = "exposure"
# The SAM2 silhouette rebuild of the scene axis. Deliberately NOT in
# ALL_AXES: it needs a 177 MB download the other axes do not, so "backfill
# everything" must not start failing on a machine without SAM2 weights.
# It is requestable by name, and reported separately in status().
AXIS_SCENE_SAM2 = "scene_sam2"
# The clothing axis with each NudeNet garment box intersected with that
# person's own SAM2 silhouette (uses SAM2 only, not SAM3). This
# removes background. DINO/CLIP still see bare skin inside the silhouette;
# recipe v2 separately gives face-like pixels and hip-expansion-only pixels a
# smaller vote in the colour histogram. Same opt-in rule as the scene rebuild.
AXIS_CLOTHING_SAM2 = "clothing_sam2"
# SAM2 silhouette version of exposure (COVER_SPACE_SAM2): torso and hips/thighs,
# with skin tone sampled only inside the person silhouette.
AXIS_EXPOSURE_SAM2 = "exposure_sam2"
ALL_AXES = axis_registry.region_axes(sam2=False)
DEFAULT_AXES = tuple(axis for axis in ALL_AXES if axis != AXIS_INTERACTION)
OPTIONAL_AXES = axis_registry.region_axes(sam2=True)
# Axes that cannot run without the SAM2 checkpoint on disk.
SAM2_AXES = OPTIONAL_AXES
REQUESTABLE_AXES = ALL_AXES + OPTIONAL_AXES
# artifact_status.artifact for the per-image outcome of the silhouette pass.
SCENE_SAM2_ARTIFACT = "scene_sam2"
CLOTHING_SAM2_ARTIFACT = "clothing_sam2"
EXPOSURE_SAM2_ARTIFACT = "exposure_sam2"
# Recipes: which mask a vector was pooled under. "box" is every vector built
# before SAM2 existed and keeps its original space names, so nothing already
# stored is renamed or rewritten.
RECIPE_BOX = "box"
RECIPE_SAM2 = "sam2"
RECIPES = (RECIPE_BOX, RECIPE_SAM2)
# Axes that need no model weights. Everything else in this module is gated on
# DINOv2 being on; this one is arithmetic over pixels, so the backfill job must
# not refuse to run it just because the visual model is off.
MODEL_FREE_AXES = (AXIS_EXPOSURE,)
# Axes that need no DINOv2 (the SAM2 exposure axis needs SAM2 and nothing else),
# so "DINOv2 is off" must not stop them and a run of only these loads no DINO.
DINO_FREE_AXES = axis_registry.dino_free_axes()
# Axes currently supported on sampled video frames — computed together in one
# decode (index_video_frame_axes).
VIDEO_FRAME_AXES = axis_registry.video_frame_axes(sam2=False)
# The SAM2 rebuilds on frames (plan §4 P3): same rules and same spaces as the
# photo side, so a frame and a photo rank against each other. Opt-in for the
# same reason as on photos — the sampler never runs them, only a backfill that
# names them.
VIDEO_FRAME_SAM2_AXES = axis_registry.video_frame_axes(sam2=True)
VIDEO_REQUESTABLE_AXES = VIDEO_FRAME_AXES + VIDEO_FRAME_SAM2_AXES
VIDEO_DINO_FREE_AXES = axis_registry.dino_free_axes(video_only=True)
# Image-scoped spaces. The SAM2 scene space is one of them: once the user
# switches the scene axis, /api/similar?space=scene reads it.
ALL_SPACES = (SCENE_SPACE, SCENE_SPACE_SAM2, PAIR_SPACE)

# Wording for the axes that are one image-scoped space, so search.py can talk
# about them without a chain of if-branches. `axis` is what coverage is
# measured against: how many photos this axis has *looked at*, never how many
# vectors came out of it — most photos legitimately have no pair, and plenty
# have no scene, so a vector-based coverage number would report a finished
# index as 5% built.
SPACE_WORDING = {
    SCENE_SPACE: {
        "axis": AXIS_SCENE,
        "noun": N_("場景"),
        "no_vector": N_("這張圖沒有場景向量:可能還沒建索引,或畫面幾乎被人物填滿。"),
        # Used when this image is already indexed: avoids claiming it may be
        # unindexed or hinting at a button that does not exist in the panel.
        "no_vector_done": N_("這張圖沒有場景向量:畫面幾乎被人物填滿,沒有可比的背景。"),
    },
    SCENE_SPACE_SAM2: {
        "axis": AXIS_SCENE_SAM2,
        "noun": N_("場景"),
        "no_vector": N_("這張圖沒有場景向量(SAM2 輪廓版):可能還沒建索引,或畫面幾乎被人物填滿。"),
        "no_vector_done": N_("這張圖沒有場景向量(SAM2 輪廓版):扣掉人物輪廓後沒有足夠的背景可比。"),
    },
    PAIR_SPACE: {
        "axis": AXIS_INTERACTION,
        "noun": N_("互動"),
        "no_vector": N_("這張圖沒有互動向量:畫面裡沒有兩個夠近、夠可信的人物。"),
        "no_vector_done": N_("這張圖沒有互動向量:畫面裡沒有兩個夠近、夠可信的人物。"),
    },
}


# What each axis can say about itself when its index is finished but thin.
# Keyed by axis (not space) because clothing has six spaces and one voice.
AXIS_REACH_WORDING = axis_registry.region_reach_wording()

# Below this share of the eligible library an axis is "narrow": it works, it is
# finished, and it simply does not reach most photos. A starting point, not a
# measured constant — adjust once real libraries have numbers.
NARROW_REACH = 0.30


def cloth_space(part: str, family: str, recipe: str = RECIPE_BOX) -> str:
    """The space one clothing family lives in under one recipe.

    The box recipe keeps the historical names (``cloth_upper_dino``); the SAM2
    recipe gets a suffix. A new recipe is a new space, never a new revision of
    an old one: vectors pooled under different masks are not comparable, and
    the old ones must keep serving search until the switch (plan §3.3).
    """
    if recipe not in RECIPES:
        raise ValueError(f"unknown clothing recipe: {recipe!r}")
    base = f"cloth_{part}_{family}"
    return base if recipe == RECIPE_BOX else f"{base}_{recipe}"


# The SAM2 recipe does not split the body (recipe v5, 2026-09-30): one crop
# per person, the whole silhouette cut out of the background, skin and cloth
# alike.  The user wanted to see how plain "same-looking person, background
# removed" compares with the garment crops before investing more in telling
# skin from cloth.
CLOTH_PERSON_PART = "person"


def cloth_parts(recipe: str = RECIPE_BOX) -> tuple[str, ...]:
    """The crops one recipe stores per person: upper/lower, or the whole person."""
    return (CLOTH_PERSON_PART,) if recipe == RECIPE_SAM2 else CLOTH_PARTS


CLOTH_SPACES = tuple(cloth_space(p, f) for p in CLOTH_PARTS for f in CLOTH_FAMILIES)
CLOTH_SAM2_SPACES = tuple(cloth_space(p, f, RECIPE_SAM2)
                          for p in cloth_parts(RECIPE_SAM2) for f in CLOTH_FAMILIES)

# Above this share of foreground patches the remaining background is a few
# stray cells — a close-up, not a scene. Storing a vector for it would inject
# noise into every scene ranking, so the image simply has no scene vector.
MAX_FOREGROUND_FRACTION = 0.85
# A crop smaller than this (in pixels, either side) carries no garment detail —
# a distant bystander, or a torso that is mostly out of frame.
MIN_CROP_SIDE = 24
COLOR_BINS = (16, 8, 8)                   # H, S, V
# Two people count as "a pair" when the gap between their boxes is at most this
# fraction of their mean size, on both axes. Overlapping boxes have gap 0; two
# people at opposite ends of a group shot are not interacting and get no vector.
MAX_PAIR_GAP = 0.5


# ---------- geometry: bbox (original image) -> patch grid cells ----------

def foreground_mask(bboxes: list[list[float]], geometry: dict,
                    size: tuple[int, int]) -> np.ndarray:
    """Boolean (gh, gw) grid marking cells covered by a person box.

    ``bboxes`` are normalized [x0,y0,x1,y1] in the *original* image (what
    pose_instances stores) and ``size`` is that image's (width, height). The
    processor resized (shortest edge, aspect preserved) and then center-cropped
    before the model saw the pixels, so a box has to walk through both steps:

        resized:  W' = W · S/min(W,H)          H' = H · S/min(W,H)
        crop:     left = (W' − crop_w)/2       top = (H' − crop_h)/2
        cell:     x_cell = (x·W' − left) / crop_w

    A cell counts as foreground when its *center* falls inside a box; counting
    any overlap instead would mask whole rows for a box that barely clips them.
    Parts of a box that the center crop threw away simply fall outside the grid.
    """
    gh, gw = geometry["grid"]
    mask = np.zeros((gh, gw), dtype=bool)
    if not bboxes:
        return mask

    width, height = float(size[0]), float(size[1])
    if width <= 0 or height <= 0:
        return mask
    patch = geometry["patch"]
    pixel_h, pixel_w = geometry.get("pixel_hw", (gh * patch, gw * patch))
    shortest = geometry.get("shortest_edge") if geometry.get("do_resize", True) else None
    resize_h, resize_w = geometry.get("resize_hw", (None, None))
    if shortest:
        scale = float(shortest) / min(width, height)
        resized_w, resized_h = width * scale, height * scale
    elif resize_h and resize_w:
        resized_w, resized_h = float(resize_w), float(resize_h)   # aspect not preserved
    else:
        resized_w, resized_h = float(pixel_w), float(pixel_h)
    if geometry.get("do_center_crop", True):
        crop_h, crop_w = geometry["crop_hw"]
    else:
        crop_h, crop_w = resized_h, resized_w
    crop_h, crop_w = float(crop_h), float(crop_w)
    left, top = (resized_w - crop_w) / 2.0, (resized_h - crop_h) / 2.0

    col_centers = (np.arange(gw) + 0.5) / gw
    row_centers = (np.arange(gh) + 0.5) / gh
    for x0, y0, x1, y1 in bboxes:
        cx0 = (x0 * resized_w - left) / crop_w
        cx1 = (x1 * resized_w - left) / crop_w
        cy0 = (y0 * resized_h - top) / crop_h
        cy1 = (y1 * resized_h - top) / crop_h
        cols = (col_centers >= cx0) & (col_centers <= cx1)
        rows = (row_centers >= cy0) & (row_centers <= cy1)
        mask |= np.outer(rows, cols)
    return mask


def scene_vector_from_coverage(patches: np.ndarray, coverage: np.ndarray
                               ) -> tuple[np.ndarray | None, dict]:
    """Scene vector from a *soft* person-coverage grid, plus why, if not.

    The silhouette version of :func:`scene_vector`. ``coverage`` is what
    ``visual_model.patch_coverage`` returns for the union of person
    silhouettes: the untruncated share of each patch cell the people occupy.
    Background weight is its exact complement, so a cell 30% covered by a
    person votes at 0.7 rather than being rounded to "person" or "clean".

    Two invariants make this different from thresholding first:

    * the foreground fraction is measured **before** any cut, so the 85% rule
      judges real occupancy rather than the occupancy that survived a cut;
    * ``1 - coverage`` is an arithmetic complement, which it stops being the
      moment a threshold has zeroed small values (plan §2.4).

    Returns ``(vector, info)``. ``vector`` is ``None`` whenever there is not
    enough background to describe, and ``info["reason"]`` says which case it
    was — callers must record that rather than silently skipping the image.
    """
    gh, gw, dim = patches.shape
    coverage = np.clip(np.asarray(coverage, dtype=np.float32), 0.0, 1.0)
    if coverage.shape != (gh, gw):
        raise ValueError(f"coverage {coverage.shape} does not match grid {(gh, gw)}")
    foreground = float(coverage.mean())
    info = {"foreground_fraction": round(foreground, 4), "reason": None}
    if foreground > MAX_FOREGROUND_FRACTION:
        info["reason"] = "people_fill_frame"
        return None, info
    weights = 1.0 - coverage
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        info["reason"] = "no_background_patches"
        return None, info
    pooled = (patches.reshape(gh * gw, dim)
              * weights.reshape(gh * gw, 1)).sum(axis=0) / total
    norm = float(np.linalg.norm(pooled))
    if not np.isfinite(norm) or norm <= 0:
        info["reason"] = "degenerate_vector"
        return None, info
    info["background_weight"] = round(total / float(gh * gw), 4)
    return util.l2_normalize(pooled).astype(np.float32), info


def scene_vector(patches: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Masked average pool over the patch grid, L2-normalized.

    ``None`` means "this image has no usable scene": the people fill it. An
    image with no detected people pools every patch, which keeps every scene
    vector in the same distribution (pooled patches), never mixing in a CLS
    vector — those are different spaces and must never be compared.
    """
    gh, gw, dim = patches.shape
    foreground = float(mask.sum()) / float(gh * gw)
    if foreground > MAX_FOREGROUND_FRACTION:
        return None
    keep = ~mask
    if not keep.any():
        return None
    pooled = patches.reshape(gh * gw, dim)[keep.reshape(-1)].mean(axis=0)
    norm = float(np.linalg.norm(pooled))
    if not np.isfinite(norm) or norm <= 0:
        return None
    return util.l2_normalize(pooled).astype(np.float32)


# ---------- clothing: body crops from the pose keypoints ----------

def _visible(kp: np.ndarray, index: int, threshold: float) -> bool:
    return bool(kp[index][2] >= threshold)


def body_boxes(kp2d: np.ndarray, bbox: list[float] | None,
               threshold: float,
               aspect: float = 1.0) -> dict[str, tuple[float, float, float, float]]:
    """Normalized [x0,y0,x1,y1] crops for the upper and lower body.

    Derived from the Halpe-26 keypoints the pose pass already stored — no
    clothing segmentation model. Upper runs shoulders → hips, lower hips →
    knees (ankles when the knees are missing), each widened sideways because
    a garment is wider than the skeleton it hangs on. Elbows and wrists are
    deliberately absent, so an outstretched arm cannot drag the crop sideways.

    When the joints are missing or too uncertain, fall back to splitting the
    person box vertically — but **not** to its full width. The box is a person
    *detection*, so it contains the limbs: arms out sideways make it nearly as
    wide as the person is tall, and "the middle 40% of that box" is then mostly
    background. The fallback therefore derives its width from the box's height
    (a torso is roughly 0.3–0.4 of standing height) around the box's centre,
    and refuses to run at all when the box is too wide to be one standing
    person (`FALLBACK_MAX_ASPECT`) — arms out, seated behind a desk, or two
    people caught in one box. With neither joints nor a usable box, the part is
    skipped: a wrong crop is worse than a missing one, because it would
    silently teach "similar clothing" to match the background or another
    person's limbs. Exposure's `cover_segments` refuses this fallback outright
    for the same reason; this is the two axes agreeing again.

    `aspect` is the source image's width/height, needed because the box is in
    normalized coordinates: on a 16:9 frame a *square* box measures 0.28 x 0.50,
    and comparing those two numbers directly would call it narrow.
    """
    from . import pose as pose_mod

    out: dict[str, tuple[float, float, float, float]] = {}
    kp = np.asarray(kp2d, dtype=np.float32).reshape(-1, 3)
    pad_x, pad_y = 0.12, 0.06

    def add(part: str, xs: list[float], ys: list[float]) -> None:
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        w = max(x1 - x0, 1e-3)
        box = (max(0.0, x0 - w * pad_x), max(0.0, y0 - (y1 - y0) * pad_y),
               min(1.0, x1 + w * pad_x), min(1.0, y1 + (y1 - y0) * pad_y))
        if box[2] > box[0] and box[3] > box[1]:
            out[part] = box

    sh = [i for i in (pose_mod.L_SH, pose_mod.R_SH) if _visible(kp, i, threshold)]
    hip = [i for i in (pose_mod.L_HIP, pose_mod.R_HIP) if _visible(kp, i, threshold)]
    knee = [i for i in (pose_mod.L_KN, pose_mod.R_KN) if _visible(kp, i, threshold)]
    ankle = [i for i in (pose_mod.L_AN, pose_mod.R_AN) if _visible(kp, i, threshold)]

    if sh and hip:
        idx = sh + hip
        add("upper", [float(kp[i][0]) for i in idx], [float(kp[i][1]) for i in idx])
    lower_end = knee or ankle
    if hip and lower_end:
        idx = hip + lower_end
        add("lower", [float(kp[i][0]) for i in idx], [float(kp[i][1]) for i in idx])

    if bbox and len(bbox) == 4 and ("upper" not in out or "lower" not in out):
        bx0, by0, bx1, by1 = (float(v) for v in bbox)
        height, width = by1 - by0, bx1 - bx0
        ar = max(1e-6, float(aspect))
        if height > 0 and width > 0 and (width * ar) / height <= FALLBACK_MAX_ASPECT:
            # Torso width from the box height, not the box width, and never
            # wider than the box itself (a head-and-shoulders crop is narrow).
            half = min(width, height * FALLBACK_TORSO_WIDTH / ar) / 2
            cx = (bx0 + bx1) / 2
            fx0, fx1 = max(0.0, cx - half), min(1.0, cx + half)
            # Head is roughly the top 18% of a person box; legs start near 55%.
            if "upper" not in out:
                out["upper"] = (fx0, by0 + height * 0.18, fx1, by0 + height * 0.58)
            if "lower" not in out:
                out["lower"] = (fx0, by0 + height * 0.55, fx1, by1)
    return out


def crop_box(rgb: Image.Image, box: tuple[float, float, float, float]) -> Image.Image | None:
    left = int(box[0] * rgb.width)
    top = int(box[1] * rgb.height)
    right = int(np.ceil(box[2] * rgb.width))
    bottom = int(np.ceil(box[3] * rgb.height))
    left, top = max(0, left), max(0, top)
    right, bottom = min(rgb.width, right), min(rgb.height, bottom)
    if right - left < MIN_CROP_SIDE or bottom - top < MIN_CROP_SIDE:
        return None
    return rgb.crop((left, top, right, bottom))


def masked_rgb(image: Image.Image, mask: np.ndarray,
               fill: tuple[int, int, int] = (127, 127, 127)) -> Image.Image:
    """Neutralize non-garment pixels for CLIP without altering garment colour.

    An all-ones mask (what a box-derived crop carries today) leaves the image
    untouched, so this is a no-op until a person mask arrives. Float weight
    masks include every positive-weight pixel so CLIP sees a natural body/cloth
    silhouette rather than artificial grey cutout rectangles over bare skin.
    """
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    raw = np.asarray(mask)
    keep = raw if raw.dtype == np.bool_ else (raw > 0)
    if keep.all():
        return Image.fromarray(pixels, "RGB")
    out = np.empty_like(pixels)
    out[...] = fill
    out[keep] = pixels[keep]
    return Image.fromarray(out, "RGB")


def color_histogram(crop: Image.Image, mask: np.ndarray | None = None) -> np.ndarray:
    """HSV histogram of one garment crop, L2-normalized.

    Deliberately dumb and deliberately present: DINO and CLIP both treat black
    and navy — or white and cream — as nearly the same thing, and that is
    exactly the distinction someone means by "same top, different colour".
    The crop is shrunk first; colour statistics do not need resolution.

    Hue is undefined on achromatic pixels (low saturation or near-black value),
    where slight compression tint otherwise scatters full votes into arbitrary
    hue bins. Weighting hue votes by chromaticity while normalising against the
    total pixel weight keeps black/white/grey garments neutral in the hue slice
    so they match cleanly on S and V.
    """
    small = crop.copy()
    small.thumbnail((64, 64))
    hsv_image = np.asarray(small.convert("HSV"), dtype=np.uint8)
    weights = None
    if mask is not None:
        source = np.asarray(mask)
        if source.dtype == np.bool_:
            mask_image = Image.fromarray(source.astype(np.uint8) * 255, "L")
            mask_small = np.asarray(
                mask_image.resize(small.size, Image.Resampling.NEAREST)) > 0
            hsv = hsv_image[mask_small]
        else:
            # Float masks are colour *weights*, not just inclusion masks.  A
            # bilinear resize preserves the soft transition instead of turning
            # a 0.2 skin vote back into a full binary vote at 64 px.
            weight_image = Image.fromarray(
                np.clip(source, 0.0, 1.0).astype(np.float32), "F")
            weight_small = np.asarray(
                weight_image.resize(small.size, Image.Resampling.BILINEAR),
                dtype=np.float32)
            # Bilinear interpolation is only for weight strength.  Inclusion
            # still follows a nearest-neighbour binary mask, otherwise tiny
            # positive values bleed over the boundary and re-admit background.
            keep_image = Image.fromarray((source > 0).astype(np.uint8) * 255, "L")
            keep = np.asarray(
                keep_image.resize(small.size, Image.Resampling.NEAREST)) > 0
            hsv = hsv_image[keep]
            weights = weight_small[keep]
    else:
        hsv = hsv_image.reshape(-1, 3)
    if hsv.size == 0:
        return np.zeros(sum(COLOR_BINS), dtype=np.float32)
    base_weights = (weights.astype(np.float32) if weights is not None
                    else np.ones(len(hsv), dtype=np.float32))
    total_weight = float(base_weights.sum())
    if total_weight <= 0:
        return np.zeros(sum(COLOR_BINS), dtype=np.float32)
    sat_scale = hsv[:, 1].astype(np.float32) / 255.0
    val_scale = np.minimum(1.0, hsv[:, 2].astype(np.float32) / 48.0)
    hue_weights = base_weights * sat_scale * val_scale
    parts = []
    for channel, bins in enumerate(COLOR_BINS):
        ch_weights = hue_weights if channel == 0 else base_weights
        hist = np.bincount((hsv[:, channel].astype(np.int32) * bins) // 256,
                           weights=ch_weights, minlength=bins)[:bins].astype(np.float32)
        denom = total_weight if channel == 0 else float(hist.sum())
        parts.append(hist / denom if denom > 0 else hist)
    vector = np.concatenate(parts)
    return util.l2_normalize(vector).astype(np.float32)


def _garment_sources(rgb: Image.Image, instances: list, threshold: float,
                     scope: str = SCOPE_POSE_INSTANCE) -> list[tuple[dict, dict]]:
    """Each person paired with where their garments are (`garment.py`).

    NudeNet's covered boxes decide; the skeleton crop is the fallback for the
    parts it has no opinion about, including every person it has not indexed
    yet. Image-normalised throughout, so the crop comes straight out of the
    full-resolution image rather than a person ROI.
    """
    from . import garment
    from . import pose as pose_mod

    rows = garment.rows_for(scope, [int(inst["id"]) for inst in instances])
    settings = garment.nudenet_index.rules()
    aspect = rgb.width / max(1, rgb.height)
    kps: dict[int, np.ndarray] = {}
    for inst in instances:
        kp = util.from_f32_blob(inst["kp2d"]) if inst["kp2d"] else np.zeros(0, np.float32)
        if kp.size >= pose_mod.N_KEYPOINTS * 3:
            kps[int(inst["id"])] = kp.reshape(pose_mod.N_KEYPOINTS, 3)
    out: list[tuple[dict, dict]] = []
    for inst in instances:
        kp = kps.get(int(inst["id"]))
        if kp is None:
            continue
        try:
            bbox = json.loads(inst["bbox"]) if inst["bbox"] else None
        except (TypeError, ValueError):
            bbox = None
        skeleton = body_boxes(kp, bbox, threshold, aspect=aspect)
        out.append((inst, garment.for_person(rows.get(int(inst["id"])), skeleton, settings,
                                             kp=kp, threshold=threshold, aspect=aspect,
                                             others=[k for i, k in kps.items()
                                                     if i != int(inst["id"])])))
    return out


def _row_field(row, key: str):
    """Read an optional column from either a dict or a ``sqlite3.Row``."""
    return row[key] if key in row.keys() else None


def _parsed_garments(rgb: Image.Image, instances: list, threshold: float,
                     scope: str = SCOPE_POSE_INSTANCE
                     ) -> list[tuple[int, str, Image.Image, np.ndarray]]:
    """Every person's upper/lower garment crop, cut where NudeNet says the
    clothes are.

    When a crop also overlaps NudeNet EXPOSED boxes (for example an open top or
    a bare midriff intruding into a padded upper crop), those bare-skin boxes
    outside any COVERED box are masked out whenever enough garment pixels remain.
    """
    from . import garment
    from . import pose as pose_mod

    rows = garment.rows_for(scope, [int(inst["id"]) for inst in instances])
    settings = garment.nudenet_index.rules()
    width, height = rgb.size
    out: list[tuple[int, str, Image.Image, np.ndarray]] = []
    for inst, garments in _garment_sources(rgb, instances, threshold, scope):
        iid = int(inst["id"])
        kept = garment.boxes_in_image_coords(rows.get(iid), settings) or []
        raw_kp = _row_field(inst, "kp2d")
        kp = np.frombuffer(raw_kp, dtype=np.float32) if raw_kp else np.zeros(0, np.float32)
        kp_arr = kp.reshape(pose_mod.N_KEYPOINTS, 3) if kp.size >= pose_mod.N_KEYPOINTS * 3 else None
        head_mask = head_exclusion_mask((width, height), kp_arr, threshold, rows.get(iid), settings)
        for part in CLOTH_PARTS:
            box = garments[part]["box"]
            crop = crop_box(rgb, box) if box else None
            if crop is None:
                continue
            cx0, cy0, cx1, cy1 = _box_pixels(box, width, height)
            mask = np.ones((crop.height, crop.width), dtype=bool)
            if cy1 - cy0 == crop.height and cx1 - cx0 == crop.width:
                local_exclude = head_mask[cy0:cy1, cx0:cx1].copy()
                cov = np.zeros_like(mask)
                exp = np.zeros_like(mask)
                for b in kept:
                    bx0, by0, bx1, by1 = _box_pixels(b["box"], width, height)
                    ix0, iy0 = max(cx0, bx0), max(cy0, by0)
                    ix1, iy1 = min(cx1, bx1), min(cy1, by1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    if b["label"] in SAM2_COVERED_LABELS:
                        cov[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = True
                    elif b["label"] in SAM2_EXPOSED_LABELS:
                        exp[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = True
                local_exclude |= (exp & ~cov)
                candidate = mask & ~local_exclude
                if int(candidate.sum()) >= (MIN_CROP_SIDE * MIN_CROP_SIDE) // 2:
                    mask = candidate
            out.append((iid, part, crop, mask))
    return out


def _debug_png(image: Image.Image) -> str:
    """Encode an inspection-only image inline; nothing is written to the library."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def mask_png(mask: np.ndarray, max_side: int = 1024) -> str:
    """A boolean mask as an inline PNG, downscaled to something a page can hold.

    Masks are inspection output, never stored: a full-resolution silhouette for
    every person in the library would be larger than the vectors it explains.
    NEAREST keeps the boundary honest — a smoothed edge would make a ragged
    mask look better than it is, which is the opposite of what this view is for.
    """
    array = np.asarray(mask, dtype=bool)
    image = Image.fromarray((array * 255).astype(np.uint8), "L")
    longest = max(image.size)
    if longest > max_side:
        scale = max_side / float(longest)
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.Resampling.NEAREST)
    return _debug_png(image)


def garment_palette(image: Image.Image, mask: np.ndarray, limit: int = 5) -> list[dict]:
    """Representative RGB swatches from precisely the pixels used by colour."""
    source = np.asarray(mask)
    keep = source > 0
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)[keep]
    if not len(pixels):
        return []
    weights = (np.ones(len(pixels), dtype=np.float32) if source.dtype == np.bool_
               else np.clip(source[keep].astype(np.float32), 0.0, 1.0))
    # Quantisation makes a stable, legible palette without another model or a
    # random k-means seed.  It is diagnostic output, not the search feature.
    bins = (pixels.astype(np.uint16) // 32).astype(np.uint8)
    codes = bins[:, 0].astype(np.int32) * 64 + bins[:, 1].astype(np.int32) * 8 + bins[:, 2]
    counts = np.bincount(codes, weights=weights, minlength=512)
    total = float(counts.sum())
    colors = []
    for code in np.argsort(counts)[::-1]:
        count = float(counts[code])
        if not count or len(colors) >= limit:
            break
        selected = codes == code
        sample = np.average(pixels[selected], axis=0,
                            weights=weights[selected]).round().astype(np.uint8)
        hex_color = "#" + "".join(f"{int(channel):02x}" for channel in sample)
        colors.append({"hex": hex_color, "share": round(count / total, 3)})
    return colors


def clothing_debug(rgb: Image.Image, instances: list, threshold: float) -> list[dict]:
    """Run the indexing crops as a read-only, visually inspectable pass.

    Same derivation as `_parsed_garments`, plus the two things a person needs
    in order to judge it: where the box came from (`source`) and which NudeNet
    labels produced it.
    """
    people = []
    for inst, garments in _garment_sources(rgb, instances, threshold):
        person_box = (min(g["box"][0] for g in garments.values() if g["box"]),
                      min(g["box"][1] for g in garments.values() if g["box"]),
                      max(g["box"][2] for g in garments.values() if g["box"]),
                      max(g["box"][3] for g in garments.values() if g["box"])) \
            if any(g["box"] for g in garments.values()) else None
        roi = crop_box(rgb, person_box) if person_box else None
        parts = []
        for part in CLOTH_PARTS:
            entry = garments[part]
            crop = crop_box(rgb, entry["box"]) if entry["box"] else None
            mask = (np.ones((crop.height, crop.width), dtype=bool)
                    if crop is not None else np.zeros((1, 1), dtype=bool))
            parts.append({"part": part, "source": entry["source"], "labels": entry["labels"],
                          "box": entry["box"],
                          "mask_pixels": int(mask.sum()) if crop is not None else 0,
                          "coverage": round(_box_area(entry["box"]), 3) if entry["box"] else 0.0,
                          "overlay": _debug_png(crop) if crop is not None else None,
                          "palette": garment_palette(crop, mask) if crop is not None else []})
        people.append({"instance_id": int(inst["id"]), "person_idx": int(inst["person_idx"]),
                       "roi": _debug_png(roi) if roi is not None else None, "parts": parts})
    return people


def _box_area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


# ---------- exposure: how much of the body is covered ----------

# Sampled at these fractions along each bone, never at its ends: joints are
# where two garments meet and where the neighbouring body part starts.
COVER_SAMPLE_TS = (0.3, 0.5, 0.7)
# Patch side as a fraction of that bone's length. Limbs are thin, and the
# obvious approach — the bounding box of the whole part — would be half
# background. Background is not skin, so it reads as "covered": the one
# systematic error this axis cannot afford, since it would report every
# distant or oddly-posed person as fully dressed.
COVER_WIDTH = {"upper": 0.30, "arms": 0.22, "lower": 0.22, "legs": 0.18}
COVER_WORK_SIDE = 640          # a ratio does not need resolution
COVER_MIN_PATCH = 3            # px at the working size; below this, no measurement
COVER_MIN_PIXELS = 24          # too few sampled pixels is a guess, not a ratio
# Chai & Ngan's YCbCr skin gate, used when the face is not visible enough to
# sample this person's own tone. Deliberately a *fallback*: one fixed box in
# chroma space is a poor description of the range of human skin, which is
# precisely why the personal reference exists.
GENERIC_SKIN_CB = (77, 127)
GENERIC_SKIN_CR = (133, 173)
# A wider box, used only to sanity-check a sampled face: it asks "could this
# plausibly be skin at all" (hair, a mask, deep shade and any neutral grey fall
# outside), not "is this inside the textbook range". Validating the personal
# reference against the *generic* gate would quietly re-impose exactly the bias
# the personal reference exists to remove.
PLAUSIBLE_SKIN_CB = (70, 132)
PLAUSIBLE_SKIN_CR = (131, 190)
# How far from their own face colour still counts as this person's skin.
# Shading moves Y far more than Cb/Cr — that is why the gate ignores Y.
SKIN_TOLERANCE = 14
# Below this luminance chroma is noise: a black garment and a deep shadow both
# drift towards neutral, and neutral must not be read as skin.
SKIN_MIN_Y = 30


def _kp_point(kp: np.ndarray, indices: tuple[int, ...], threshold: float,
              size: tuple[int, int]) -> tuple[float, float] | None:
    """Mean of whichever of `indices` are visible, in pixels."""
    pts = [(float(kp[i][0]) * size[0], float(kp[i][1]) * size[1])
           for i in indices if _visible(kp, i, threshold)]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def cover_segments(kp: np.ndarray, threshold: float,
                   size: tuple[int, int]) -> dict[str, list[tuple]]:
    """The bones to sample for each body region, in pixels.

    Four regions, chosen because they are what a person means by "covered":
    torso, arms, hips/thighs, lower legs. A region with no usable bone is
    simply absent — measuring it from the person box instead (the fallback the
    clothing crops use) would put the box's background into the ratio, and for
    this axis background is indistinguishable from a garment.
    """
    from . import pose as pose_mod
    p = pose_mod

    def pt(*indices: int) -> tuple[float, float] | None:
        return _kp_point(kp, indices, threshold, size)

    out: dict[str, list[tuple]] = {}
    top, hips = pt(p.NECK, p.L_SH, p.R_SH), pt(p.HIP_C, p.L_HIP, p.R_HIP)
    if top and hips:
        out["upper"] = [(top, hips)]
    for part, chains in (
            ("arms", ((p.L_SH, p.L_EL, p.L_WR), (p.R_SH, p.R_EL, p.R_WR))),
            ("lower", ((p.L_HIP, p.L_KN), (p.R_HIP, p.R_KN))),
            ("legs", ((p.L_KN, p.L_AN), (p.R_KN, p.R_AN)))):
        bones = []
        for chain in chains:
            points = [pt(i) for i in chain]
            bones += [(a, b) for a, b in zip(points, points[1:]) if a and b]
        if bones:
            out[part] = bones
    return out


def _sample_bones(ycc: np.ndarray, bones: list[tuple],
                  width_factor: float,
                  keep: np.ndarray | None = None) -> np.ndarray | None:
    """The YCbCr pixels of the small patches walked along one region's bones.

    ``keep`` (a bool mask at ``ycc``'s size) drops every sampled pixel outside
    it — the SAM2 version passes the person's own silhouette, so a patch that
    overhangs a thin limb or a side-on torso no longer reads backdrop as cloth.
    """
    height, width = ycc.shape[:2]
    chunks = []
    for (ax, ay), (bx, by) in bones:
        side = float(np.hypot(bx - ax, by - ay)) * width_factor
        if side < COVER_MIN_PATCH:
            continue
        half = side / 2.0
        for t in COVER_SAMPLE_TS:
            cx, cy = ax + (bx - ax) * t, ay + (by - ay) * t
            x0, x1 = int(max(0, cx - half)), int(min(width, cx + half + 1))
            y0, y1 = int(max(0, cy - half)), int(min(height, cy + half + 1))
            if x1 > x0 and y1 > y0:
                patch = ycc[y0:y1, x0:x1]
                if keep is not None:
                    chunks.append(patch[keep[y0:y1, x0:x1]])
                else:
                    chunks.append(patch.reshape(-1, 3))
    chunks = [c for c in chunks if c.size]
    return np.concatenate(chunks) if chunks else None


def skin_reference(ycc: np.ndarray, kp: np.ndarray,
                   threshold: float,
                   keep: np.ndarray | None = None) -> tuple[int, int] | None:
    """This person's own skin chroma, sampled from their face.

    A fixed skin gate is a statement about which skin tones count as skin, and
    this axis would inherit that bias directly: a darker-skinned person outside
    the box would measure as "fully covered" everywhere. Sampling the face
    turns the question into "is this the same colour as their own face", which
    is both fairer and more accurate per photo (lighting shifts everything at
    once).

    The median, not the mean: eyes, brows and hair edges are inside any face
    box, and the median survives them as long as skin is the majority.
    Returns None when the face is too small or its colour lands outside every
    plausible skin range — a fringe, a mask, deep shade — and the caller then
    falls back to the generic gate rather than trusting a bad reference.
    """
    from . import pose as pose_mod
    p = pose_mod
    height, width = ycc.shape[:2]
    pts = [(float(kp[i][0]) * width, float(kp[i][1]) * height)
           for i in (p.NOSE, p.L_EYE, p.R_EYE, p.L_EAR, p.R_EAR)
           if _visible(kp, i, threshold)]
    if len(pts) < 2:
        return None
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    pad = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.15
    x0, x1 = int(max(0, min(xs) - pad)), int(min(width, max(xs) + pad + 1))
    y0, y1 = int(max(0, min(ys) - pad)), int(min(height, max(ys) + pad + 1))
    if x1 - x0 < COVER_MIN_PATCH or y1 - y0 < COVER_MIN_PATCH:
        return None
    if keep is not None:
        # Only this person's own pixels: the padded face box also holds hair,
        # a neighbour's shoulder or the wall behind the head.
        face = ycc[y0:y1, x0:x1][keep[y0:y1, x0:x1]]
        if face.shape[0] < COVER_MIN_PIXELS:
            return None
    else:
        face = ycc[y0:y1, x0:x1].reshape(-1, 3)
    cb, cr = int(np.median(face[:, 1])), int(np.median(face[:, 2]))
    if not (PLAUSIBLE_SKIN_CB[0] <= cb <= PLAUSIBLE_SKIN_CB[1]
            and PLAUSIBLE_SKIN_CR[0] <= cr <= PLAUSIBLE_SKIN_CR[1]):
        return None
    return cb, cr


def _skin_mask(pixels: np.ndarray, reference: tuple[int, int] | None) -> np.ndarray:
    y = pixels[:, 0].astype(np.int16)
    cb = pixels[:, 1].astype(np.int16)
    cr = pixels[:, 2].astype(np.int16)
    lit = y >= SKIN_MIN_Y
    if reference is None:
        return (lit & (cb >= GENERIC_SKIN_CB[0]) & (cb <= GENERIC_SKIN_CB[1])
                & (cr >= GENERIC_SKIN_CR[0]) & (cr <= GENERIC_SKIN_CR[1]))
    cb0, cr0 = reference
    return (lit & (np.abs(cb - cb0) <= SKIN_TOLERANCE)
            & (np.abs(cr - cr0) <= SKIN_TOLERANCE))


def nudenet_coverage(scope: str, ref_ids: list[int] | None = None) -> dict[int, dict[str, float]]:
    """Covered share per boxed body part (``nudenet_index.part_coverage``) for
    a batch of people by instance id; every person of ``scope`` when
    ``ref_ids`` is None.

    Reads the boxes, not the derived 0/1/2 columns: those only say covered or
    exposed, and exposure v2 needs the scores. The boxes go through the same
    ``kept_boxes`` rules the derived columns do, so *which* parts NudeNet
    answers for is exactly what it was. People with no row (not indexed yet)
    are simply absent, and the axis then measures skin as it always did.
    """
    from . import nudenet_index
    return {ref_id: nudenet_index.part_coverage(kept)
            for ref_id, kept in nudenet_index.kept_by_person(scope, ref_ids).items()}


def nudenet_ratio(cover: dict[str, float] | None, part: str) -> float | None:
    """This region's covered fraction according to NudeNet, or None when it
    has no opinion about it.

    The weighted mean (``NUDENET_REGIONS``) of the region's boxed parts'
    covered shares; a part NudeNet did not box at all is left out entirely —
    "no box" means "not detected", never "not covered". With no boxed part at
    all the answer is None and the caller measures skin instead.
    """
    if not cover:
        return None
    got = [(cover[name], w) for name, w in NUDENET_REGIONS.get(part, {}).items() if name in cover]
    return sum(v * w for v, w in got) / sum(w for _, w in got) if got else None


# (space, model, the parts its vector holds) of every exposure vector that
# takes NudeNet's answer for torso and hips.
_NUDENET_COVER_SPACES = ((COVER_SPACE, COVER_MODEL, COVER_PARTS),
                         (COVER_SPACE_SAM2, COVER_MODEL_SAM2, COVER_PARTS_SAM2))


def rescore_coverage_from_nudenet() -> int:
    """Rewrite the NudeNet-answered regions of every stored exposure vector
    from the current boxes and rules; returns how many vectors changed.

    Only regions NudeNet has an opinion on are touched — a skin-ratio region
    needs the image (and for the SAM2 version a silhouette) to measure, and it
    does not depend on NudeNet anyway. Brings vectors measured under exposure
    v1 (covered 1 / exposed 0) to v2 without re-running anything, and keeps
    them in step when the rule table changes. Writes only rows whose value
    moved, so running it at every start costs one read when nothing did.
    """
    updates: list[tuple] = []
    for scope in (SCOPE_POSE_INSTANCE, SCOPE_VIDEO_POSE_INSTANCE):
        covers = nudenet_coverage(scope)
        if not covers:
            continue
        for space, model, parts in _NUDENET_COVER_SPACES:
            for r in db.query("SELECT ref_id, vector FROM region_embeddings "
                              "WHERE scope=? AND space=? AND model=?", (scope, space, model)):
                cover = covers.get(int(r["ref_id"]))
                vec = util.from_f32_blob(r["vector"])
                if not cover or vec.size != 2 * len(parts):
                    continue
                new = vec.copy()
                for i, part in enumerate(parts):
                    ratio = nudenet_ratio(cover, part)
                    if ratio is not None:
                        new[i], new[len(parts) + i] = ratio, 1.0
                if np.allclose(new, vec, rtol=0.0, atol=1e-6):
                    continue
                updates.append((new.tobytes(), scope, int(r["ref_id"]), space, model))
    if updates:
        db.executemany("UPDATE region_embeddings SET vector=? "
                       "WHERE scope=? AND ref_id=? AND space=? AND model=?", updates)
        from . import search
        search.invalidate_region_cache()
    return len(updates)


def coverage_vector(ycc: np.ndarray, kp: np.ndarray, threshold: float,
                    cover: dict | None = None) -> np.ndarray | None:
    """One person's garment coverage: 4 covered fractions, then 4 present flags.

    Torso and hips come from NudeNet when it boxed them (exposure also uses
    NudeNet): a covered box is a garment and an exposed box is
    bare skin, which is the same judgement a person makes and is not fooled by
    hair, shadow, or an arm held across the body. ``cover`` is
    :func:`nudenet_coverage`'s per-part covered share (v2, 2026-10-04: box
    scores, so half covered lands in between).

    Arms and lower legs have no NudeNet class at all, and so does any region it
    did not box — those keep the original measurement: the share of sampled
    pixels that is not this person's own skin tone. It is defined by exclusion,
    so a shadow still reads as covering; that is the limitation this axis has
    always had, and it is why sleeve length (long vs. short) survives the switch while NudeNet alone
    could not tell a suit from a t-shirt.

    None when nothing was measurable at all (too small, too cropped, no
    keypoints): that is a missing measurement, not "wearing nothing", and the
    two must never be stored as the same vector.
    """
    size = (ycc.shape[1], ycc.shape[0])
    segments = cover_segments(kp, threshold, size)
    reference = skin_reference(ycc, kp, threshold)
    ratios = np.zeros(len(COVER_PARTS), dtype=np.float32)
    present = np.zeros(len(COVER_PARTS), dtype=np.float32)
    for i, part in enumerate(COVER_PARTS):
        from_boxes = nudenet_ratio(cover, part)
        if from_boxes is not None:
            ratios[i] = from_boxes
            present[i] = 1.0
            continue
        pixels = _sample_bones(ycc, segments.get(part, []), COVER_WIDTH[part])
        if pixels is None or pixels.shape[0] < COVER_MIN_PIXELS:
            continue
        ratios[i] = 1.0 - float(_skin_mask(pixels, reference).mean())
        present[i] = 1.0
    if not present.any():
        return None
    return np.concatenate([ratios, present]).astype(np.float32)


def _load_pose_instances_by_image(image_ids: list[int],
                                    columns: str = "id, image_id, kp2d") -> dict[int, list]:
    instances: dict[int, list] = {}
    if image_ids:
        for row in util.query_in_chunks(
                f"SELECT {columns} FROM pose_instances "
                "WHERE image_id IN ({holes}) ORDER BY image_id, person_idx",
                image_ids):
            instances.setdefault(int(row["image_id"]), []).append(row)
    return instances


def _record_sam2_artifact(image_id: int, artifact: str, state: str, reason: str | None,
                          model: str, detail: dict | None = None) -> str:
    from . import artifacts
    if state == "ready":
        artifacts.ready("image", image_id, artifact, model=model, detail=detail)
    elif state == "ambiguous":
        artifacts.ambiguous("image", image_id, artifact, reason, model=model, detail=detail)
    else:
        artifacts.no_evidence("image", image_id, artifact, reason, model=model, detail=detail)
    return state


def index_exposure_batch(rows: list) -> tuple[int, int, list[str]]:
    """Measure coverage for every person in a batch of *images*.

    Takes no model argument, and that is the point: this axis is arithmetic
    over pixels, so it keeps working with DINOv2 off and it never waits for a
    download. It does pay one image decode per photo, which is why it is still
    a backfill pass and not part of the scan.

    Returns (instances_with_vectors, images_without_any, errors).
    """
    from .image_io import oriented_rgb
    from . import pose as pose_mod

    threshold = float(pose_mod.config()["visibility_threshold"])
    image_ids = [int(r["id"]) for r in rows]
    instances = _load_pose_instances_by_image(image_ids)

    covers = nudenet_coverage(
        SCOPE_POSE_INSTANCE,
        [int(inst["id"]) for group in instances.values() for inst in group])

    errors: list[str] = []
    processed_ids: list[int] = []          # opened without error: axis is done with them
    covered_images: set[int] = set()
    stored = 0
    for row in rows:
        rows_for_image = instances.get(int(row["id"]), [])
        if not rows_for_image:
            processed_ids.append(int(row["id"]))       # no people, nothing to measure
            continue
        try:
            with Image.open(row["path"]) as img:
                rgb = oriented_rgb(img)
                rgb.thumbnail((COVER_WORK_SIDE, COVER_WORK_SIDE))
                ycc = np.asarray(rgb.convert("YCbCr"), dtype=np.uint8)
        except Exception as exc:
            errors.append(f"{row['path']}: {exc}")
            continue
        processed_ids.append(int(row["id"]))
        for inst in rows_for_image:
            kp = util.from_f32_blob(inst["kp2d"])
            vector = None
            if kp.size >= pose_mod.N_KEYPOINTS * 3:
                vector = coverage_vector(
                    ycc, kp.reshape(pose_mod.N_KEYPOINTS, 3), threshold,
                    covers.get(int(inst["id"])))
            if vector is None:
                db.execute(
                    "DELETE FROM region_embeddings WHERE scope=? AND ref_id=? "
                    "AND space=? AND model=?",
                    (SCOPE_POSE_INSTANCE, int(inst["id"]), COVER_SPACE, COVER_MODEL),
                )
                continue
            store(SCOPE_POSE_INSTANCE, int(inst["id"]), COVER_SPACE, COVER_MODEL, vector)
            stored += 1
            covered_images.add(int(row["id"]))
    mark_indexed(AXIS_EXPOSURE, processed_ids)
    return stored, len(rows) - len(covered_images), errors


# ---------- exposure, SAM2 version: torso and hips, skin sampled inside the silhouette ----------

def coverage_vector_sam2(ycc: np.ndarray, kp: np.ndarray, threshold: float,
                         cover: dict | None, keep: np.ndarray | None
                         ) -> tuple[np.ndarray | None, list[dict]]:
    """One person's coverage over ``COVER_PARTS_SAM2``: 2 ratios, then 2 flags.

    Same judgement order as :func:`coverage_vector` — NudeNet first, skin ratio
    where it boxed nothing — with two differences the user asked for
    (2026-09-24): arms and lower legs are not judged at all, and the skin ratio
    only counts pixels inside ``keep``, this person's own silhouette at the
    working size. ``keep`` is None when the silhouette failed its gates; the
    skin fallback then refuses rather than measuring the box (that is the
    error this version exists to remove), and only NudeNet can answer.

    Returns the vector (None when neither region was measurable) and one
    verdict per region for the inspection page.
    """
    size = (ycc.shape[1], ycc.shape[0])
    segments = cover_segments(kp, threshold, size)
    reference = skin_reference(ycc, kp, threshold, keep) if keep is not None else None
    ratios = np.zeros(len(COVER_PARTS_SAM2), dtype=np.float32)
    present = np.zeros(len(COVER_PARTS_SAM2), dtype=np.float32)
    verdicts: list[dict] = []
    for i, part in enumerate(COVER_PARTS_SAM2):
        verdict = {"part": part, "source": None, "reason": None, "pixels": 0}
        verdicts.append(verdict)
        from_boxes = nudenet_ratio(cover, part)
        if from_boxes is not None:
            ratios[i], present[i] = from_boxes, 1.0
            verdict.update(source="nudenet", ratio=round(float(from_boxes), 3))
            continue
        if keep is None:
            verdict["reason"] = "no_usable_silhouette"
            continue
        if not segments.get(part):
            verdict["reason"] = "no_keypoints"
            continue
        pixels = _sample_bones(ycc, segments[part], COVER_WIDTH[part], keep)
        count = 0 if pixels is None else int(pixels.shape[0])
        verdict["pixels"] = count
        if count < COVER_MIN_PIXELS:
            verdict["reason"] = "too_few_skin_pixels"
            continue
        ratios[i] = 1.0 - float(_skin_mask(pixels, reference).mean())
        present[i] = 1.0
        verdict.update(source="skin", ratio=round(float(ratios[i]), 3),
                       reference="face" if reference is not None else "generic")
    if not present.any():
        return None, verdicts
    return np.concatenate([ratios, present]).astype(np.float32), verdicts


def _work_mask(mask: np.ndarray | None, size: tuple[int, int]) -> np.ndarray | None:
    """A native-resolution bool mask brought down to the coverage working size."""
    if mask is None:
        return None
    if (mask.shape[1], mask.shape[0]) == size:
        return mask
    small = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)
    return np.asarray(small) >= 128


def exposure_sam2_people(rgb: Image.Image, instances: list, threshold: float,
                         segmentation: dict, covers: dict[int, dict],
                         scope: str) -> tuple[int, list[dict]]:
    """Measure and store every person of one image or frame; returns
    (people stored, per-person decisions).

    A person that now measures nothing has any earlier vector of this space
    removed: ``store`` only ever replaces, and a NudeNet or pose re-run that
    takes a region away must not leave the old answer ranking.
    """
    from . import pose as pose_mod

    by_id = {p.instance_id: p for p in segmentation.get("people", [])
             if p.instance_id is not None}
    work = rgb.copy()
    work.thumbnail((COVER_WORK_SIDE, COVER_WORK_SIDE))
    ycc = np.asarray(work.convert("YCbCr"), dtype=np.uint8)
    stored = 0
    decisions: list[dict] = []
    for inst in instances:
        instance_id = int(inst["id"])
        person = by_id.get(instance_id)
        usable = person is not None and person.usable_for_garments
        entry = {"instance_id": instance_id,
                 "silhouette": person.status if person else None,
                 "silhouette_reason": (person.reason if person else "no_silhouette"),
                 "parts": []}
        decisions.append(entry)
        kp = np.frombuffer(inst["kp2d"], dtype=np.float32)
        vector = None
        if kp.size >= pose_mod.N_KEYPOINTS * 3:
            keep = _work_mask(person.owned, work.size) if usable else None
            vector, entry["parts"] = coverage_vector_sam2(
                ycc, kp.reshape(pose_mod.N_KEYPOINTS, 3), threshold,
                covers.get(instance_id), keep)
        else:
            entry["parts"] = [{"part": part, "source": None, "reason": "no_keypoints",
                               "pixels": 0} for part in COVER_PARTS_SAM2]
        if vector is None:
            db.execute("DELETE FROM region_embeddings WHERE scope=? AND ref_id=? "
                       "AND space=? AND model=?",
                       (scope, instance_id, COVER_SPACE_SAM2, COVER_MODEL_SAM2))
            continue
        store(scope, instance_id, COVER_SPACE_SAM2, COVER_MODEL_SAM2, vector)
        entry["stored"] = True
        stored += 1
    return stored, decisions


def _exposure_sam2_outcome(decisions: list[dict], stored: int) -> tuple[str, str | None]:
    """ready / ambiguous / no_evidence for one image or frame.

    ``ambiguous`` only when nothing was stored *and* some person's silhouette
    was ambiguous: overlapping people are the one case another photo of the
    same moment might answer, so it must not read as "nothing to measure".
    """
    if stored:
        return "ready", None
    if not decisions:
        return "no_evidence", "no_people"
    if any(d.get("silhouette") == "ambiguous" for d in decisions):
        return "ambiguous", "unattributable_people"
    reasons: dict[str, int] = {}
    for verdict in (v for d in decisions for v in d["parts"]):
        if verdict.get("reason"):
            reasons[verdict["reason"]] = reasons.get(verdict["reason"], 0) + 1
    return "no_evidence", (max(reasons, key=reasons.get) if reasons else "no_region")


def _exposure_sam2_detail(segmentation: dict, decisions: list[dict]) -> dict:
    return {"version": segmentation.get("version"),
            "model": COVER_MODEL_SAM2,
            "device": segmentation.get("device"),
            "seconds": segmentation.get("seconds"),
            "parts": list(COVER_PARTS_SAM2),
            "people": decisions}


def index_exposure_sam2_batch(rows: list, device: str | None = None) -> dict:
    """The SAM2 exposure axis over a batch of images.

    Needs SAM2 and nothing else — no DINOv2, no CLIP. Segments each image once
    (the clothing and scene passes segment on their own; see
    :func:`index_clothing_sam2_batch` for why there is no mask cache).

    Returns a counter dict: ``stored`` (people with a vector), ``no_coverage``
    (images finished without any), ``ambiguous``, ``reasons`` (per-region
    refusal histogram) and ``errors``.
    """
    from . import artifacts, person_masks
    from .image_io import oriented_rgb
    from . import pose as pose_mod

    counts = {"stored": 0, "no_coverage": 0, "ambiguous": 0, "reasons": {},
              "errors": []}
    threshold = float(pose_mod.config()["visibility_threshold"])
    image_ids = [int(r["id"]) for r in rows]
    instances = _load_pose_instances_by_image(image_ids)
    covers = nudenet_coverage(
        SCOPE_POSE_INSTANCE,
        [int(inst["id"]) for group in instances.values() for inst in group])
    prompts = person_prompts(image_ids)

    marked: list[int] = []
    for row in rows:
        image_id = int(row["id"])
        people = instances.get(image_id, [])
        if not people:
            _record_sam2_artifact(image_id, EXPOSURE_SAM2_ARTIFACT, "no_evidence",
                                  "no_people", COVER_MODEL_SAM2)
            counts["no_coverage"] += 1
            marked.append(image_id)
            continue
        try:
            with Image.open(row["path"]) as img:
                rgb = oriented_rgb(img)
        except Exception as exc:
            counts["errors"].append(f"{row['path']}: {exc}")
            artifacts.failed("image", image_id, EXPOSURE_SAM2_ARTIFACT,
                             f"{type(exc).__name__}: {exc}", model=COVER_MODEL_SAM2)
            continue
        segmentation = person_masks.segment_people(
            rgb, prompts.get(image_id, []), device=device)
        if segmentation["status"] == person_masks.STATUS_ERROR:
            counts["errors"].append(f"{row['path']}: {segmentation.get('reason')}")
            artifacts.failed("image", image_id, EXPOSURE_SAM2_ARTIFACT,
                             str(segmentation.get("reason")), model=COVER_MODEL_SAM2)
            continue                           # not marked: retry later
        stored, decisions = exposure_sam2_people(
            rgb, people, threshold, segmentation, covers, SCOPE_POSE_INSTANCE)
        _drop_masks(segmentation)
        _count_reasons(counts["reasons"], decisions)
        state, reason = _exposure_sam2_outcome(decisions, stored)
        detail = _exposure_sam2_detail(segmentation, decisions)
        counts["stored"] += stored
        if state == "ambiguous":
            counts["ambiguous"] += 1
        if state != "ready":
            counts["no_coverage"] += 1
        _record_sam2_artifact(image_id, EXPOSURE_SAM2_ARTIFACT, state, reason,
                              COVER_MODEL_SAM2, detail)
        marked.append(image_id)
    mark_indexed(AXIS_EXPOSURE_SAM2, marked)
    return counts


# ---------- interaction: the closest pair of people ----------

def pair_affinity(a: list[float], b: list[float]) -> float | None:
    """How much these two person boxes look like *one interaction*.

    Overlap beats proximity outright (the returned score is 1+IoU when the
    boxes intersect and below 1 when they merely sit near each other), so a
    photo of two people leaning on each other never loses to two strangers who
    happen to be closer to the centre of the frame.

    Returns None when the boxes are too far apart to be an interaction at all:
    the gap between them, measured in units of their mean size, exceeds
    MAX_PAIR_GAP on either axis. Everyone in a group shot is "a pair" by
    combinatorics; almost none of them are a pair by meaning.
    """
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    aw, ah = ax1 - ax0, ay1 - ay0
    bw, bh = bx1 - bx0, by1 - by0
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return None
    mean_w, mean_h = (aw + bw) / 2.0, (ah + bh) / 2.0
    gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
    if gap_x > mean_w * MAX_PAIR_GAP or gap_y > mean_h * MAX_PAIR_GAP:
        return None

    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    if inter > 0:
        union = aw * ah + bw * bh - inter
        return 1.0 + (inter / union if union > 0 else 0.0)
    # No overlap: rank on how small the gap is relative to the two bodies.
    gap = max(gap_x / mean_w, gap_y / mean_h) if mean_w and mean_h else MAX_PAIR_GAP
    return 1.0 / (1.0 + gap)


def best_pair(boxes: list[list[float]]) -> tuple[int, int] | None:
    """Indices of the most interaction-like pair, or None if there isn't one.

    Stage 4a keeps exactly one pair per image (K=1): the plan's "top K by
    overlap/proximity" without the combinatorial blow-up, and without a
    pose_pairs table to migrate later if 4a turns out not to be worth keeping.
    """
    best, chosen = 0.0, None
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            score = pair_affinity(boxes[i], boxes[j])
            if score is not None and score > best:
                best, chosen = score, (i, j)
    return chosen


def union_box(a: list[float], b: list[float]) -> tuple[float, float, float, float]:
    return (max(0.0, min(float(a[0]), float(b[0]))), max(0.0, min(float(a[1]), float(b[1]))),
            min(1.0, max(float(a[2]), float(b[2]))), min(1.0, max(float(a[3]), float(b[3]))))


def pair_instances(image_ids: list[int], min_quality: float) -> dict[int, list[dict]]:
    """Per image, the person boxes trustworthy enough to build a pair from.

    A pair computed from one bad skeleton is worse than no pair: it would teach
    "similar interaction" to match a detector failure. `quality2d` is the pose
    pass's own confidence, and the gate is the default strictness preset's
    `min_quality` — the same number similar-by-pose uses to decide a detection
    is usable at all.
    """
    if not image_ids:
        return {}
    rows = util.query_in_chunks(
        "SELECT id, image_id, bbox, quality2d FROM pose_instances "
        "WHERE bbox IS NOT NULL AND image_id IN ({holes}) ORDER BY image_id, person_idx",
        image_ids)
    out: dict[int, list[dict]] = {}
    for row in rows:
        if float(row["quality2d"] or 0.0) < min_quality:
            continue
        try:
            box = json.loads(row["bbox"])
        except (TypeError, ValueError):
            continue
        if isinstance(box, list) and len(box) == 4:
            out.setdefault(int(row["image_id"]), []).append(
                {"id": int(row["id"]), "bbox": [float(v) for v in box]})
    return out


def index_interaction_batch(rows: list, model: str) -> tuple[int, int, list[str]]:
    """Compute and store one pair-union vector per image (stage 4a).

    Returns (stored, skipped_no_pair, errors). Most images legitimately have no
    pair — one person, nobody, or two people nowhere near each other — and that
    is an answer, so they are marked done without a vector.
    """
    from .image_io import oriented_rgb
    from . import pose as pose_mod

    min_quality = float(pose_mod.strictness_params(pose_mod.DEFAULT_STRICTNESS)["min_quality"])
    people = pair_instances([int(r["id"]) for r in rows], min_quality)

    crops: list[Image.Image] = []
    crop_ids: list[int] = []
    errors: list[str] = []
    processed_ids: list[int] = []
    for row in rows:
        image_id = int(row["id"])
        boxes = [p["bbox"] for p in people.get(image_id, [])]
        pair = best_pair(boxes) if len(boxes) >= 2 else None
        if pair is None:
            processed_ids.append(image_id)          # no pair is a real answer
            continue
        try:
            with Image.open(row["path"]) as img:
                rgb = oriented_rgb(img)
        except Exception as exc:
            errors.append(f"{row['path']}: {exc}")
            continue
        processed_ids.append(image_id)
        crop = crop_box(rgb, union_box(boxes[pair[0]], boxes[pair[1]]))
        if crop is not None:
            crops.append(crop)
            crop_ids.append(image_id)

    if not crops:
        for image_id in processed_ids:
            db.execute(
                "DELETE FROM region_embeddings WHERE scope=? AND ref_id=? "
                "AND space=? AND model=?",
                (SCOPE_IMAGE, image_id, PAIR_SPACE, model),
            )
        mark_indexed(AXIS_INTERACTION, processed_ids)
        return 0, len(rows), errors
    try:
        vectors = visual_model.embed_images(crops, key=model)
    except Exception as exc:
        # Technical failure, not an answer — leave the batch pending, and do
        # not count it as progress (see index_clothing_batch).
        errors.append(f"interaction DINO failed: {exc}")
        return 0, 0, errors
    crop_id_set = set(crop_ids)
    for image_id in processed_ids:
        if image_id not in crop_id_set:
            db.execute(
                "DELETE FROM region_embeddings WHERE scope=? AND ref_id=? "
                "AND space=? AND model=?",
                (SCOPE_IMAGE, image_id, PAIR_SPACE, model),
            )
    for i, image_id in enumerate(crop_ids):
        store(SCOPE_IMAGE, image_id, PAIR_SPACE, model, vectors[i])
    mark_indexed(AXIS_INTERACTION, processed_ids)
    return len(crop_ids), len(rows) - len(crop_ids), errors


def _clear_instance_spaces(scope: str, instance_ids: list[int],
                           spaces: tuple[str, ...]) -> None:
    """Remove prior vectors in ``spaces`` for settled instances before storing
    the new pass's accepted crops (or when an instance now yields no evidence)."""
    if not instance_ids or not spaces:
        return
    ids = sorted({int(i) for i in instance_ids})
    sp_marks = ",".join("?" * len(spaces))
    for start in range(0, len(ids), 400):
        chunk = ids[start:start + 400]
        id_marks = ",".join("?" * len(chunk))
        db.execute(
            f"DELETE FROM region_embeddings WHERE scope=? "
            f"AND space IN ({sp_marks}) AND ref_id IN ({id_marks})",
            (scope, *spaces, *chunk))


def index_clothing_batch(rows: list, dino_model: str, clip_model: str) -> tuple[int, int, list[str]]:
    """Compute and store clothing vectors for a batch of *images*.

    ``rows`` are image rows; every pose instance in them is cropped into upper
    and lower body and embedded three ways. Cost is why this axis is opt-in:
    up to 2 crops per person and two model passes over each.

    Returns (instances_with_vectors, images_without_any, errors).
    """
    from . import models as clip_models
    from .image_io import oriented_rgb
    from . import pose as pose_mod

    threshold = float(pose_mod.config()["visibility_threshold"])
    image_ids = [int(r["id"]) for r in rows]
    instances = _load_pose_instances_by_image(image_ids, "id, image_id, bbox, kp2d")

    crops: list[Image.Image] = []
    masks: list[np.ndarray] = []
    keys: list[tuple[int, str]] = []          # (pose_instance_id, part)
    errors: list[str] = []
    covered_images: set[int] = set()
    processed_ids: list[int] = []             # opened without error: axis is done with them
    for row in rows:
        rows_for_image = instances.get(int(row["id"]), [])
        if not rows_for_image:
            processed_ids.append(int(row["id"]))   # no people, nothing to crop
            continue
        try:
            with Image.open(row["path"]) as img:
                rgb = oriented_rgb(img)
        except Exception as exc:
            errors.append(f"{row['path']}: {exc}")
            continue
        processed_ids.append(int(row["id"]))
        for instance_id, part, crop, mask in _parsed_garments(rgb, rows_for_image, threshold):
            crops.append(crop)
            masks.append(mask)
            keys.append((instance_id, part))
            covered_images.add(int(row["id"]))

    settled_instance_ids = [
        int(inst["id"]) for image_id in processed_ids
        for inst in instances.get(image_id, [])
    ]
    if not crops:
        # No usable garment crop anywhere in this batch is a real answer, not a
        # failure: clear any older vectors for those people and mark them done.
        _clear_instance_spaces(SCOPE_POSE_INSTANCE, settled_instance_ids, CLOTH_SPACES)
        mark_indexed(AXIS_CLOTHING, processed_ids)
        return 0, len(rows), errors

    dino_vecs, clip_vecs, embed_errors = _embed_garments(crops, masks, dino_model, clip_model)
    errors.extend(embed_errors)
    has_dino = dino_vecs is not None and any(v is not None for v in dino_vecs)
    if not has_dino and clip_vecs is None:
        return 0, 0, errors

    _clear_instance_spaces(SCOPE_POSE_INSTANCE, settled_instance_ids, CLOTH_SPACES)
    stored_instances = _store_garments(
        SCOPE_POSE_INSTANCE, keys, crops, masks,
        dino_vecs, clip_vecs, dino_model, clip_model, RECIPE_BOX)
    mark_indexed(AXIS_CLOTHING, processed_ids)
    return len(stored_instances), len(rows) - len(covered_images), errors


# ---------- storage ----------

def store(scope: str, ref_id: int, space: str, model: str, vector: np.ndarray) -> None:
    db.execute(
        "INSERT OR REPLACE INTO region_embeddings(scope, ref_id, space, model, vector) "
        "VALUES (?,?,?,?,?)",
        (scope, ref_id, space, model, np.asarray(vector, dtype=np.float32).tobytes()))


def get_vector(scope: str, ref_id: int, space: str, model: str) -> np.ndarray | None:
    rows = db.query(
        "SELECT vector FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (scope, ref_id, space, model))
    if not rows:
        return None
    return util.from_f32_blob(rows[0]["vector"])


def forget_image(image_id: int) -> None:
    """Drop every region vector derived from one image, and reopen its axes.

    `region_embeddings.ref_id` is polymorphic, so it cannot carry a foreign key
    the way pose_dino_embeddings does — nothing deletes these rows for us. Two
    call sites need it:

      * a file that changed on disk: its scene/interaction vectors describe the
        *old* pixels and would keep ranking, because the matrices only filter on
        `images.missing`, not on `indexed_at`;
      * a re-run of pose detection: pose_instances rows are deleted and
        reinserted with new ids, so the clothing vectors keyed on the old ids
        become unreachable garbage that accumulates on every re-index.

    Clearing the marks as well is what makes the axes rebuild afterwards.
    """
    db.execute("DELETE FROM region_embeddings WHERE scope=? AND ref_id=?",
               (SCOPE_IMAGE, image_id))
    forget_instances(image_id)
    marks = ", ".join(f"{c}=NULL" for c in AXIS_MARK_COLUMN.values())
    db.execute(f"UPDATE images SET {marks} WHERE id=?", (image_id,))


def forget_instances(image_id: int) -> None:
    """Drop the person-scoped vectors (clothing) of one image's pose instances.
    Call this *before* deleting the pose_instances rows themselves."""
    db.execute(
        f"DELETE FROM region_embeddings WHERE scope=? AND ref_id IN "
        f"(SELECT id FROM pose_instances WHERE image_id=?)",
        (SCOPE_POSE_INSTANCE, image_id))


def forget_fallback_clothing(conn=None) -> tuple[int, int]:
    """Drop the clothing vectors that came from the old full-width fallback.

    The joint-less fallback used to split the person box across its *whole*
    width, so anyone with an arm out got a "torso" crop that was largely
    background (see body_boxes). Those vectors are already in the table and no
    re-run would notice: `cloth_indexed_at` says the image is done.

    Only the parts that actually took the fallback are dropped — an image where
    the joints were visible is untouched, so this costs the user nothing beyond
    re-embedding the crops that were wrong. Returns (instances, images).

    ``conn`` lets a schema migration run this inside its own transaction; the
    module's own helpers commit per statement, which would break the migration
    runner's all-or-nothing guarantee.
    """
    from . import pose as pose_mod

    sql = ("SELECT pi.id, pi.image_id, pi.kp2d FROM pose_instances pi "
           "WHERE pi.bbox IS NOT NULL")
    threshold = float(pose_mod.config()["visibility_threshold"])
    rows = conn.execute(sql).fetchall() if conn is not None else db.query(sql)
    write = conn.executemany if conn is not None else db.executemany
    victims: list[tuple[int, str]] = []       # (instance_id, part)
    images: set[int] = set()
    for row in rows:
        if row["kp2d"] is None:
            continue
        kp = np.frombuffer(row["kp2d"], dtype=np.float32)
        if kp.size < pose_mod.N_KEYPOINTS * 3:
            continue
        kp = kp.reshape(pose_mod.N_KEYPOINTS, 3)
        sh = any(_visible(kp, i, threshold) for i in (pose_mod.L_SH, pose_mod.R_SH))
        hip = any(_visible(kp, i, threshold) for i in (pose_mod.L_HIP, pose_mod.R_HIP))
        low = any(_visible(kp, i, threshold) for i in
                  (pose_mod.L_KN, pose_mod.R_KN, pose_mod.L_AN, pose_mod.R_AN))
        parts = []
        if not (sh and hip):
            parts.append("upper")
        if not (hip and low):
            parts.append("lower")
        for part in parts:
            victims.append((int(row["id"]), part))
        if parts:
            images.add(int(row["image_id"]))
    if not victims:
        return 0, 0
    write("DELETE FROM region_embeddings WHERE scope=? AND ref_id=? AND space=?",
          [(SCOPE_POSE_INSTANCE, iid, cloth_space(part, family))
           for iid, part in victims for family in CLOTH_FAMILIES])
    write("UPDATE images SET cloth_indexed_at=NULL WHERE id=?",
          [(i,) for i in sorted(images)])
    return len({i for i, _ in victims}), len(images)


# ---------- the same axes, on video frames ----------
#
# A frame is addressed by (video_id, ts), never by an id: `video_frames` is
# written with INSERT OR REPLACE, so its rowid changes under a re-index, and the
# same instant already has two rows (CLIP and DINO). Frame-scoped vectors
# therefore live in their own table rather than in region_embeddings, whose
# ref_id is a single INTEGER. Person-scoped vectors keep using region_embeddings
# because video_pose_instances.id *is* a usable id — as long as it is forgotten
# before it is reissued.

def store_frame(video_id: int, ts: float, space: str, model: str,
                vector: np.ndarray) -> None:
    db.execute(
        "INSERT OR REPLACE INTO video_frame_regions(video_id, ts, space, model, vector) "
        "VALUES (?,?,?,?,?)",
        (int(video_id), float(ts), space, model,
         np.asarray(vector, dtype=np.float32).tobytes()))


def get_frame_vector(video_id: int, ts: float, space: str,
                     model: str) -> np.ndarray | None:
    rows = db.query(
        "SELECT vector FROM video_frame_regions "
        "WHERE video_id=? AND ts=? AND space=? AND model=?",
        (int(video_id), float(ts), space, model))
    if not rows:
        return None
    return util.from_f32_blob(rows[0]["vector"])


def video_person_bboxes(video_id: int, ts: float) -> list[list[float]]:
    """The person boxes of one frame, for masking them out of its scene."""
    out: list[list[float]] = []
    for row in db.query(
            "SELECT bbox FROM video_pose_instances "
            "WHERE video_id=? AND ts=? AND bbox IS NOT NULL ORDER BY person_idx",
            (int(video_id), float(ts))):
        try:
            box = json.loads(row["bbox"])
        except (TypeError, ValueError):
            continue
        if isinstance(box, list) and len(box) == 4:
            out.append([float(v) for v in box])
    return out


def mark_video_frame(video_id: int, ts: float, axis: str, *,
                     state: str | None = None, detail=None) -> None:
    """Record that this axis looked at this frame, and optionally what it found.

    ``state`` / ``detail`` are the frame's build record (the photo side keeps
    the same thing in ``artifact_status``, which cannot address a frame). The
    older axes leave them NULL: "looked at, outcome not recorded".
    """
    if detail is not None and not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=False)
    db.execute(
        "INSERT OR REPLACE INTO video_axis_scans"
        "(video_id, ts, axis, scanned_at, state, detail) VALUES (?,?,?,?,?,?)",
        (int(video_id), float(ts), axis, db.now(), state, detail))


def video_person_prompts(video_id: int, ts: float) -> list[dict]:
    """The frame counterpart of :func:`person_prompts`: SAM2's prompts, in
    detector order, each carrying its ``video_pose_instances.id``."""
    out: list[dict] = []
    for row in db.query(
            "SELECT id, bbox, kp2d FROM video_pose_instances "
            "WHERE video_id=? AND ts=? AND bbox IS NOT NULL ORDER BY person_idx",
            (int(video_id), float(ts))):
        try:
            box = json.loads(row["bbox"])
        except (TypeError, ValueError):
            continue
        if not (isinstance(box, list) and len(box) == 4):
            continue
        kp = None
        if row["kp2d"]:
            kp = util.from_f32_blob(row["kp2d"])
            kp = kp.reshape(-1, 3) if kp.size and kp.size % 3 == 0 else None
        out.append({"id": int(row["id"]), "bbox": [float(v) for v in box], "kp2d": kp})
    return out


def pending_video_frames(axis: str, model: str, limit: int | None = None) -> list:
    """Sampled frames this axis has not looked at yet.

    Gated on the frame existing for the *primary* model, because that is the row
    the sampler writes and the one the thumbnail is named after. Progress is a
    scan row rather than "does a vector exist", for the same reason as the photo
    side: producing no vector is a legitimate answer (people fill the frame, no
    person is visible) and would otherwise be retried on every run.

    Clothing and exposure consume NudeNet boxes, so a newer NudeNet scan on
    this frame invalidates this axis (same rule as ``_stale_sql`` on photos;
    see ``frame_scan_current_sql``).
    """
    sql = f"""SELECT f.video_id, f.ts, v.path FROM video_frames f
             JOIN videos v ON v.id = f.video_id
             WHERE v.missing = 0 AND f.model = ?
               AND NOT EXISTS (SELECT 1 FROM video_axis_scans s
                               WHERE s.video_id = f.video_id AND s.ts = f.ts
                                 AND s.axis = ? AND {frame_scan_current_sql(axis)})
             ORDER BY f.video_id, f.ts"""
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql, (model, axis))


def forget_video_frame_instances(video_id: int, ts: float) -> None:
    """Drop the person-scoped vectors of one frame's poses.

    Call this *before* deleting the video_pose_instances rows themselves —
    `pose.index_video_frame` reissues their ids on every rescan, and nothing
    else would ever reach the vectors keyed on the old ones. This is the video
    counterpart of `forget_instances`, and the only reason
    SCOPE_VIDEO_POSE_INSTANCE is allowed to use an id at all.
    """
    db.execute(
        "DELETE FROM region_embeddings WHERE scope=? AND ref_id IN "
        "(SELECT id FROM video_pose_instances WHERE video_id=? AND ts=?)",
        (SCOPE_VIDEO_POSE_INSTANCE, int(video_id), float(ts)))
    db.execute("DELETE FROM video_axis_scans WHERE video_id=? AND ts=?",
               (int(video_id), float(ts)))


def forget_video(video_id: int | None = None) -> None:
    """Drop every axis vector derived from one video, or from all of them.

    `video_frame_regions` and `video_axis_scans` cascade from `videos`, so this
    is only needed when the video row outlives its frames: a preset change, a
    re-index, or a file whose bytes changed. The person-scoped vectors cascade
    from nothing at all and are the reason this exists.
    """
    if video_id is None:
        db.execute("DELETE FROM region_embeddings WHERE scope=?",
                   (SCOPE_VIDEO_POSE_INSTANCE,))
        db.execute("DELETE FROM video_frame_regions")
        db.execute("DELETE FROM video_axis_scans")
        return
    db.execute(
        "DELETE FROM region_embeddings WHERE scope=? AND ref_id IN "
        "(SELECT id FROM video_pose_instances WHERE video_id=?)",
        (SCOPE_VIDEO_POSE_INSTANCE, int(video_id)))
    db.execute("DELETE FROM video_frame_regions WHERE video_id=?", (int(video_id),))
    db.execute("DELETE FROM video_axis_scans WHERE video_id=?", (int(video_id),))


def index_video_frame_axes(video_id: int, ts: float, rgb: Image.Image,
                           dino_model: str | None,
                           axes: tuple[str, ...] | None = None) -> dict[str, int]:
    """Every model-cheap axis of one already-decoded frame, in one place.

    Called from the two sides that must not disagree: the sampler, which has the
    frame in memory anyway, and the backfill, which re-reads the cached
    thumbnail. Both hand in a PIL image, so neither has to know where the pixels
    came from, and a frame indexed by one path is indistinguishable from a frame
    indexed by the other.

    `dino_model` of None (DINOv2 off) still measures exposure: that axis is
    arithmetic over pixels and must not wait for a download. Returns what was
    actually stored per axis; a zero is a real answer, not a failure.
    """
    from . import pose as pose_mod

    wanted = tuple(axes) if axes else VIDEO_FRAME_AXES
    out = {a: 0 for a in VIDEO_REQUESTABLE_AXES}
    forward = None                   # one DINO forward, shared by both scene recipes
    if dino_model and (AXIS_SCENE in wanted or AXIS_SCENE_SAM2 in wanted):
        forward = visual_model.embed_images_with_patches([rgb], key=dino_model)
    if dino_model and AXIS_SCENE in wanted:
        cls, patches, geometry = forward
        mask = foreground_mask(video_person_bboxes(video_id, ts), geometry, rgb.size)
        vector = scene_vector(patches[0], mask)
        if vector is not None:
            store_frame(video_id, ts, SCENE_SPACE, dino_model, vector)
            out[AXIS_SCENE] = 1
        mark_video_frame(video_id, ts, AXIS_SCENE)
        # The CLS half of the same forward pass is the overall axis, and it goes
        # to `video_frames` as a second row rather than here: video_frame_matrix
        # is already keyed by model, so that axis gets a whole space for free.
        # thumb and sharpness are copied from whatever row already exists —
        # both describe the instant, not the model, and the ranking reads
        # sharpness by (video_id, ts) whichever space it ranked in.
        db.execute(
            "INSERT OR REPLACE INTO "
            "video_frames(video_id, ts, model, vector, thumb, sharpness) "
            "SELECT ?,?,?,?, COALESCE(MAX(thumb), 0), MAX(sharpness) "
            "FROM video_frames WHERE video_id=? AND ts=?",
            (int(video_id), float(ts), dino_model,
             np.asarray(cls[0], dtype=np.float32).tobytes(),
             int(video_id), float(ts)))

    instances = db.query(
        "SELECT id, kp2d, bbox FROM video_pose_instances WHERE video_id=? AND ts=? "
        "ORDER BY person_idx", (int(video_id), float(ts)))
    if instances and AXIS_EXPOSURE in wanted:
        work = rgb.copy()
        work.thumbnail((COVER_WORK_SIDE, COVER_WORK_SIDE))
        ycc = np.asarray(work.convert("YCbCr"), dtype=np.uint8)
        threshold = float(pose_mod.config()["visibility_threshold"])
        covers = nudenet_coverage(SCOPE_VIDEO_POSE_INSTANCE,
                                  [int(inst["id"]) for inst in instances])
        for inst in instances:
            kp = np.frombuffer(inst["kp2d"], dtype=np.float32)
            if kp.size < pose_mod.N_KEYPOINTS * 3:
                continue
            vector = coverage_vector(
                ycc, kp.reshape(pose_mod.N_KEYPOINTS, 3), threshold,
                covers.get(int(inst["id"])))
            if vector is None:
                continue
            store(SCOPE_VIDEO_POSE_INSTANCE, int(inst["id"]),
                  COVER_SPACE, COVER_MODEL, vector)
            out[AXIS_EXPOSURE] += 1
    if AXIS_EXPOSURE in wanted:
        mark_video_frame(video_id, ts, AXIS_EXPOSURE)
    if dino_model and AXIS_CLOTHING in wanted:
        if instances:
            out[AXIS_CLOTHING] = _index_frame_clothing(video_id, ts, rgb, instances,
                                                       dino_model)
        else:
            mark_video_frame(video_id, ts, AXIS_CLOTHING)
    # The SAM2 exposure axis needs no DINOv2, so it rides along even with it off.
    sam2_wanted = [a for a in VIDEO_FRAME_SAM2_AXES if a in wanted
                   and (dino_model or a in DINO_FREE_AXES)]
    if sam2_wanted:
        out.update(_index_frame_sam2(video_id, ts, rgb, instances, dino_model,
                                     sam2_wanted, forward))
    return out


def _index_frame_sam2(video_id: int, ts: float, rgb: Image.Image, instances: list,
                      dino_model: str | None, axes: list[str], forward) -> dict[str, int]:
    """Every SAM2 axis of one frame from **one** segmentation.

    The photo side segments once per axis because its two axes are separate
    batches over separate image lists; here the frame is already decoded and
    both axes want the same silhouettes, so sharing is free.

    Outcomes follow the photo rules exactly and are recorded on the scan row:
    ``ready`` / ``no_evidence`` / ``ambiguous`` are settled; a segmentation or
    encoder failure leaves the scan open so a later backfill retries it.
    """
    from . import person_masks
    from . import pose as pose_mod

    out = {a: 0 for a in axes}
    segmentation = person_masks.segment_people(rgb, video_person_prompts(video_id, ts))
    if segmentation["status"] == person_masks.STATUS_ERROR:
        return out                        # not marked: retry later
    detail = _sam2_detail(segmentation)

    if AXIS_SCENE_SAM2 in axes and forward is not None:
        _cls, patches, geometry = forward
        coverage = visual_model.patch_coverage(segmentation["union"], geometry)
        vector, info = scene_vector_from_coverage(patches[0], coverage)
        scene_detail = detail | {k: v for k, v in info.items() if k != "reason"}
        if vector is None:
            # A re-scan that now finds no background must not leave the
            # previous frame vector ranking (store_frame only ever replaces).
            db.execute("DELETE FROM video_frame_regions WHERE video_id=? AND ts=? "
                       "AND space=? AND model=?",
                       (int(video_id), float(ts), SCENE_SPACE_SAM2, dino_model))
            mark_video_frame(video_id, ts, AXIS_SCENE_SAM2, state="no_evidence",
                             detail={"reason": info["reason"] or "no_background",
                                     **scene_detail})
        else:
            store_frame(video_id, ts, SCENE_SPACE_SAM2, dino_model, vector)
            out[AXIS_SCENE_SAM2] = 1
            state = ("ambiguous" if segmentation["status"] == person_masks.STATUS_AMBIGUOUS
                     else "ready")
            mark_video_frame(video_id, ts, AXIS_SCENE_SAM2, state=state,
                             detail=scene_detail)

    if AXIS_EXPOSURE_SAM2 in axes:
        # Before the clothing branch: that one frees the masks when it is done.
        threshold = float(pose_mod.config()["visibility_threshold"])
        covers = nudenet_coverage(SCOPE_VIDEO_POSE_INSTANCE,
                                  [int(inst["id"]) for inst in instances])
        stored, decisions = (0, []) if not instances else exposure_sam2_people(
            rgb, instances, threshold, segmentation, covers, SCOPE_VIDEO_POSE_INSTANCE)
        state, reason = _exposure_sam2_outcome(decisions, stored)
        cover_detail = _exposure_sam2_detail(segmentation, decisions)
        if reason:
            cover_detail["reason"] = reason
        mark_video_frame(video_id, ts, AXIS_EXPOSURE_SAM2, state=state,
                         detail=cover_detail)
        out[AXIS_EXPOSURE_SAM2] = stored

    if AXIS_CLOTHING_SAM2 in axes:
        from . import garment
        from . import models as clip_models
        nn_rows = (garment.rows_for(SCOPE_VIDEO_POSE_INSTANCE,
                                    [int(inst["id"]) for inst in instances])
                   if instances else {})
        threshold = float(pose_mod.config()["visibility_threshold"])
        accepted, decisions = ([], []) if not instances else silhouette_people(
            rgb, instances, segmentation, threshold=threshold,
            nudenet_rows=nn_rows)
        frame_instance_ids = [int(inst["id"]) for inst in instances]
        stored: dict[int, int] = {}
        if accepted:
            clip_model = clip_models.primary_model()
            crops = [a[2] for a in accepted]
            masks = [a[3] for a in accepted]
            keys = [(a[0], a[1]) for a in accepted]
            color_masks = person_color_weights(accepted)
            dino_vecs, clip_vecs, _errors = _embed_garments(
                crops, masks, dino_model, clip_model)
            has_dino = dino_vecs is not None and any(v is not None for v in dino_vecs)
            if not has_dino and clip_vecs is None:
                return out                # technical failure: scan stays open
            _clear_instance_spaces(SCOPE_VIDEO_POSE_INSTANCE, frame_instance_ids,
                                   CLOTH_SAM2_SPACES)
            stored = _store_garments(SCOPE_VIDEO_POSE_INSTANCE, keys, crops, masks,
                                     dino_vecs, clip_vecs, dino_model, clip_model,
                                     RECIPE_SAM2, color_masks=color_masks)
        else:
            _clear_instance_spaces(SCOPE_VIDEO_POSE_INSTANCE, frame_instance_ids,
                                   CLOTH_SAM2_SPACES)
        _drop_masks(segmentation)
        state, reason = _outcome_of(decisions, sum(stored.values()))
        cloth_detail = _clothing_sam2_detail(segmentation, decisions)
        if reason:
            cloth_detail["reason"] = reason
        mark_video_frame(video_id, ts, AXIS_CLOTHING_SAM2, state=state,
                         detail=cloth_detail)
        out[AXIS_CLOTHING_SAM2] = len(stored)
    return out


def _index_frame_clothing(video_id: int, ts: float, rgb: Image.Image,
                          instances: list, dino_model: str | None) -> int:
    """Upper/lower garment encodings (three families each) for every person in
    this frame — same spaces and models as ``index_clothing_batch``, using scope
    ``video_pose_instance``.

    Crops read the **native-resolution frame**, matching the photo path. Upper
    body crops are often a small fraction of the frame, so downscaling to 512px
    first would compare blurred fabric against sharp photo crops.

    This is the most expensive axis (up to two crops per person, two encoder
    passes each), so callers may exclude it via ``axes`` without saving a decode
    (the frame is already in memory).

    Returns 0 without marking the scan when both encoders fail (technical failure,
    not an empty answer). Color-only vectors are never stored alone (same rule
    as ``index_clothing_batch``).
    """
    from . import models as clip_models
    from . import pose as pose_mod

    threshold = float(pose_mod.config()["visibility_threshold"])
    try:
        parsed = _parsed_garments(rgb, instances, threshold,
                                  scope=SCOPE_VIDEO_POSE_INSTANCE)
    except Exception:
        # A model failure is not "this frame has no clothes": leave the scan
        # marker open so a later backfill can retry it.
        return 0
    crops = [item[2] for item in parsed]
    masks = [item[3] for item in parsed]
    keys = [(item[0], item[1]) for item in parsed]
    frame_instance_ids = [int(inst["id"]) for inst in instances]
    if not crops:
        # "No usable garment crop on this frame" is a real answer: mark the
        # scan so later backfills do not reprocess it (same rule as photos).
        _clear_instance_spaces(SCOPE_VIDEO_POSE_INSTANCE, frame_instance_ids, CLOTH_SPACES)
        mark_video_frame(video_id, ts, AXIS_CLOTHING)
        return 0

    clip_model = clip_models.primary_model()
    dino_vecs, clip_vecs, _errors = _embed_garments(crops, masks, dino_model, clip_model)
    has_dino = dino_vecs is not None and any(v is not None for v in dino_vecs)
    if not has_dino and clip_vecs is None:
        return 0

    _clear_instance_spaces(SCOPE_VIDEO_POSE_INSTANCE, frame_instance_ids, CLOTH_SPACES)
    stored = _store_garments(
        SCOPE_VIDEO_POSE_INSTANCE, keys, crops, masks,
        dino_vecs, clip_vecs, dino_model, clip_model, RECIPE_BOX)
    mark_video_frame(video_id, ts, AXIS_CLOTHING)
    return len(stored)


def video_frame_count() -> int:
    """Number of searchable sampled frames (primary model rows only).

    The secondary DINOv2 row is derived data, not a separate frame.
    """
    from . import models

    return int(db.query(
        "SELECT COUNT(*) c FROM video_frames f JOIN videos v ON v.id = f.video_id "
        "WHERE v.missing = 0 AND f.model = ?", (models.primary_model(),))[0]["c"])


def video_axis_done_count(axis: str) -> int:
    return int(db.query(
        "SELECT COUNT(*) c FROM video_axis_scans s JOIN videos v ON v.id = s.video_id "
        f"WHERE v.missing = 0 AND s.axis = ? AND {frame_scan_current_sql(axis)}",
        (axis,))[0]["c"])


def video_frame_axis_done(axis: str, video_id: int, ts: float) -> bool:
    """Whether this axis has already scanned this frame. Mirrors
    ``image_axis_done``: distinguishes "not backfilled yet" from "scanned with
    no usable output", since only the former offers a runnable action."""
    return bool(db.query(
        "SELECT 1 FROM video_axis_scans s WHERE s.video_id=? AND s.ts=? AND s.axis=? "
        f"AND {frame_scan_current_sql(axis)} LIMIT 1",
        (int(video_id), float(ts), axis)))


def video_frame_vector_count(axis: str, model: str | None) -> int:
    """Number of **frames** that produced a vector (multiple people in one frame
    count once).

    Naturally smaller than ``indexed``: close-ups have no scene, and people
    without usable joints have no exposure vector. Both counts are shown in
    Settings so users do not think indexing is stuck.
    """
    if axis == AXIS_SCENE:
        if model is None:
            return 0
        return int(db.query(
            "SELECT COUNT(*) c FROM video_frame_regions r "
            "JOIN videos v ON v.id = r.video_id "
            "WHERE v.missing = 0 AND r.space = ? AND r.model = ?",
            (SCENE_SPACE, model))[0]["c"])
    if axis == AXIS_SCENE_SAM2:
        if model is None:
            return 0
        return int(db.query(
            "SELECT COUNT(*) c FROM video_frame_regions r "
            "JOIN videos v ON v.id = r.video_id "
            "WHERE v.missing = 0 AND r.space = ? AND r.model = ?",
            (SCENE_SPACE_SAM2, model))[0]["c"])
    if axis == AXIS_CLOTHING_SAM2:
        return int(db.query(
            f"SELECT COUNT(*) c FROM (SELECT DISTINCT p.video_id, p.ts "
            f"FROM region_embeddings r JOIN video_pose_instances p ON p.id = r.ref_id "
            f"JOIN videos v ON v.id = p.video_id "
            f"WHERE v.missing = 0 AND r.scope = ? "
            f"AND r.space IN ({','.join('?' * len(CLOTH_SAM2_SPACES))}))",
            (SCOPE_VIDEO_POSE_INSTANCE, *CLOTH_SAM2_SPACES))[0]["c"])
    if axis == AXIS_CLOTHING:
        # Clothing spans six spaces (upper/lower x dino/clip/color), counted per
        # frame: any match marks the frame as covered. Filter by space because
        # exposure shares the same scope.
        return int(db.query(
            f"SELECT COUNT(*) c FROM (SELECT DISTINCT p.video_id, p.ts "
            f"FROM region_embeddings r JOIN video_pose_instances p ON p.id = r.ref_id "
            f"JOIN videos v ON v.id = p.video_id "
            f"WHERE v.missing = 0 AND r.scope = ? "
            f"AND r.space IN ({','.join('?' * len(CLOTH_SPACES))}))",
            (SCOPE_VIDEO_POSE_INSTANCE, *CLOTH_SPACES))[0]["c"])
    space, cover_model = ((COVER_SPACE_SAM2, COVER_MODEL_SAM2) if axis == AXIS_EXPOSURE_SAM2
                          else (COVER_SPACE, COVER_MODEL))
    return int(db.query(
        "SELECT COUNT(*) c FROM (SELECT DISTINCT p.video_id, p.ts "
        "FROM region_embeddings r JOIN video_pose_instances p ON p.id = r.ref_id "
        "JOIN videos v ON v.id = p.video_id "
        "WHERE v.missing = 0 AND r.scope = ? AND r.space = ? AND r.model = ?)",
        (SCOPE_VIDEO_POSE_INSTANCE, space, cover_model))[0]["c"])


def video_frame_status() -> dict:
    """Backfill status for sampled video frames (Settings card).

    Same shape as ``status()`` on photos, but kept separate because the cost
    profile differs (model inference vs. per-frame ffmpeg seek).
    """
    from . import models, video as video_mod

    model = visual_model.active_key()
    total = video_frame_count()
    pending = len(pending_video_frames(AXIS_EXPOSURE, models.primary_model()))
    exposure = {
        "label": tr("穿著程度(NudeNet 遮/露 + 手腳膚色比例 · 不需模型)"),
        "indexed": video_axis_done_count(AXIS_EXPOSURE),
        "vectors": video_frame_vector_count(AXIS_EXPOSURE, None),
        "eligible": total,
        "pending": pending,
        "model_free": True,
    }
    out = {"model": model, "enabled": video_mod.is_enabled(),
           "frames": total, "spaces": {AXIS_EXPOSURE: exposure},
           "requires": tr("補跑會重新解碼原片(每幀一次 ffmpeg seek),不是讀縮圖 —— "
                          "所以它是手動啟動的,而且可以隨時取消。")}
    out["spaces"][AXIS_EXPOSURE_SAM2] = {
        "label": tr(EXPOSURE_SAM2_LABEL),
        "indexed": video_axis_done_count(AXIS_EXPOSURE_SAM2),
        "vectors": video_frame_vector_count(AXIS_EXPOSURE_SAM2, None),
        "eligible": total,
        "pending": len(pending_video_frames(AXIS_EXPOSURE_SAM2, models.primary_model())),
        **_sam2_download_fields(),
        "outcomes": video_frame_outcomes(AXIS_EXPOSURE_SAM2),
    }
    if model is None:
        out["message"] = tr("DINOv2 目前關閉:場景軸需要它,穿著程度軸不需要,可以照常建立。")
        return out
    out["spaces"][AXIS_SCENE] = {
        "label": tr("場景(去人物背景)"),
        "indexed": video_axis_done_count(AXIS_SCENE),
        "vectors": video_frame_vector_count(AXIS_SCENE, model),
        "eligible": total,
        "pending": len(pending_video_frames(AXIS_SCENE, models.primary_model())),
    }
    out["spaces"][AXIS_CLOTHING] = {
        # Most expensive axis: up to two crops per person, two model passes per
        # crop. Mention the cost in the label so users know what to expect.
        "label": tr("衣著(每個人的上/下半身 · 最貴的一根)"),
        "indexed": video_axis_done_count(AXIS_CLOTHING),
        "vectors": video_frame_vector_count(AXIS_CLOTHING, model),
        "eligible": total,
        "pending": len(pending_video_frames(AXIS_CLOTHING, models.primary_model())),
    }
    for axis, label in ((AXIS_SCENE_SAM2, tr("場景・SAM2 人物輪廓(取代人物框)")),
                        (AXIS_CLOTHING_SAM2,
                         tr("衣著・SAM2 人物輪廓(去背去頭臉 · 裸露區降權)"))):
        out["spaces"][axis] = {
            "label": label,
            "indexed": video_axis_done_count(axis),
            "vectors": video_frame_vector_count(axis, model),
            "eligible": total,
            "pending": len(pending_video_frames(axis, models.primary_model())),
            **_sam2_download_fields(),
            "outcomes": video_frame_outcomes(axis),
        }
    return out


def video_frame_outcomes(axis: str) -> dict[str, int]:
    """ready / no_evidence / ambiguous per frame, from the scan rows."""
    return {row["state"]: int(row["n"]) for row in db.query(
        "SELECT s.state, COUNT(*) n FROM video_axis_scans s "
        "JOIN videos v ON v.id = s.video_id "
        "WHERE v.missing = 0 AND s.axis = ? AND s.state IS NOT NULL "
        f"AND {frame_scan_current_sql(axis)} "
        "GROUP BY s.state", (axis,))}


def indexed_count(space: str, model: str) -> int:
    return db.query(
        "SELECT COUNT(*) c FROM region_embeddings WHERE space=? AND model=?",
        (space, model))[0]["c"]



AXIS_MARK_COLUMN = axis_registry.region_mark_columns()
# These axes consume NudeNet boxes, so a newer NudeNet scan marks them stale.
NUDENET_FED_AXES = (AXIS_CLOTHING, AXIS_EXPOSURE, AXIS_CLOTHING_SAM2, AXIS_EXPOSURE_SAM2)
# nudenet_index.FRAME_AXIS — the scan row NudeNet writes for a frame. Spelled
# out rather than imported: nudenet_index is a heavier module than this needs.
NUDENET_FRAME_AXIS = "nudenet"


def frame_scan_current_sql(axis: str, scan: str = "s") -> str:
    """SQL that is true while the scan row ``scan`` of ``axis`` still stands.

    The frame counterpart of :func:`_stale_sql`:
    an axis fed by NudeNet's boxes is superseded on a frame as soon as that
    frame's NudeNet scan is newer than the axis's own. Every "has this frame
    been done" question on the video side goes through here, so the pending
    list, the coverage count and the per-frame note cannot disagree.
    """
    current = "1"
    if axis in NUDENET_FED_AXES:
        current = (f"NOT EXISTS (SELECT 1 FROM video_axis_scans n "
                   f"WHERE n.video_id = {scan}.video_id AND n.ts = {scan}.ts "
                   f"AND n.axis = '{NUDENET_FRAME_AXIS}' "
                   f"AND n.scanned_at > {scan}.scanned_at)")
    if axis == AXIS_CLOTHING_SAM2:
        # Hand-written/test scan rows may have no detail; production SAM2 rows
        # always carry a recipe.  An older recorded recipe is stale after an
        # algorithm change even when pose/NudeNet timestamps did not move.
        current = (f"({current}) AND ({scan}.detail IS NULL OR "
                   f"COALESCE(json_extract({scan}.detail, '$.recipe'), 0) = "
                   f"{CLOTH_SAM2_RECIPE_VERSION})")
    if axis in SAM2_ARTIFACT_OF:
        # Same rule as the photo side (_stale_sql): silhouettes from an older
        # segmenter recipe are superseded; a row without a version never
        # segmented anything and stands.
        from . import sam2_seg
        version = f"json_extract({scan}.detail, '$.version')"
        current = (f"({current}) AND ({scan}.detail IS NULL OR {version} IS NULL "
                   f"OR {version} = '{sam2_seg.MODEL_VERSION}')")
    return current


# The photo-side outcome row of each SAM2 axis: it records the segmenter
# version (``sam2_seg.MODEL_VERSION``) the silhouettes came from.
SAM2_ARTIFACT_OF = {AXIS_SCENE_SAM2: SCENE_SAM2_ARTIFACT,
                    AXIS_CLOTHING_SAM2: CLOTHING_SAM2_ARTIFACT,
                    AXIS_EXPOSURE_SAM2: EXPOSURE_SAM2_ARTIFACT}


def _recorded(field: str, column: str = "a.detail") -> str:
    """A key of an outcome's detail. ready rows store the detail itself;
    no_evidence/ambiguous rows wrap it as ``{"reason", "detail": {...}}``."""
    return (f"COALESCE(json_extract({column}, '$.{field}'), "
            f"json_extract({column}, '$.detail.{field}'))")


def _stale_sql(axis: str, alias: str = "i.") -> str:
    """SQL true when this image's finished mark for ``axis`` no longer stands.

    Three reasons, any of which re-queues the image: NudeNet re-ran after it
    (axes that crop NudeNet boxes); the SAM2 silhouettes were made by an older
    segmenter recipe (``sam2_seg.MODEL_VERSION``, applied to scene and exposure
    as well); the clothing cut itself is an older recipe
    (``CLOTH_SAM2_RECIPE_VERSION``). A row with no recorded version (a
    no-people outcome never segmented anything) is not stale.

    ``alias`` must qualify the images table (the subqueries correlate on its
    ``id``). Shared by :func:`pending_image_rows`, :func:`axis_done_count` and
    :func:`image_axis_done` so the three can never disagree.
    """
    from . import sam2_seg
    clauses = []
    if axis in NUDENET_FED_AXES:
        column = alias + AXIS_MARK_COLUMN[axis]
        clauses.append(f"{alias}nudenet_indexed_at IS NOT NULL "
                       f"AND ({column} IS NULL OR {column} < {alias}nudenet_indexed_at)")
    artifact = SAM2_ARTIFACT_OF.get(axis)
    if artifact:
        version = _recorded("version")
        outdated = f"({version} IS NOT NULL AND {version} != '{sam2_seg.MODEL_VERSION}')"
        if axis == AXIS_CLOTHING_SAM2:
            outdated += (f" OR COALESCE({_recorded('recipe')}, 0) "
                         f"!= {CLOTH_SAM2_RECIPE_VERSION}")
        clauses.append(f"""EXISTS (SELECT 1 FROM artifact_status a
                           WHERE a.entity_type='image' AND a.entity_id={alias}id
                             AND a.artifact='{artifact}' AND ({outdated}))""")
    return " OR ".join(f"({c})" for c in clauses) or "0"


def pending_image_rows(axis: str, limit: int | None = None) -> list:
    """Images this axis has not looked at yet.

    Both axes need the person boxes, so the gate is `pose_indexed_at` — an
    image that never went through pose detection would otherwise be pooled
    whole (scene) or cropped blind (clothing). This is also why neither axis
    can ride along with the scan: pose runs later, in its own job.

    Progress is tracked by a per-axis timestamp rather than "does a vector
    exist", because *not producing a vector is a legitimate outcome*: a
    close-up has no scene, a back shot may have no usable garment crop. Keying
    off the vector would reprocess those images on every run and leave the
    coverage bar stuck below 100% forever. Comparing the mark against
    `pose_indexed_at` also re-queues an image whose poses were re-detected.

    Clothing and exposure also consume NudeNet boxes (``garment.py``), so a
    newer NudeNet scan re-queues them just like a pose re-run — otherwise rule
    updates or backfills leave stale crops while coverage reports 100%.
    """
    column = AXIS_MARK_COLUMN[axis]
    fresh = _stale_sql(axis, "i.")
    sql = (f"""SELECT i.id, i.path FROM images i
               WHERE i.missing=0 AND i.indexed_at IS NOT NULL
                 AND i.pose_indexed_at IS NOT NULL
                 AND (i.{column} IS NULL OR i.{column} < i.pose_indexed_at
                      OR ({fresh}))
               ORDER BY i.id""")
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql)


def mark_indexed(axis: str, image_ids: list[int]) -> None:
    if not image_ids:
        return
    column = AXIS_MARK_COLUMN[axis]
    db.executemany(f"UPDATE images SET {column}=? WHERE id=?",
                   [(db.now(), int(i)) for i in image_ids])


def eligible_total() -> int:
    """How many images the axes *could* cover — the denominator the Settings
    coverage bar needs."""
    return db.query(
        """SELECT COUNT(*) c FROM images
           WHERE missing=0 AND indexed_at IS NOT NULL AND pose_indexed_at IS NOT NULL"""
    )[0]["c"]


def reach(axis: str, vectors: int) -> dict:
    """How far an axis can actually answer, and the one honest sentence for it.

    Four states, and the difference between the first two is the whole point:

      unbuilt  coverage < 100% — there is work left, and a button to do it.
      empty    finished, and the library contains nothing this axis can see.
      narrow   finished, and it reaches a minority of photos. Normal.
      ready    finished and broad; say nothing.

    Only `unbuilt` is a warning. Telling someone with no two-person photos to
    "build interaction index" is the same lie the coverage fix removed, and pressing the
    button changes nothing — so `empty` and `narrow` are notes, not warnings,
    and the UI must not attach an action to them.
    """
    eligible = eligible_total()
    done = axis_done_count(axis)
    coverage = round(done / eligible, 3) if eligible else 0.0
    words = AXIS_REACH_WORDING[axis]
    if coverage < 0.999:
        state = "unbuilt"
        text = tr("{noun}索引還差 {n} 張沒建,那些照片不會出現在這個方向(設定頁可一鍵建立)。",
                  noun=tr(words["noun"]), n=f"{eligible - done:,}")
    elif vectors == 0:
        state = "empty"
        text = tr("整個圖庫都沒有{what},這個方向沒有東西可比。", what=tr(words["none"]))
    elif eligible and vectors < NARROW_REACH * eligible:
        state = "narrow"
        text = tr("這個方向涵蓋 {n} 張照片(圖庫共 {total} 張)——{reason},所以結果會比其他方向少。",
                  n=f"{vectors:,}", total=f"{eligible:,}", reason=tr(words["reason"]))
    else:
        state, text = "ready", None
    return {"state": state, "images": vectors, "eligible": eligible,
            "coverage": coverage, "text": text}


def cloth_image_reach(dino_model: str, recipe: str = RECIPE_BOX) -> int:
    """How many images the clothing axis can answer for.

    Counted on the dominant DINO family: a person with those has a
    usable garment box, and the other two families are derived from the same
    crop. Distinct images, because the axis ranks photos, not people.
    """
    spaces = [cloth_space(part, "dino", recipe) for part in cloth_parts(recipe)]
    return db.query(
        f"""SELECT COUNT(DISTINCT p.image_id) c FROM region_embeddings r
            JOIN pose_instances p ON p.id = r.ref_id
            JOIN images i ON i.id = p.image_id
            WHERE r.scope=? AND r.model=? AND i.missing=0
              AND r.space IN ({','.join('?' * len(spaces))})""",
        (SCOPE_POSE_INSTANCE, dino_model, *spaces))[0]["c"]


def cover_image_reach(recipe: str = RECIPE_BOX) -> int:
    """How many images the exposure axis can answer for.

    Distinct images, not people: the axis ranks photos. No model argument —
    the vectors are keyed on COVER_MODEL, which is an algorithm and never
    changes underfoot the way a checkpoint does.
    """
    spec = cover_spec(recipe)
    return db.query(
        """SELECT COUNT(DISTINCT p.image_id) c FROM region_embeddings r
           JOIN pose_instances p ON p.id = r.ref_id
           JOIN images i ON i.id = p.image_id
           WHERE r.scope=? AND r.space=? AND r.model=? AND i.missing=0""",
        (SCOPE_POSE_INSTANCE, spec["space"], spec["model"]))[0]["c"]


def axis_done_count(axis: str) -> int:
    column = AXIS_MARK_COLUMN[axis]
    fresh = _stale_sql(axis, "i.")
    return db.query(
        f"""SELECT COUNT(*) c FROM images i
            WHERE i.missing=0 AND i.indexed_at IS NOT NULL AND i.pose_indexed_at IS NOT NULL
              AND i.{column} IS NOT NULL AND i.{column} >= i.pose_indexed_at
              AND NOT ({fresh})"""
    )[0]["c"]


def image_axis_done(axis: str, image_id: int) -> bool:
    """Has the indexer already looked at *this* photo for this axis?

    `reach` answers for the library and cannot answer for one image: at 99.9%
    coverage it says "unbuilt" about every photo, including the close-up that
    is already done and will never have a scene vector — and the direction
    panel then offers a build-index button that changes nothing for it. Same
    predicate as axis_done_count, one row.
    """
    column = AXIS_MARK_COLUMN[axis]
    fresh = _stale_sql(axis, "i.")
    return bool(db.query(
        f"""SELECT 1 FROM images i
            WHERE i.id=? AND i.missing=0 AND i.indexed_at IS NOT NULL
              AND i.pose_indexed_at IS NOT NULL
              AND i.{column} IS NOT NULL AND i.{column} >= i.pose_indexed_at
              AND NOT ({fresh})""",
        (image_id,)))


def person_prompts(image_ids: list[int]) -> dict[int, list[dict]]:
    """Per image, the people SAM2 will be prompted with, in detector order.

    Richer than :func:`person_bboxes` because the silhouette pass also wants
    the keypoints: they become positive prompts and, afterwards, the only
    independent check on whether the returned mask is actually this person.
    """
    if not image_ids:
        return {}
    rows = util.query_in_chunks(
        "SELECT id, image_id, bbox, kp2d FROM pose_instances "
        "WHERE bbox IS NOT NULL AND image_id IN ({holes}) ORDER BY image_id, person_idx",
        image_ids)
    out: dict[int, list[dict]] = {}
    for row in rows:
        try:
            box = json.loads(row["bbox"])
        except (TypeError, ValueError):
            continue
        if not (isinstance(box, list) and len(box) == 4):
            continue
        kp = None
        if row["kp2d"]:
            kp = util.from_f32_blob(row["kp2d"])
            kp = kp.reshape(-1, 3) if kp.size and kp.size % 3 == 0 else None
        out.setdefault(int(row["image_id"]), []).append(
            {"id": int(row["id"]), "bbox": [float(v) for v in box], "kp2d": kp})
    return out


def person_bboxes(image_ids: list[int]) -> dict[int, list[list[float]]]:
    if not image_ids:
        return {}
    rows = util.query_in_chunks(
        "SELECT image_id, bbox FROM pose_instances "
        "WHERE bbox IS NOT NULL AND image_id IN ({holes})",
        image_ids)
    out: dict[int, list[list[float]]] = {}
    for row in rows:
        try:
            box = json.loads(row["bbox"])
        except (TypeError, ValueError):
            continue
        if isinstance(box, list) and len(box) == 4:
            out.setdefault(int(row["image_id"]), []).append([float(v) for v in box])
    return out


# ---------- indexing ----------

def index_scene_batch(rows: list, model: str) -> tuple[int, int, list[str]]:
    """Compute and store scene vectors for a batch of image rows.

    Returns (stored, skipped_no_scene, errors). One DINO forward per image —
    the same one that would produce its whole-frame vector, so the scene axis
    costs no extra model time beyond this backfill pass.
    """
    from .image_io import oriented_rgb

    images, keep_rows, errors = [], [], []
    for row in rows:
        try:
            with Image.open(row["path"]) as img:
                images.append(oriented_rgb(img))
            keep_rows.append(row)
        except Exception as exc:
            errors.append(f"{row['path']}: {exc}")
    if not images:
        return 0, 0, errors

    _, patches, geometry = visual_model.embed_images_with_patches(images, key=model)
    boxes = person_bboxes([int(r["id"]) for r in keep_rows])
    stored = skipped = 0
    for i, row in enumerate(keep_rows):
        image_id = int(row["id"])
        mask = foreground_mask(boxes.get(image_id, []), geometry, images[i].size)
        vector = scene_vector(patches[i], mask)
        if vector is None:
            db.execute(
                "DELETE FROM region_embeddings WHERE scope=? AND ref_id=? "
                "AND space=? AND model=?",
                (SCOPE_IMAGE, image_id, SCENE_SPACE, model),
            )
            skipped += 1                 # people fill the frame: no scene to store
            continue
        store(SCOPE_IMAGE, image_id, SCENE_SPACE, model, vector)
        stored += 1
    mark_indexed(AXIS_SCENE, [int(r["id"]) for r in keep_rows])
    return stored, skipped, errors


def index_scene_sam2_batch(rows: list, model: str,
                           device: str | None = None) -> dict:
    """Scene vectors built from SAM2 silhouettes instead of person boxes.

    Same DINO forward as :func:`index_scene_batch` — one per image, shared with
    nothing — but the foreground it subtracts is a per-person silhouette rather
    than a filled rectangle, and the subtraction is *soft*: a patch cell 30%
    covered by a person votes at 0.7 instead of being rounded to nothing.

    Every image gets an ``artifact_status`` row whose state distinguishes the
    three completed outcomes the plan requires (§3.3): ``ready``, ``no_evidence``
    (a close-up genuinely has no background) and ``ambiguous`` (silhouettes that
    could not be verified). Only a decode or model failure is ``failed``. The
    row's detail carries the per-person scores and rejection reasons so the
    inspection page can explain a result without re-running inference.

    Returns a counter dict; the caller reports it as job progress.
    """
    from . import artifacts, person_masks, sam2_seg
    from .image_io import oriented_rgb

    counts = {"stored": 0, "no_scene": 0, "ambiguous": 0, "errors": [],
              "fallback_images": 0, "people": 0, "people_ready": 0}
    images, keep_rows = [], []
    for row in rows:
        try:
            with Image.open(row["path"]) as img:
                images.append(oriented_rgb(img))
            keep_rows.append(row)
        except Exception as exc:
            counts["errors"].append(f"{row['path']}: {exc}")
            artifacts.failed("image", int(row["id"]), SCENE_SAM2_ARTIFACT,
                             f"{type(exc).__name__}: {exc}", model=model)
    if not images:
        return counts

    people = person_prompts([int(r["id"]) for r in keep_rows])
    # SAM2 runs per image (its prompts differ per image); DINO is batched, so
    # segment first and keep only what the pooling needs.
    segmented = []
    for row, image in zip(keep_rows, images):
        segmented.append(person_masks.segment_people(
            image, people.get(int(row["id"]), []), device=device))

    _, patches, geometry = visual_model.embed_images_with_patches(images, key=model)
    marked: list[int] = []
    for index, row in enumerate(keep_rows):
        image_id = int(row["id"])
        result = segmented[index]
        detail = _sam2_detail(result)
        if result["status"] == person_masks.STATUS_ERROR:
            counts["errors"].append(f"{row['path']}: {result.get('reason')}")
            artifacts.failed("image", image_id, SCENE_SAM2_ARTIFACT,
                             str(result.get("reason")), model=model, detail=detail)
            continue                     # deliberately not marked: retry later
        coverage = visual_model.patch_coverage(result["union"], geometry)
        vector, info = scene_vector_from_coverage(patches[index], coverage)
        detail |= {k: v for k, v in info.items() if k != "reason"}
        counts["people"] += len(result["people"])
        counts["people_ready"] += sum(
            1 for p in result["people"] if p.status == person_masks.STATUS_READY)
        if "box" in result["union_sources"]:
            counts["fallback_images"] += 1
        if vector is None:
            db.execute(
                "DELETE FROM region_embeddings WHERE scope=? AND ref_id=? "
                "AND space=? AND model=?",
                (SCOPE_IMAGE, image_id, SCENE_SPACE_SAM2, model),
            )
            counts["no_scene"] += 1
            _record_sam2_artifact(image_id, SCENE_SAM2_ARTIFACT, "no_evidence",
                                  info["reason"] or "no_background", model, detail)
        else:
            store(SCOPE_IMAGE, image_id, SCENE_SPACE_SAM2, model, vector)
            counts["stored"] += 1
            if result["status"] == person_masks.STATUS_AMBIGUOUS:
                counts["ambiguous"] += 1
                _record_sam2_artifact(image_id, SCENE_SAM2_ARTIFACT, "ambiguous",
                                      "unverified_silhouettes", model, detail)
            else:
                _record_sam2_artifact(image_id, SCENE_SAM2_ARTIFACT, "ready",
                                      None, model, detail)
        marked.append(image_id)
    mark_indexed(AXIS_SCENE_SAM2, marked)
    return counts


def _sam2_detail(result: dict) -> dict:
    """The part of a segmentation result worth keeping in the status row.

    Masks are deliberately not stored: at full resolution they would dwarf the
    library, and the inspection page can re-segment one image on demand. What
    is kept is everything needed to *explain* an outcome without inference.
    """
    return {
        "version": result.get("version"),
        "device": result.get("device"),
        "seconds": result.get("seconds"),
        "status": result.get("status"),
        "sources": result.get("union_sources", []),
        "people": [{"instance_id": p.instance_id, "status": p.status,
                    "reason": p.reason, "box": list(p.box_px), **p.scores}
                   for p in result.get("people", [])],
    }


# ---------- clothing: NudeNet garment box ∧ SAM2 silhouette ----------

# A garment region needs at least this many of the person's *own* pixels inside
# the garment box, counted at the image's native resolution. An absolute count
# rather than a share of the body, on purpose (plan §2.5): a bikini top is a
# small fraction of a person and still a perfectly recognisable garment. The
# value is MIN_CROP_SIDE squared — the "too small to carry detail" line the box
# recipe already draws — and is a starting point to tune on the development
# split, not a measured constant.
CLOTH_SAM2_MIN_PIXELS = MIN_CROP_SIDE * MIN_CROP_SIDE
# Bumped whenever the intersection rule changes; stored in every outcome row so
# a vector can be traced to the rule that produced it.
CLOTH_SAM2_RECIPE_VERSION = 6
# v1-v4 cut garment box ∧ silhouette per upper/lower part (v3 grew a
# FEMALE_GENITALIA_COVERED lower box to the hips, v4 dropped face-chroma colour
# weighting).  v5 indexed the whole owned silhouette as one ``person`` crop.
# v6 excludes the head/face (preventing face/hair identity bias) and soft-downweights
# NudeNet EXPOSED bare-skin regions inside the silhouette (0.08 for DINO, 0.0
# for colour) while preserving garments/accessories anywhere on the body.
# Kept strictly below visual_model.GARMENT_THIN_PATCH_FLOOR (0.10) and
# GARMENT_MIN_PATCH_WEIGHT (0.20), yet > 0 so masked_rgb keeps a natural
# body outline for CLIP rather than painting grey censor blocks over skin.
CLOTH_SAM2_EXPOSED_WEIGHT = 0.08
SAM2_FACE_LABELS = frozenset({"FACE_FEMALE", "FACE_MALE"})
SAM2_COVERED_LABELS = frozenset({
    "FEMALE_BREAST_COVERED", "BELLY_COVERED", "FEMALE_GENITALIA_COVERED",
    "BUTTOCKS_COVERED", "ANUS_COVERED", "FEET_COVERED", "ARMPITS_COVERED",
})
SAM2_EXPOSED_LABELS = frozenset({
    "FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED", "BELLY_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED", "ANUS_EXPOSED",
})


def _box_pixels(box, width: int, height: int) -> tuple[int, int, int, int]:
    """Normalised box -> clamped pixel box, with exactly crop_box's rounding."""
    left = max(0, int(box[0] * width))
    top = max(0, int(box[1] * height))
    right = min(width, int(np.ceil(box[2] * width)))
    bottom = min(height, int(np.ceil(box[3] * height)))
    return left, top, right, bottom


def head_exclusion_mask(size: tuple[int, int], kp: np.ndarray | None,
                        threshold: float, nudenet_row: dict | None = None,
                        settings=None) -> np.ndarray:
    """Boolean (height, width) mask of this person's face/head region.

    Removes face and crown hair so clothing similarity does not degenerate into
    matching the same person's face or hairstyle. Guarded by the neck-to-head
    plane whenever the neck or shoulders are visible, so chokers, collars,
    shoulder straps and arms raised beside the head are never cut out.
    """
    from . import nudenet_index
    from . import pose as pose_mod

    width, height = int(size[0]), int(size[1])
    mask = np.zeros((height, width), dtype=bool)
    if width <= 0 or height <= 0:
        return mask

    head_pts: list[tuple[float, float]] = []
    neck_pt: tuple[float, float] | None = None
    person_bbox = None
    if kp is not None and len(kp) >= pose_mod.N_KEYPOINTS:
        for idx in (pose_mod.HEAD, pose_mod.NOSE, pose_mod.L_EYE,
                    pose_mod.R_EYE, pose_mod.L_EAR, pose_mod.R_EAR):
            if kp[idx][2] >= threshold and 0.0 <= kp[idx][0] <= 1.0 and 0.0 <= kp[idx][1] <= 1.0:
                head_pts.append((float(kp[idx][0]) * width, float(kp[idx][1]) * height))
        if kp[pose_mod.NECK][2] >= threshold:
            neck_pt = (float(kp[pose_mod.NECK][0]) * width,
                       float(kp[pose_mod.NECK][1]) * height)
        else:
            sh = [(float(kp[i][0]) * width, float(kp[i][1]) * height)
                  for i in (pose_mod.L_SH, pose_mod.R_SH) if kp[i][2] >= threshold]
            if len(sh) == 2:
                neck_pt = ((sh[0][0] + sh[1][0]) * 0.5, (sh[0][1] + sh[1][1]) * 0.5)

    face_boxes_px: list[tuple[int, int, int, int]] = []
    if nudenet_row:
        try:
            crop = (json.loads(nudenet_row["crop"])
                    if isinstance(nudenet_row["crop"], str) else nudenet_row["crop"])
            raw_boxes = (json.loads(nudenet_row["boxes"])
                         if isinstance(nudenet_row["boxes"], str) else nudenet_row["boxes"])
        except (TypeError, ValueError, KeyError):
            crop, raw_boxes = None, None
        if crop and crop.get("crop_box") and raw_boxes:
            rules = settings or nudenet_index.rules()
            person_bbox = crop.get("bbox")
            for b in raw_boxes:
                if b.get("label") not in SAM2_FACE_LABELS or float(b.get("score", 0.0)) < rules.min_score:
                    continue
                img_box = nudenet_index.to_image_coords(b["box"], crop)
                # Accept face boxes slightly above the pose box (a detector bbox
                # often clips the forehead), but reject a neighbour's face far away.
                if person_bbox and len(person_bbox) == 4:
                    bx0, by0, bx1, by1 = (float(v) for v in person_bbox)
                    bw_n = max(1e-4, bx1 - bx0)
                    bh_n = max(1e-4, by1 - by0)
                    fcx = (img_box[0] + img_box[2]) * 0.5
                    fcy = (img_box[1] + img_box[3]) * 0.5
                    if not (bx0 - 0.25 * bw_n <= fcx <= bx1 + 0.25 * bw_n
                            and by0 - 0.35 * bh_n <= fcy <= by1 + 0.15 * bh_n):
                        continue
                fx0, fy0, fx1, fy1 = _box_pixels(img_box, width, height)
                fw, fh = fx1 - fx0, fy1 - fy0
                if fw <= 0 or fh <= 0:
                    continue
                px = int(round(fw * 0.12))
                ptop = int(round(fh * 0.25))
                face_boxes_px.append((max(0, fx0 - px), max(0, fy0 - ptop),
                                      min(width, fx1 + px), min(height, fy1)))

    head_center: tuple[float, float] | None = None
    if len(head_pts) >= 2:
        cx = sum(p[0] for p in head_pts) / len(head_pts)
        cy = sum(p[1] for p in head_pts) / len(head_pts)
        head_center = (cx, cy)
        spread = max(float(np.hypot(p[0] - cx, p[1] - cy)) for p in head_pts)
        if neck_pt is not None:
            neck_dist = float(np.hypot(cx - neck_pt[0], cy - neck_pt[1]))
            radius = max(spread * 1.35, neck_dist * 0.62)
        else:
            radius = spread * 1.60
        if radius >= 4.0:
            x0 = max(0, int(np.floor(cx - radius)))
            x1 = min(width, int(np.ceil(cx + radius)) + 1)
            y0 = max(0, int(np.floor(cy - radius)))
            y1 = min(height, int(np.ceil(cy + radius)) + 1)
            if x1 > x0 and y1 > y0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
                mask[y0:y1, x0:x1] |= disc
    elif face_boxes_px:
        fx0, fy0, fx1, fy1 = face_boxes_px[0]
        head_center = ((fx0 + fx1) * 0.5, (fy0 + fy1) * 0.5)

    for fx0, fy0, fx1, fy1 in face_boxes_px:
        mask[fy0:fy1, fx0:fx1] = True

    # Guard the neck/collarbone boundary along the body's own head-to-neck axis.
    if neck_pt is not None and head_center is not None and mask.any():
        dx = head_center[0] - neck_pt[0]
        dy = head_center[1] - neck_pt[1]
        norm = float(np.hypot(dx, dy))
        if norm > 2.0:
            ux, uy = dx / norm, dy / norm
            cut_x = neck_pt[0] + 0.15 * dx
            cut_y = neck_pt[1] + 0.15 * dy
            ys, xs = np.nonzero(mask)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            yy, xx = np.ogrid[y0:y1, x0:x1]
            above_neck = ((xx - cut_x) * ux + (yy - cut_y) * uy) > 0.0
            mask[y0:y1, x0:x1] &= above_neck
    return mask


def silhouette_people(rgb: Image.Image, instances: list, segmentation: dict,
                      *, threshold: float | None = None,
                      nudenet_rows: dict[int, dict] | None = None
                      ) -> tuple[list[tuple[int, str, Image.Image, np.ndarray]],
                                 list[dict]]:
    """Every person's de-headed silhouette with bare-skin suppression (recipe v6).

    Returns ``(accepted, decisions)`` with a single ``person`` part so
    garments and accessories anywhere on the body (open shirts, lifted tops,
    aprons, gloves, stockings, boots) stay intact without an upper/lower cut:

    * The head/face is excluded (:func:`head_exclusion_mask`) so face identity
      and hairstyle do not dominate clothing similarity; a headshot with no
      body pixels left settles as ``no_evidence`` (``head_only``).
    * NudeNet ``EXPOSED`` boxes outside any ``COVERED`` box are soft-weighted to
      :data:`CLOTH_SAM2_EXPOSED_WEIGHT` (dropped by DINO's patch threshold when
      real garment patches exist, zeroed in colour by :func:`person_color_weights`,
      while ``masked_rgb`` keeps a clean silhouette for CLIP without painting
      grey rectangles inside the body). A silhouette that is almost entirely
      inside ``EXPOSED`` boxes settles as ``no_evidence`` (``garment_exposed``).

    The silhouette gates refuse rather than degrade: a rejected silhouette is
    no evidence, an ambiguous one stays ambiguous, and neither falls back to
    the detector box.
    """
    from . import garment as garment_mod
    from . import person_masks
    from . import pose as pose_mod

    if threshold is None:
        threshold = float(pose_mod.config()["visibility_threshold"])
    settings = garment_mod.nudenet_index.rules() if nudenet_rows else None

    by_id = {p.instance_id: p for p in segmentation.get("people", [])
             if p.instance_id is not None}
    width, height = rgb.size
    accepted: list[tuple[int, str, Image.Image, np.ndarray]] = []
    decisions: list[dict] = []
    for inst in instances:
        instance_id = int(inst["id"])
        person = by_id.get(instance_id)
        verdict = {"part": CLOTH_PERSON_PART, "pixels": 0}
        decisions.append({"instance_id": instance_id,
                          "silhouette": person.status if person else None,
                          "silhouette_reason": person.reason if person else "no_silhouette",
                          "parts": [verdict]})
        if person is None:
            verdict.update(state="no_evidence", reason="no_silhouette")
            continue
        if not person.usable_for_garments or person.owned is None:
            if person.status == person_masks.STATUS_AMBIGUOUS:
                verdict.update(state="ambiguous", reason="silhouette_ambiguous")
            else:
                verdict.update(state="no_evidence", reason="silhouette_rejected")
            continue
        owned = person.owned
        raw_pixels = int(owned.sum())
        if raw_pixels < CLOTH_SAM2_MIN_PIXELS:
            verdict["pixels"] = raw_pixels
            verdict.update(state="no_evidence", reason="too_few_person_pixels")
            continue

        raw_kp = _row_field(inst, "kp2d")
        if raw_kp is None:
            kp_arr = None
        elif isinstance(raw_kp, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(raw_kp, dtype=np.float32)
            kp_arr = arr.reshape(pose_mod.N_KEYPOINTS, 3) if arr.size >= pose_mod.N_KEYPOINTS * 3 else None
        else:
            arr = np.asarray(raw_kp, dtype=np.float32)
            kp_arr = arr.reshape(-1, 3) if arr.size >= pose_mod.N_KEYPOINTS * 3 else None

        nn_row = (nudenet_rows or {}).get(instance_id)
        head_mask = head_exclusion_mask((width, height), kp_arr, threshold, nn_row, settings)
        body_owned = owned & ~head_mask if head_mask.any() else owned
        head_removed = raw_pixels - int(body_owned.sum())
        if head_removed:
            verdict["head_excluded_pixels"] = head_removed
        pixels = int(body_owned.sum())
        verdict["pixels"] = pixels
        if pixels < CLOTH_SAM2_MIN_PIXELS:
            verdict.update(state="no_evidence", reason="head_only")
            continue

        ys, xs = np.nonzero(body_owned)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if y1 - y0 < MIN_CROP_SIDE or x1 - x0 < MIN_CROP_SIDE:
            verdict.update(state="no_evidence", reason="person_too_small")
            continue
        crop = rgb.crop((x0, y0, x1, y1))
        mask_bool = np.ascontiguousarray(body_owned[y0:y1, x0:x1])

        kept = garment_mod.boxes_in_image_coords(nn_row, settings) if nn_row else None
        if kept:
            cov = np.zeros(mask_bool.shape, dtype=bool)
            exp = np.zeros(mask_bool.shape, dtype=bool)
            for b in kept:
                bx0, by0, bx1, by1 = _box_pixels(b["box"], width, height)
                ix0, iy0 = max(x0, bx0), max(y0, by0)
                ix1, iy1 = min(x1, bx1), min(y1, by1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                if b["label"] in SAM2_COVERED_LABELS:
                    cov[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = True
                elif b["label"] in SAM2_EXPOSED_LABELS:
                    exp[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = True
            bare = mask_bool & exp & ~cov
            if bare.any():
                unexposed = int((mask_bool & ~bare).sum())
                verdict["exposed_pixels"] = int(bare.sum())
                verdict["unexposed_pixels"] = unexposed
                if unexposed < CLOTH_SAM2_MIN_PIXELS:
                    verdict.update(state="no_evidence", reason="garment_exposed")
                    continue
                weighted = mask_bool.astype(np.float32)
                weighted[bare] = CLOTH_SAM2_EXPOSED_WEIGHT
                verdict.update(state="ready", reason=None, crop_px=[x0, y0, x1, y1])
                accepted.append((instance_id, CLOTH_PERSON_PART, crop,
                                 np.ascontiguousarray(weighted)))
                continue

        verdict.update(state="ready", reason=None, crop_px=[x0, y0, x1, y1])
        accepted.append((instance_id, CLOTH_PERSON_PART, crop, mask_bool))
    return accepted, decisions


def person_color_weights(accepted: list[tuple[int, str, Image.Image, np.ndarray]]
                         ) -> list[np.ndarray]:
    """Colour-histogram masks for :func:`silhouette_people` crops (recipe v6).

    Pixels down-weighted as NudeNet ``EXPOSED`` bare skin get zero colour vote so
    skin tone does not dilute the hue/value histogram of partial outfits.
    """
    out: list[np.ndarray] = []
    cutoff = CLOTH_SAM2_EXPOSED_WEIGHT + 1e-4
    for _instance_id, _part, _crop, mask in accepted:
        arr = np.asarray(mask)
        if arr.dtype == np.bool_:
            out.append(arr)
            continue
        weights = arr.astype(np.float32).copy()
        weights[weights <= cutoff] = 0.0
        out.append(np.ascontiguousarray(weights if float(weights.sum()) > 0 else arr))
    return out


def _outcome_of(decisions: list[dict], stored_parts: int) -> tuple[str, str | None]:
    """One image's (or frame's) clothing outcome from its per-part verdicts.

    ``ready`` as soon as anything was stored. Otherwise ``ambiguous`` beats
    ``no_evidence``: "someone's garment is here but cannot be attributed" is a
    different answer from "there is no garment evidence", and only the former
    might change if the other person were not in the shot.
    """
    if stored_parts:
        return "ready", None
    verdicts = [v for person in decisions for v in person["parts"]]
    if not verdicts:
        return "no_evidence", "no_people"
    if any(v.get("state") == "ambiguous" for v in verdicts):
        return "ambiguous", "unattributable_garments"
    reasons: dict[str, int] = {}
    for v in verdicts:
        if v.get("reason"):
            reasons[v["reason"]] = reasons.get(v["reason"], 0) + 1
    return "no_evidence", (max(reasons, key=reasons.get) if reasons else "no_garment")


def _embed_garments(crops: list[Image.Image], masks: list[np.ndarray],
                    dino_model: str | None, clip_model: str
                    ) -> tuple[list | None, np.ndarray | None, list[str]]:
    """DINO + CLIP over garment crops; either may fail independently."""
    from . import models as clip_models
    errors: list[str] = []
    dino_vecs = clip_vecs = None
    if dino_model:
        try:
            dino_vecs = visual_model.embed_masked_images(crops, masks, key=dino_model)
        except Exception as exc:
            errors.append(f"clothing DINO failed: {exc}")
    try:
        clip_vecs = clip_models.embed_images(
            clip_model, [masked_rgb(c, m) for c, m in zip(crops, masks)])
    except Exception as exc:
        errors.append(f"clothing CLIP failed: {exc}")
    return dino_vecs, clip_vecs, errors


def _store_garments(scope: str, keys: list[tuple[int, str]], crops, masks,
                     dino_vecs, clip_vecs, dino_model: str | None, clip_model: str,
                     recipe: str, color_masks=None) -> dict[int, int]:
    """Write every family for every accepted crop; returns parts per instance."""
    stored: dict[int, int] = {}
    for i, (instance_id, part) in enumerate(keys):
        if dino_vecs is not None and dino_vecs[i] is not None:
            store(scope, instance_id, cloth_space(part, "dino", recipe),
                  dino_model, dino_vecs[i])
        if clip_vecs is not None:
            store(scope, instance_id, cloth_space(part, "clip", recipe),
                  clip_model, clip_vecs[i])
        store(scope, instance_id, cloth_space(part, "color", recipe),
              COLOR_MODEL, color_histogram(
                  crops[i], color_masks[i] if color_masks is not None else masks[i]))
        stored[instance_id] = stored.get(instance_id, 0) + 1
    return stored


def _clothing_sam2_detail(segmentation: dict, decisions: list[dict]) -> dict:
    return {"version": segmentation.get("version"),
            "recipe": CLOTH_SAM2_RECIPE_VERSION,
            "device": segmentation.get("device"),
            "seconds": segmentation.get("seconds"),
            "min_pixels": CLOTH_SAM2_MIN_PIXELS,
            "people": decisions}


def _count_reasons(counter: dict, decisions: list[dict]) -> None:
    for verdict in (v for person in decisions for v in person["parts"]):
        if verdict.get("reason"):
            counter[verdict["reason"]] = counter.get(verdict["reason"], 0) + 1


def _drop_masks(segmentation: dict) -> None:
    """Free the full-resolution arrays once the crops have been cut.

    A 19 Mpx photo carries one bool array per person plus the union and the
    contested map; holding a batch of them until the encoders finish is the
    only part of this axis that scales with resolution.
    """
    for person in segmentation.get("people", []):
        person.mask = person.owned = None
    segmentation.pop("union", None)
    segmentation.pop("contested", None)


def index_clothing_sam2_batch(rows: list, dino_model: str, clip_model: str,
                              device: str | None = None) -> dict:
    """Clothing vectors from whole SAM2 silhouettes (recipe v5).

    Same encoders and family weights as :func:`index_clothing_batch`, but one
    crop per person: the whole owned silhouette with the background removed
    (:func:`silhouette_people`), not an upper/lower garment box. Stored in the
    ``cloth_person_*_sam2`` spaces next to the box recipe, which keeps serving
    search until the user switches (plan §4 P4).

    SAM2 runs again here rather than reading a cached silhouette. It costs
    ~0.12 s an image on the target card, and a cache would need its own
    invalidation on every pose re-run and file change for a saving smaller
    than one CLIP pass over the crops.

    Returns a counter dict: ``stored`` (people with at least one garment),
    ``parts``, ``no_clothing`` (images finished without any), ``ambiguous``,
    ``reasons`` (per-part refusal histogram) and ``errors``.
    """
    from . import artifacts, garment, person_masks
    from .image_io import oriented_rgb
    from . import pose as pose_mod

    counts = {"stored": 0, "parts": 0, "no_clothing": 0, "ambiguous": 0,
              "reasons": {}, "errors": []}
    threshold = float(pose_mod.config()["visibility_threshold"])
    image_ids = [int(r["id"]) for r in rows]
    instances = _load_pose_instances_by_image(image_ids, "id, image_id, person_idx, bbox, kp2d")
    all_instance_ids = [
        int(inst["id"]) for plist in instances.values() for inst in plist
    ]
    nn_rows = garment.rows_for(SCOPE_POSE_INSTANCE, all_instance_ids)
    prompts = person_prompts(image_ids)

    crops: list[Image.Image] = []
    masks: list[np.ndarray] = []
    keys: list[tuple[int, str]] = []
    owners: list[int] = []                    # image id per crop
    pending: dict[int, dict] = {}             # image id -> segmentation + decisions
    finished: list[int] = []                  # images this batch settled
    for row in rows:
        image_id = int(row["id"])
        people = instances.get(image_id, [])
        if not people:
            artifacts.no_evidence("image", image_id, CLOTHING_SAM2_ARTIFACT,
                                  "no_people", model=dino_model,
                                  detail={"recipe": CLOTH_SAM2_RECIPE_VERSION,
                                          "people": []})
            counts["no_clothing"] += 1
            finished.append(image_id)
            continue
        try:
            with Image.open(row["path"]) as img:
                rgb = oriented_rgb(img)
        except Exception as exc:
            counts["errors"].append(f"{row['path']}: {exc}")
            artifacts.failed("image", image_id, CLOTHING_SAM2_ARTIFACT,
                             f"{type(exc).__name__}: {exc}", model=dino_model)
            continue
        segmentation = person_masks.segment_people(
            rgb, prompts.get(image_id, []), device=device)
        if segmentation["status"] == person_masks.STATUS_ERROR:
            counts["errors"].append(f"{row['path']}: {segmentation.get('reason')}")
            artifacts.failed("image", image_id, CLOTHING_SAM2_ARTIFACT,
                             str(segmentation.get("reason")), model=dino_model)
            continue                           # not marked: retry later
        accepted, decisions = silhouette_people(
            rgb, people, segmentation, threshold=threshold, nudenet_rows=nn_rows)
        _count_reasons(counts["reasons"], decisions)
        _drop_masks(segmentation)
        pending[image_id] = {"segmentation": segmentation, "decisions": decisions}
        for instance_id, part, crop, mask in accepted:
            crops.append(crop)
            masks.append(mask)
            keys.append((instance_id, part))
            owners.append(image_id)

    stored_by_instance: dict[int, int] = {}
    if crops:
        dino_vecs, clip_vecs, errors = _embed_garments(crops, masks, dino_model, clip_model)
        counts["errors"].extend(errors)
        has_dino = dino_vecs is not None and any(v is not None for v in dino_vecs)
        if not has_dino and clip_vecs is None:
            # Both encoders failed: a technical failure. Images that needed an
            # encoder stay unmarked so a later run retries them; colour alone
            # is not stored (same rule as the box recipe).
            with_crops = set(owners)
            for image_id in with_crops:
                artifacts.failed("image", image_id, CLOTHING_SAM2_ARTIFACT,
                                 "; ".join(errors) or "encoders failed", model=dino_model)
            pending = {i: e for i, e in pending.items() if i not in with_crops}
            crops, masks, keys, owners = [], [], [], []
        else:
            settled_ids = [
                int(inst["id"]) for image_id in pending
                for inst in instances.get(image_id, [])
            ]
            _clear_instance_spaces(SCOPE_POSE_INSTANCE, settled_ids, CLOTH_SAM2_SPACES)
            color_masks = person_color_weights(
                [(iid, part, c, m) for (iid, part), c, m in zip(keys, crops, masks)])
            stored_by_instance = _store_garments(
                SCOPE_POSE_INSTANCE, keys, crops, masks, dino_vecs, clip_vecs,
                dino_model, clip_model, RECIPE_SAM2, color_masks=color_masks)
            if dino_vecs is not None:
                missing = sum(1 for vec in dino_vecs if vec is None)
                if missing:
                    counts["reasons"]["dino_no_patch"] = \
                        counts["reasons"].get("dino_no_patch", 0) + missing
    else:
        settled_ids = [
            int(inst["id"]) for image_id in pending
            for inst in instances.get(image_id, [])
        ]
        _clear_instance_spaces(SCOPE_POSE_INSTANCE, settled_ids, CLOTH_SAM2_SPACES)

    parts_by_image: dict[int, int] = {}
    for image_id in owners:
        parts_by_image[image_id] = parts_by_image.get(image_id, 0) + 1
    for image_id, entry in pending.items():
        stored_parts = parts_by_image.get(image_id, 0)
        state, reason = _outcome_of(entry["decisions"], stored_parts)
        detail = _clothing_sam2_detail(entry["segmentation"], entry["decisions"])
        if state == "ambiguous":
            counts["ambiguous"] += 1
        if state != "ready":
            counts["no_clothing"] += 1
        _record_sam2_artifact(image_id, CLOTHING_SAM2_ARTIFACT, state, reason,
                              dino_model, detail)
        counts["parts"] += stored_parts
        finished.append(image_id)
    counts["stored"] = len(stored_by_instance)
    mark_indexed(AXIS_CLOTHING_SAM2, finished)
    return counts


# ---------- recipe switch (per-axis switch, reversible) ----------
#
# Which mask each switchable axis *searches* with. Building a SAM2 space never
# changes search by itself; only this setting does, per axis, and switching
# back is one write because the box vectors are never deleted.

SWITCHABLE_AXES = (AXIS_SCENE, AXIS_CLOTHING, AXIS_EXPOSURE)
RECIPE_SETTING = {AXIS_SCENE: "region_recipe_scene",
                  AXIS_CLOTHING: "region_recipe_clothing",
                  AXIS_EXPOSURE: "region_recipe_exposure"}
SAM2_AXIS_OF = {AXIS_SCENE: AXIS_SCENE_SAM2, AXIS_CLOTHING: AXIS_CLOTHING_SAM2,
                AXIS_EXPOSURE: AXIS_EXPOSURE_SAM2}
RECIPE_WORDING = {RECIPE_BOX: N_("人物框版"), RECIPE_SAM2: N_("SAM2 輪廓版")}


def selected_recipe(axis: str) -> str:
    """The recipe the user chose for this axis; ``box`` until they choose."""
    if axis not in SWITCHABLE_AXES:
        return RECIPE_BOX
    value = db.get_setting(RECIPE_SETTING[axis]) or RECIPE_BOX
    return value if value in RECIPES else RECIPE_BOX


# Share of the library the SAM2 version of an axis must cover before a query
# actually uses it (so switching is a single step). Not 100%: a photo added
# after the backfill would otherwise flip the axis back to the box recipe until
# someone re-ran it; the nightly top-up closes that gap.
RECIPE_READY_SHARE = 0.98


def _frames_total() -> int:
    from . import models
    return int(db.query(
        "SELECT COUNT(*) c FROM video_frames f JOIN videos v ON v.id = f.video_id "
        "WHERE v.missing = 0 AND f.model = ?", (models.primary_model(),))[0]["c"])


def _frames_pending(axis: str) -> int:
    """Sampled frames the SAM2 version of ``axis`` has not looked at yet.

    Only frames that the search can reach count — the same gate
    ``pending_video_frames`` uses — so a library without videos is trivially
    complete rather than permanently "not ready".
    """
    from . import models
    # A COUNT, not len(pending_video_frames(...)): this runs on every search
    # that reaches frames once an axis is switched.
    sam2_axis = SAM2_AXIS_OF[axis]
    return int(db.query(
        f"""SELECT COUNT(*) c FROM video_frames f
           JOIN videos v ON v.id = f.video_id
           WHERE v.missing = 0 AND f.model = ?
             AND NOT EXISTS (SELECT 1 FROM video_axis_scans s
                             WHERE s.video_id = f.video_id AND s.ts = f.ts
                               AND s.axis = ? AND {frame_scan_current_sql(sam2_axis)})""",
        (models.primary_model(), sam2_axis))[0]["c"])


def recipe_readiness(axis: str) -> dict:
    """How complete the SAM2 version of one axis is, photo and frame side.

    ``photos_ready`` / ``frames_ready`` are coverage facts, not quality
    verdicts: the plan's gate for switching an axis is the blind evaluation
    (§5.1), which only the user can run. This is the precondition that stops a
    switch from silently dropping every photo the new index has not reached.
    """
    sam2_axis = SAM2_AXIS_OF[axis]
    eligible = eligible_total()
    done = axis_done_count(sam2_axis)
    frames_pending = _frames_pending(axis)
    frames_total = _frames_total() if frames_pending else 0
    return {"photos_eligible": eligible, "photos_indexed": done,
            "photos_pending": eligible - done,
            "photos_ready": done >= RECIPE_READY_SHARE * eligible,
            "frames_total": frames_total,
            "frames_pending": frames_pending,
            "frames_ready": frames_pending <= (1 - RECIPE_READY_SHARE) * frames_total}


def set_recipe(axis: str, recipe: str) -> dict:
    """Record which recipe the user wants for one axis. Never refused.

    Choosing SAM2 before it is built is allowed on purpose (one step for the
    user): :func:`effective_recipe` keeps queries on the box recipe until the
    SAM2 side reaches :data:`RECIPE_READY_SHARE`, then they switch by
    themselves. Going back to ``box`` takes effect immediately.
    """
    if axis not in SWITCHABLE_AXES:
        raise ValueError(f"axis {axis!r} has no alternative recipe")
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}")
    db.set_setting(RECIPE_SETTING[axis], recipe)
    return recipe_state(axis)


def effective_recipe(axis: str, include_images: bool = True,
                     include_frames: bool = False) -> tuple[str, str | None]:
    """The recipe one query actually uses, and the sentence when it differs.

    One query never mixes recipes (mixed photo/video search never mixes old and
    new features):
    photos and frames are ranked in one space against one query vector, so a
    query that reaches frames stays on the box recipe until every frame has
    been through the SAM2 pass, then switches as a whole.
    """
    selected = selected_recipe(axis)
    if selected == RECIPE_BOX:
        return RECIPE_BOX, None
    noun = tr(AXIS_REACH_WORDING[axis]["noun"])
    if include_images:
        sam2_axis = SAM2_AXIS_OF[axis]
        if axis_done_count(sam2_axis) < RECIPE_READY_SHARE * eligible_total():
            return RECIPE_BOX, tr("{noun}選了 SAM2 版,但照片還在建立中;建好之前先用人物框版。",
                                  noun=noun)
    if include_frames:
        pending = _frames_pending(axis)
        if pending and pending > (1 - RECIPE_READY_SHARE) * _frames_total():
            return RECIPE_BOX, tr(
                "{noun}選了 SAM2 版,但影片抽樣幀還在建立中;"
                "這次包含影片,整個查詢先用人物框版,避免新舊特徵混在同一份名次裡。",
                noun=noun)
    return selected, None


def cover_spec(recipe: str) -> dict:
    """Where one exposure recipe's vectors live and how they are shaped.

    The two recipes differ in more than a space name — the SAM2 one judges two
    regions, not four — so search reads all four facts from here instead of
    the module constants, and a query vector is never compared against a
    matrix of the other shape.
    """
    if recipe == RECIPE_SAM2:
        return {"space": COVER_SPACE_SAM2, "model": COVER_MODEL_SAM2,
                "parts": COVER_PARTS_SAM2, "dim": COVER_DIM_SAM2,
                "axis": AXIS_EXPOSURE_SAM2}
    return {"space": COVER_SPACE, "model": COVER_MODEL, "parts": COVER_PARTS,
            "dim": COVER_DIM, "axis": AXIS_EXPOSURE}


def scene_space(recipe: str) -> str:
    return SCENE_SPACE_SAM2 if recipe == RECIPE_SAM2 else SCENE_SPACE


def recipe_meta(axis: str, recipe: str, note: str | None) -> dict:
    """What a search response says about which features answered it."""
    from . import sam2_seg
    out = {"recipe": recipe, "recipe_label": tr(RECIPE_WORDING[recipe]),
           "selected_recipe": selected_recipe(axis)}
    if recipe == RECIPE_SAM2:
        out["segmenter"] = sam2_seg.MODEL_VERSION
        if axis == AXIS_CLOTHING:
            out["garment_recipe"] = CLOTH_SAM2_RECIPE_VERSION
    if axis == AXIS_EXPOSURE:
        out["parts"] = list(cover_spec(recipe)["parts"])
    if note:
        out["recipe_note"] = note
    return out


def recipe_state(axis: str) -> dict:
    effective, note = effective_recipe(axis, True, True)
    return {"axis": axis, "selected": selected_recipe(axis),
            "effective": effective, "effective_note": note,
            "choices": list(RECIPES),
            "labels": {k: tr(v) for k, v in RECIPE_WORDING.items()},
            "sam2_axis": SAM2_AXIS_OF[axis],
            "readiness": recipe_readiness(axis)}


def recipes_status() -> dict:
    return {axis: recipe_state(axis) for axis in SWITCHABLE_AXES}


def status() -> dict:
    """Per-axis coverage for Settings, shaped like visual_model's status.

    `indexed` counts images this axis has finished looking at (see
    pending_image_rows); `vectors` counts the vectors that actually came out of
    it, which is legitimately smaller — close-ups have no scene, and a person
    with no usable crop has no clothing vector.
    """
    model = visual_model.active_key()
    total = eligible_total()
    exposure = {
        "label": tr("穿著程度(NudeNet 遮/露 + 手腳膚色比例 · 不需模型)"),
        "indexed": axis_done_count(AXIS_EXPOSURE),
        "vectors": indexed_count(COVER_SPACE, COVER_MODEL),
        "eligible": total,
        "pending": len(pending_image_rows(AXIS_EXPOSURE)),
        "model_free": True,
    }
    if model is None:
        # Previously returned a single disabled message when DINOv2 was off;
        # now that exposure needs no DINO weights, expose it directly so the UI
        # does not falsely imply every visual axis is unavailable.
        return {"model": None,
                "spaces": {AXIS_EXPOSURE: exposure,
                           AXIS_EXPOSURE_SAM2: _sam2_axis_status(AXIS_EXPOSURE_SAM2, None, total)},
                "message": tr("DINOv2 目前關閉:場景、衣著、互動三個軸需要它,穿著程度軸不需要,可以照常建立。")}
    return {
        "model": model,
        "spaces": {
            AXIS_SCENE: {
                "label": tr("場景(去人物背景)"),
                "indexed": axis_done_count(AXIS_SCENE),
                "vectors": indexed_count(SCENE_SPACE, model),
                "eligible": total,
                "pending": len(pending_image_rows(AXIS_SCENE)),
            },
            AXIS_CLOTHING: {
                "label": tr("衣著(上/下半身 · 外觀+語意+顏色)"),
                "indexed": axis_done_count(AXIS_CLOTHING),
                "vectors": indexed_count(cloth_space("upper", "dino"), model),
                "eligible": total,
                "pending": len(pending_image_rows(AXIS_CLOTHING)),
                    },
            AXIS_INTERACTION: {
                "label": tr("互動(最接近的兩個人)"),
                "indexed": axis_done_count(AXIS_INTERACTION),
                "vectors": indexed_count(PAIR_SPACE, model),
                "eligible": total,
                "pending": len(pending_image_rows(AXIS_INTERACTION)),
            },
            AXIS_EXPOSURE: exposure,
            AXIS_SCENE_SAM2: _sam2_axis_status(AXIS_SCENE_SAM2, model, total),
            AXIS_CLOTHING_SAM2: _sam2_axis_status(AXIS_CLOTHING_SAM2, model, total),
            AXIS_EXPOSURE_SAM2: _sam2_axis_status(AXIS_EXPOSURE_SAM2, None, total),
        },
        "requires": tr("四個軸都需要先完成姿態索引(人物框與關節來自姿態偵測);"
                       "其中穿著程度軸不需要 DINOv2。"),
    }


def _artifact_outcomes(artifact: str) -> dict[str, int]:
    return {row["state"]: row["n"] for row in db.query(
        """SELECT state, COUNT(*) n FROM artifact_status
           WHERE entity_type='image' AND artifact=? GROUP BY state""",
        (artifact,))}


def _artifact_refusals(artifact: str) -> dict[str, int]:
    refusals: dict[str, int] = {}
    for row in db.query(
            """SELECT detail FROM artifact_status
               WHERE entity_type='image' AND artifact=? AND detail IS NOT NULL""",
            (artifact,)):
        try:
            detail = json.loads(row["detail"])
        except (TypeError, ValueError):
            continue
        people = (detail.get("people") if "people" in detail
                  else (detail.get("detail") or {}).get("people")) or []
        for person in people:
            for part in person.get("parts", []):
                reason = part.get("reason")
                if reason:
                    refusals[reason] = refusals.get(reason, 0) + 1
    return refusals


def _sam2_download_fields() -> dict:
    from . import sam2_seg
    return {"optional": True,
            "available": sam2_seg.is_downloaded(),
            "supported": sam2_seg.supported(),
            "download_mb": sam2_seg.MODEL["approx_download_mb"],
            "recipe": sam2_seg.MODEL_VERSION,
            "license": licenses.localized(sam2_seg.MODEL["license"])}


def _sam2_axis_status(axis: str, model: str | None, total: int) -> dict:
    """Unified status descriptor for the three SAM2 optional region axes."""
    artifact = SAM2_ARTIFACT_OF[axis]
    if axis == AXIS_SCENE_SAM2:
        label = tr("場景・SAM2 人物輪廓(取代人物框)")
        vectors = indexed_count(SCENE_SPACE_SAM2, model) if model else 0
        extra: dict = {}
    elif axis == AXIS_CLOTHING_SAM2:
        label = tr("衣著・SAM2 人物輪廓(去背去頭臉 · 裸露區降權)")
        vectors = indexed_count(cloth_space(CLOTH_PERSON_PART, "dino", RECIPE_SAM2), model) if model else 0
        extra = {
            "garment_recipe": CLOTH_SAM2_RECIPE_VERSION,
            "refusals": _artifact_refusals(artifact),
        }
    else:
        label = tr(EXPOSURE_SAM2_LABEL)
        vectors = indexed_count(COVER_SPACE_SAM2, COVER_MODEL_SAM2)
        extra = {
            "parts": list(COVER_PARTS_SAM2),
            "refusals": _artifact_refusals(artifact),
        }
    return {
        "label": label,
        "indexed": axis_done_count(axis),
        "vectors": vectors,
        "eligible": total,
        "pending": len(pending_image_rows(axis)),
        **_sam2_download_fields(),
        "outcomes": _artifact_outcomes(artifact),
        **extra,
    }


def _recorded_artifact(image_id: int, artifact: str) -> dict:
    """One stored outcome row, decoded. Never loads a model."""
    rows = db.query(
        """SELECT state, model, error, detail, updated_at FROM artifact_status
           WHERE entity_type='image' AND entity_id=? AND artifact=?""",
        (image_id, artifact))
    if not rows:
        return {"image_id": image_id, "state": "pending", "detail": None}
    row = rows[0]
    try:
        detail = json.loads(row["detail"]) if row["detail"] else None
    except (TypeError, ValueError):
        detail = None
    return {"image_id": image_id, "state": row["state"], "model": row["model"],
            "error": row["error"], "detail": detail,
            "updated_at": row["updated_at"]}


def recorded_axis_status(axis: str, image_id: int) -> dict:
    """Storage-only SAM2 inspection payload for ``scene_sam2``, ``clothing_sam2``, or ``exposure_sam2``."""
    artifact = SAM2_ARTIFACT_OF[axis]
    out = _recorded_artifact(image_id, artifact)
    if axis == AXIS_SCENE_SAM2:
        out["has_vector"] = bool(db.query(
            "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=?",
            (SCOPE_IMAGE, image_id, SCENE_SPACE_SAM2)))
        return out
    if axis == AXIS_CLOTHING_SAM2:
        sam2_parts = cloth_parts(RECIPE_SAM2)
        dino_spaces = [cloth_space(part, "dino", RECIPE_SAM2) for part in sam2_parts]
        rows = db.query(
            f"""SELECT r.ref_id, r.space FROM region_embeddings r
                JOIN pose_instances p ON p.id = r.ref_id
                WHERE r.scope=? AND p.image_id=?
                  AND r.space IN ({','.join('?' * len(dino_spaces))})""",
            (SCOPE_POSE_INSTANCE, image_id, *dino_spaces))
        part_of = {cloth_space(part, "dino", RECIPE_SAM2): part for part in sam2_parts}
        out["vectors"] = sorted(
            ({"instance_id": int(r["ref_id"]), "part": part_of[r["space"]]} for r in rows),
            key=lambda v: (v["instance_id"], v["part"]))
        return out
    rows = db.query(
        """SELECT r.ref_id, r.vector FROM region_embeddings r
           JOIN pose_instances p ON p.id = r.ref_id
           WHERE r.scope=? AND p.image_id=? AND r.space=? AND r.model=?
           ORDER BY r.ref_id""",
        (SCOPE_POSE_INSTANCE, image_id, COVER_SPACE_SAM2, COVER_MODEL_SAM2))
    parts = COVER_PARTS_SAM2
    vectors = []
    for r in rows:
        vec = util.from_f32_blob(r["vector"])
        if vec.shape[0] != COVER_DIM_SAM2:
            continue
        vectors.append({
            "instance_id": int(r["ref_id"]),
            "covered": {
                part: (round(float(vec[i]), 3) if vec[len(parts) + i] >= 0.5 else None)
                for i, part in enumerate(parts)
            },
        })
    out["parts"] = list(parts)
    out["vectors"] = vectors
    return out
