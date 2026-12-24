"""Where a person's clothes are, from NudeNet's boxes.

This is the one definition of "the upper garment is *here*", used by the
clothing axis when it cuts crops for DINO/CLIP/colour, by the 穿著程度 axis
when it asks how covered the torso is, and by the inspection page that draws
what the indexer was given.

Why NudeNet rather than a clothing segmentation model: SegFormer-B2 answered
the pixel question "is this cloth" and was wrong exactly where it mattered —
bare skin in swimwear or lingerie reads as "upper-clothes", so DINO quietly
encoded a body instead of an outfit.  NudeNet answers a different question,
one it was actually trained on: *this body part is covered* / *this body part
is bare*.  A covered box is therefore evidence of a garment, an exposed box is
evidence of no garment, and "nothing detected" is not an answer at all — the
caller falls back to the skeleton crop the pose pass already provides
(使用者 2026-09-22: 「nudenet 框不到才退階到用骨架去框」).

The boxes are frame-agnostic: every function here takes and returns boxes in
whatever normalised frame the caller works in (crop-normalised for the
inspection page, image-normalised for the indexer), as long as `kept` and
`skeleton` agree with each other.
"""
from __future__ import annotations

from . import db, nudenet_index

PARTS = ("upper", "lower")

# NudeNet has no MALE_BREAST_COVERED class, so a man's shirt can only come from
# BELLY_COVERED or the skeleton fallback.  `source` always says which happened.
COVERED = {"upper": ("FEMALE_BREAST_COVERED", "BELLY_COVERED"),
           "lower": ("FEMALE_GENITALIA_COVERED", "BUTTOCKS_COVERED", "ANUS_COVERED")}
EXPOSED = {"upper": ("FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED", "BELLY_EXPOSED"),
           "lower": ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
                     "BUTTOCKS_EXPOSED", "ANUS_EXPOSED")}
# A covered box hugs the covered body part, not the garment: a bra box stops
# where the bra stops, a shirt does not.  The union is widened by this fraction
# of its own size so the crop carries some garment around the part.
GARMENT_PAD = 0.10
SOURCES = ("covered", "exposed", "skeleton", "none")

# ---- lower garment: from the panty box to the hips ----
#
# FEMALE_GENITALIA_COVERED boxes the covered crotch, not the garment: measured
# on 160 production photos whose only lower box is that label (SAM2 silhouette,
# hips + neck visible), the box is a median 0.34 of the silhouette's width at
# the hip line.  The user (2026-09-24): expand from the genital centre to the
# whole hip, sized from the skeleton.  Everything below is in torso lengths
# (neck → hip centre), in the body's own frame, so a lying or tilted person is
# expanded along their body rather than along the image axes:
#
#   silhouette width at the hip line   p25 0.56  p50 0.66  p75 0.78 torso
#   … as a multiple of the hip-joint gap           p50 1.79
#   hip-joint gap                      p50 0.37 torso
#   genital box, top / bottom below hip centre     p50 0.05 / 0.26 torso
#   genital box width                  p50 0.22 torso
#
# The widths are set a little above the median on purpose: this region is meant
# to be intersected with the person's own silhouette, which trims the overshoot
# to the body; an undershoot cannot be recovered.
HIP_WIDTH_TORSO = 0.70
HIP_WIDTH_JOINTS = 1.90
HIP_TOP_TORSO = 0.12          # above the hip centre: waistband / iliac crest
HIP_BOTTOM_TORSO = 0.30       # below it: the gluteal fold, at about crotch level
LOWER_BOTTOM_TRIM = 1.0 / 6.0 # pull the model crop's lower edge toward the hips
COLOR_SHIFT_UP = 1.0 / 3.0    # NudeNet's crotch box sits low for clothing colour
COLOR_HIP_EXPANSION = 0.65    # narrower than the DINO / CLIP hip expansion
HIP_JOINTS_PER_TORSO = 0.37   # torso length from the hip gap when the neck is hidden
GENITAL_WIDTH_PER_TORSO = 0.22
GENITAL_LABEL = "FEMALE_GENITALIA_COVERED"
HIP_METHODS = ("skeleton", "hips_only", "box_scale")
# Growing a box that belongs to somebody else turns a correct refusal into a
# large wrong region, so the box must first be shown to be *this* person's.
# NudeNet runs on a padded crop per person, and in couples and collages that
# crop holds another body's crotch. Measured on production (genital-covered,
# hips + neck visible; 273 photo people, 145 frame people), the genital box
# centre sits along the torso axis at p5 0.09 / p50 0.16 / p95 0.38 torso and
# sideways at p95 0.11 (photos) / 0.24 (frames). The tails are not all wrong —
# bent-over rear views reach 0.8–0.9 along, a foreshortened lying pose 0.55
# sideways — so the geometric limits only catch the extreme cases (collage
# boxes at 1.75 along / 1.0+ sideways). Couples are caught by the second rule:
# the box is nearer another detected person's hips than this person's.
HIP_MAX_ALONG = (-0.40, 1.20)
HIP_MAX_ACROSS = 0.80
HIP_REFUSALS = ("far_from_hips", "nearer_someone_else")


def hip_center(kp, threshold: float, aspect: float = 1.0):
    """A person's hip centre in the isotropic frame, or None without both hips."""
    import numpy as np
    from . import pose as pose_mod

    if kp is None or len(kp) < pose_mod.N_KEYPOINTS:
        return None
    ar = max(1e-6, float(aspect))
    left = _kp_px(kp, pose_mod.L_HIP, threshold, ar)
    right = _kp_px(kp, pose_mod.R_HIP, threshold, ar)
    if left is None or right is None:
        return None
    center = _kp_px(kp, pose_mod.HIP_C, threshold, ar)
    return center if center is not None else (left + right) / 2


def _kp_px(kp, index: int, threshold: float, aspect: float):
    """One keypoint in an isotropic frame (x scaled by the image aspect), or None."""
    import numpy as np

    if kp[index][2] < threshold:
        return None
    return np.array([float(kp[index][0]) * aspect, float(kp[index][1])])


def hip_region(genital: list[float], kp, threshold: float,
               aspect: float = 1.0, others=None) -> tuple[list[float] | None, str]:
    """The hip region around a covered-genitalia box, as an image-normalised
    axis-aligned box, plus which evidence sized it — or ``(None, reason)``
    when the box does not look like this person's (`HIP_REFUSALS`).

    ``skeleton``  hips + neck (or shoulders): torso length and axis measured.
    ``hips_only`` both hips but no neck: torso length from the hip gap, axis
                  perpendicular to the hip line, pointing at the genital box.
    ``box_scale`` no usable hips: everything from the genital box itself,
                  upright.  The weakest of the three, and named so.

    ``kp`` is the (N, 3) Halpe-26 array, image-normalised; ``aspect`` is the
    image's width / height, needed to measure angles and lengths in pixels.
    ``others`` are the keypoint arrays of everyone else detected in the same
    image or frame; without them the "nearer someone else" check cannot run.
    """
    import numpy as np
    from . import pose as pose_mod

    ar = max(1e-6, float(aspect))
    g0 = np.array([genital[0] * ar, genital[1]])
    g1 = np.array([genital[2] * ar, genital[3]])
    g_center = (g0 + g1) / 2
    corners = np.array([[g0[0], g0[1]], [g1[0], g0[1]], [g0[0], g1[1]], [g1[0], g1[1]]])

    left = right = neck = None
    if kp is not None and len(kp) >= pose_mod.N_KEYPOINTS:
        left = _kp_px(kp, pose_mod.L_HIP, threshold, ar)
        right = _kp_px(kp, pose_mod.R_HIP, threshold, ar)
        neck = _kp_px(kp, pose_mod.NECK, threshold, ar)
        if neck is None:
            shoulders = [p for p in (_kp_px(kp, pose_mod.L_SH, threshold, ar),
                                     _kp_px(kp, pose_mod.R_SH, threshold, ar)) if p is not None]
            if len(shoulders) == 2:
                neck = (shoulders[0] + shoulders[1]) / 2
    center = hip_center(kp, threshold, ar) if left is not None and right is not None else None
    if center is not None:
        mine = float(np.linalg.norm(g_center - center))
        for other in others or ():
            theirs = hip_center(other, threshold, ar)
            if theirs is not None and float(np.linalg.norm(g_center - theirs)) < mine:
                return None, "nearer_someone_else"

    method = "box_scale"
    if center is not None and neck is not None and np.linalg.norm(center - neck) > 1e-4:
        torso = float(np.linalg.norm(center - neck))
        u = (center - neck) / torso
        method = "skeleton"
    elif center is not None and np.linalg.norm(right - left) > 1e-4:
        hip_line = right - left
        u = np.array([-hip_line[1], hip_line[0]]) / np.linalg.norm(hip_line)
        if np.dot(g_center - center, u) < 0:
            u = -u
        # A hip gap seen edge-on (profile) says nothing about size; the box does.
        torso = max(float(np.linalg.norm(hip_line)) / HIP_JOINTS_PER_TORSO,
                    float(g1[0] - g0[0]) / GENITAL_WIDTH_PER_TORSO)
        method = "hips_only"
    if method == "box_scale":
        u = np.array([0.0, 1.0])
        torso = float(g1[0] - g0[0]) / GENITAL_WIDTH_PER_TORSO
        # The measured genital box sits 0.05–0.26 torso below the hip centre.
        center = g_center - u * 0.155 * torso
    v = np.array([-u[1], u[0]])
    if method != "box_scale":
        along = float(np.dot(g_center - center, u)) / torso
        across = abs(float(np.dot(g_center - center, v))) / torso
        if not (HIP_MAX_ALONG[0] <= along <= HIP_MAX_ALONG[1]) or across > HIP_MAX_ACROSS:
            return None, "far_from_hips"

    width = HIP_WIDTH_TORSO * torso
    if left is not None and right is not None:
        width = max(width, HIP_WIDTH_JOINTS * abs(float(np.dot(right - left, v))))
    along_v = (corners - center) @ v
    along_u = (corners - center) @ u
    # Centred on the body's midline, but never narrower than the box it grows from.
    half = max(width / 2, float(np.abs(along_v).max()))
    top = min(-HIP_TOP_TORSO * torso, float(along_u.min()))
    bottom = max(HIP_BOTTOM_TORSO * torso, float(along_u.max()))
    pts = np.array([center + v * sv * half + u * su
                    for sv in (-1, 1) for su in (top, bottom)])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    box = [max(0.0, x0 / ar), max(0.0, y0), min(1.0, x1 / ar), min(1.0, y1)]
    return [round(float(b), 4) for b in box], method


def expand_lower(garments: dict[str, dict], kept: list[dict], kp,
                 threshold: float, aspect: float = 1.0, others=None) -> dict[str, dict]:
    """`garment_boxes`' result with a genital-covered lower box grown to the hips.

    Only a lower box NudeNet actually derived from FEMALE_GENITALIA_COVERED is
    touched; a buttocks box already spans the hips, and skeleton / exposed /
    none entries are left exactly as they were. The expanded entry keeps its
    pre-expansion box as ``core_box`` and says how it was sized in
    ``expanded``, so nothing downstream has to guess which rule produced it.
    A box that fails `hip_region`'s ownership checks keeps its original box
    and says why in ``expand_refused``.
    """
    lower = garments.get("lower")
    if not lower or lower["source"] != "covered" or GENITAL_LABEL not in lower["labels"]:
        return garments
    genital = [b["box"] for b in kept if b["label"] == GENITAL_LABEL]
    if not genital:
        return garments
    g = [min(b[0] for b in genital), min(b[1] for b in genital),
         max(b[2] for b in genital), max(b[3] for b in genital)]
    region, method = hip_region(g, kp, threshold, aspect, others)
    if region is None:
        return {**garments, "lower": {**lower, "expand_refused": method}}
    core = lower["box"]
    box = [min(core[0], region[0]), min(core[1], region[1]),
           max(core[2], region[2]), max(core[3], region[3])]
    # NudeNet's genital box is biased toward the crotch.  Its top edge is a
    # useful waistband boundary, but preserving its bottom made the enlarged
    # model crop carry a little too much thigh.  Keep the top fixed and remove
    # one sixth of the final height from the bottom.
    box[3] = max(box[1], box[3] - (box[3] - box[1]) * LOWER_BOTTOM_TRIM)

    # Colour needs a different question from DINO / CLIP: keep the detector's
    # height, move it toward the waistband, then borrow only part of the
    # skeleton-sized hip width.  `color_core_box` is the full-weight band;
    # `color_box` adds lower-confidence pixels at its left and right.
    core_h = core[3] - core[1]
    color_core = [core[0], core[1] - core_h * COLOR_SHIFT_UP,
                  core[2], core[3] - core_h * COLOR_SHIFT_UP]
    color_core = [max(0.0, color_core[0]), max(0.0, color_core[1]),
                  min(1.0, color_core[2]), min(1.0, color_core[3])]
    color_box = [
        color_core[0] - (color_core[0] - region[0]) * COLOR_HIP_EXPANSION,
        color_core[1],
        color_core[2] + (region[2] - color_core[2]) * COLOR_HIP_EXPANSION,
        color_core[3],
    ]
    color_box = [max(0.0, color_box[0]), max(0.0, color_box[1]),
                 min(1.0, color_box[2]), min(1.0, color_box[3])]
    return {**garments, "lower": {**lower, "box": [round(v, 4) for v in box],
                                  "core_box": core,
                                  "color_core_box": [round(v, 4) for v in color_core],
                                  "color_box": [round(v, 4) for v in color_box],
                                  "expanded": method}}


def garment_boxes(kept: list[dict], skeleton: dict[str, list[float]] | None,
                  pad: float = GARMENT_PAD) -> dict[str, dict]:
    """Per part: the padded union of the covered boxes when there are any;
    "no garment" when only exposed boxes were found; the skeleton crop when
    NudeNet saw neither; nothing when there is no skeleton crop either.

    `kept` are the NudeNet boxes that already passed the rule table's two
    thresholds (`nudenet_index.kept_boxes`).
    """
    out: dict[str, dict] = {}
    for part in PARTS:
        covered = [b for b in kept if b["label"] in COVERED[part]]
        exposed = [b for b in kept if b["label"] in EXPOSED[part]]
        if covered:
            x0 = min(b["box"][0] for b in covered)
            y0 = min(b["box"][1] for b in covered)
            x1 = max(b["box"][2] for b in covered)
            y1 = max(b["box"][3] for b in covered)
            px, py = (x1 - x0) * pad, (y1 - y0) * pad
            box = [max(0.0, x0 - px), max(0.0, y0 - py), min(1.0, x1 + px), min(1.0, y1 + py)]
            out[part] = {"box": [round(v, 4) for v in box], "source": "covered",
                         "labels": [b["label"] for b in covered]}
        elif exposed:
            out[part] = {"box": None, "source": "exposed",
                         "labels": [b["label"] for b in exposed]}
        elif skeleton and skeleton.get(part):
            out[part] = {"box": [round(float(v), 4) for v in skeleton[part]],
                         "source": "skeleton", "labels": []}
        else:
            out[part] = {"box": None, "source": "none", "labels": []}
    return out


def rows_for(scope: str, ref_ids: list[int]) -> dict[int, dict]:
    """The NudeNet verdict rows for a batch of people, by ref_id.

    A missing row means this person has not been through the NudeNet index
    yet; that is not the same as "NudeNet found nothing", and callers treat it
    as "no opinion" — the skeleton fallback — rather than "nothing is covered".
    """
    if not ref_ids:
        return {}
    ids = [int(v) for v in ref_ids]
    rows = db.query(
        f"SELECT ref_id, boxes, crop, error FROM nudenet_persons "
        f"WHERE scope=? AND ref_id IN ({','.join('?' * len(ids))})", (scope, *ids))
    return {int(r["ref_id"]): dict(r) for r in rows if not r["error"]}


def boxes_in_image_coords(row: dict | None,
                          settings=None) -> list[dict] | None:
    """One person's kept NudeNet boxes, moved from their crop into the image's
    own normalised coordinates.  None when the person has no verdict row."""
    import json

    if not row:
        return None
    try:
        crop = json.loads(row["crop"]) if isinstance(row["crop"], str) else row["crop"]
        boxes = json.loads(row["boxes"]) if isinstance(row["boxes"], str) else row["boxes"]
    except (TypeError, ValueError):
        return None
    if not crop or not crop.get("crop_box"):
        return None
    kept = nudenet_index.kept_boxes(boxes or [], crop, settings or nudenet_index.rules())
    return [{**b, "box": nudenet_index.to_image_coords(b["box"], crop)} for b in kept]


def for_person(row: dict | None, skeleton: dict[str, list[float]] | None,
               settings=None, *, kp=None, threshold: float = 0.0,
               aspect: float = 1.0, expand_hips: bool = False,
               others=None) -> dict[str, dict]:
    """`garment_boxes` for one indexed person, in image-normalised coordinates.

    ``expand_hips`` grows a genital-covered lower box to the hips
    (`expand_lower`); it needs the person's keypoints to do that well."""
    kept = boxes_in_image_coords(row, settings) or []
    garments = garment_boxes(kept, skeleton)
    if expand_hips:
        garments = expand_lower(garments, kept, kp, threshold, aspect, others)
    return garments
