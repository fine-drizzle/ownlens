"""Turn pose detections into per-person silhouettes, with honest validity.

``app/sam2_seg.py`` knows how to segment a prompt; this module decides what to
prompt with, which answers to trust, and what each answer is allowed to be used
for. It is the "共用分割介面" of
``legacy/docs/plans/PLAN-MULTI-AXIS-SEARCH-SAM2-SAM3-2026-09-23.md`` §2.2, minus the
garment half, which needs its own evidence and is not derivable from a person
silhouette.

Three distinctions this module exists to keep:

1. **Not detected ≠ not present.** An image with no pose instances yields
   ``status="no_people"``, never "the background is clean".
2. **A silhouette good enough for the background axis is not good enough for
   the clothing axis.** The background may fall back to the detector's box
   when a silhouette is rejected — excluding a slightly-too-large rectangle
   still removes the person. Clothing may not: a box fallback would feed
   background pixels in as garment. The two callers therefore read different
   fields (``union`` vs ``owned``), and the rejected person is never silently
   promoted.
3. **Overlap is its own answer.** Where two silhouettes intersect, neither
   person owns those pixels. They stay in the union (the background axis wants
   them excluded either way) and are removed from both ``owned`` masks.

Two prompt sets per person (sam2 recipe r2, 2026-09-30). The confident joints
are almost all on skin — face, shoulders, elbows, wrists — so SAM2 sometimes
reads the prompt as "the skin-coloured thing" and cuts a skin-toned bra or
underwear out as background. Adding two points on the neck→hip-centre line
(sternum, belly) fixes that, but in profile shots those points land on an arm
and lose the far side of the body instead. Both sets therefore go into the
same SAM2 call (one image encode), and each person keeps whichever answer
passes the gates with the larger mask; on a 26-person sample the torso set
won 4 times (every one a clear repair), the joints set 5, and 17 were the same.

r3: the extra points still left a black top behind in back views (image 964),
where SAM2's top-scored answer was the "skin" part. Asked for all three
granularities, SAM2 had the whole person as its third answer every time, so
every granularity of both prompt sets now competes under the same rule —
ready first, then the largest. On seven reported/sampled failures it repaired
all of them (black top, black bra, red lace, dark shorts) with no spill; the
gates below are what keep "largest" from meaning "the backdrop".

Quality gates are deliberately plural. Keypoint coverage alone cannot detect a
mask that swallowed the whole prompt box — it would score 1.0 — so it is paired
with a fill check and an outside-the-box check. The plan's own correction table
calls this out.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import sam2_seg

# Keypoint confidence at or above which a joint is treated as located. Matches
# the threshold the silhouette measurement used, so its numbers stay comparable.
KP_CONF = 0.30

# At most this many positive points per person. SAM2 gains little past a
# handful and every extra point widens the prompt tensor for the whole batch.
MAX_POSITIVE_POINTS = 8

# --- acceptance thresholds -------------------------------------------------
# A silhouette must contain most of the joints the pose model was confident
# about. Below this the mask is missing part of the body.
MIN_KP_COVERAGE = 0.50
# ...and it must not simply *be* the prompt box. SAM returning a filled
# rectangle means it found no boundary; a real standing person covers roughly a
# third of their limb-including box.
MAX_BOX_FILL = 0.97
# ...and it must stay mostly inside that box. Mask mass far outside the
# detector's box is SAM having latched onto a neighbour or the backdrop.
MAX_OUTSIDE_BOX = 0.25
# SAM's own predicted IoU. Low values are rare with box prompts; this is a
# floor, not a ranking signal — the score is not a calibrated probability.
MIN_SAM_SCORE = 0.50

STATUS_READY = "ready"
STATUS_NO_EVIDENCE = "no_evidence"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_ERROR = "error"


@dataclass
class PersonMask:
    """One person's silhouette plus everything needed to distrust it."""

    index: int
    instance_id: int | None
    box_px: tuple[int, int, int, int]
    status: str
    mask: np.ndarray | None = None          # accepted silhouette, or None
    owned: np.ndarray | None = None         # mask minus contested pixels
    reason: str | None = None
    scores: dict = field(default_factory=dict)

    @property
    def usable_for_garments(self) -> bool:
        """Only an accepted, uncontested silhouette may gate garment pixels."""
        return self.status == STATUS_READY and self.owned is not None \
            and bool(self.owned.any())


def _box_to_pixels(bbox, width: int, height: int,
                   normalized: bool = True) -> tuple[int, int, int, int]:
    """``[x0,y0,x1,y1]`` -> inclusive-exclusive pixel box, clamped to the image.

    ``normalized`` is a declaration, not a guess. Inferring the unit from the
    magnitude looks safe and is not: RTMPose happily extrapolates a joint to
    ``y = 1.11`` just past the bottom edge, and one such value flips the whole
    instance to "these must already be pixels", collapsing every coordinate
    onto pixel 0 or 1 without raising anything.
    """
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if normalized:
        x0, x1 = x0 * width, x1 * width
        y0, y1 = y0 * height, y1 * height
    px0 = max(0, min(width - 1, int(round(min(x0, x1)))))
    px1 = max(px0 + 1, min(width, int(round(max(x0, x1)))))
    py0 = max(0, min(height - 1, int(round(min(y0, y1)))))
    py1 = max(py0 + 1, min(height, int(round(max(y0, y1)))))
    return px0, py0, px1, py1


def _keypoints_px(kp2d, width: int, height: int,
                  normalized: bool = True) -> np.ndarray:
    """``(N,3)`` keypoints -> ``(N,3)`` pixel x, y, confidence."""
    kp = np.asarray(kp2d, dtype=np.float32).reshape(-1, 3).copy()
    if normalized and kp.size:
        kp[:, 0] *= width
        kp[:, 1] *= height
    return kp


def _prompt_points(kp: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[float, float]]:
    """Confident joints inside the person's own box, most confident first."""
    x0, y0, x1, y1 = box
    inside = (kp[:, 2] >= KP_CONF) & (kp[:, 0] >= x0) & (kp[:, 0] < x1) \
        & (kp[:, 1] >= y0) & (kp[:, 1] < y1)
    chosen = np.argsort(-kp[:, 2][inside])[:MAX_POSITIVE_POINTS]
    picked = kp[inside][chosen]
    return [(float(p[0]), float(p[1])) for p in picked]


# Where on the neck -> hip-centre line the extra torso prompts sit: roughly the
# sternum and the belly, i.e. where a top or a waistband usually is.
TORSO_PROMPT_AT = (0.3, 0.7)


def _torso_points(kp: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[float, float]]:
    """Sternum and belly points, or [] when neck or hip centre is not located."""
    from . import pose
    if len(kp) <= max(pose.NECK, pose.HIP_C):
        return []
    x0, y0, x1, y1 = box
    ends = []
    for i in (pose.NECK, pose.HIP_C):
        x, y, c = (float(v) for v in kp[i])
        if c < KP_CONF or not (x0 <= x < x1 and y0 <= y < y1):
            return []
        ends.append((x, y))
    (nx, ny), (hx, hy) = ends
    return [(nx + (hx - nx) * t, ny + (hy - ny) * t) for t in TORSO_PROMPT_AT]


def _coverage(mask: np.ndarray, kp: np.ndarray) -> float | None:
    """Share of confident joints inside the mask, or ``None`` if there are none.

    ``None`` and ``0.0`` must not be collapsed: "the pose model located nothing
    it was sure about" is an unverifiable silhouette, while "every located
    joint is outside the mask" is a wrong one.
    """
    if not len(kp):
        return None
    confident = kp[kp[:, 2] >= KP_CONF]
    if not len(confident):
        return None
    h, w = mask.shape
    # Joints outside the frame are dropped, not clamped. RTMPose extrapolates
    # a hand or foot past the edge routinely; clamping tested the border pixel
    # instead — almost always background — and pushed otherwise-good
    # silhouettes under MIN_KP_COVERAGE. An unobservable joint is no evidence
    # either way, so it leaves the denominator.
    # np.floor before the cast: int() truncates toward zero, so a joint at
    # x = -0.5 would land on column 0 and count as inside.
    xs = np.floor(confident[:, 0]).astype(int)
    ys = np.floor(confident[:, 1]).astype(int)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not inside.any():
        return None
    return float(mask[ys[inside], xs[inside]].mean())


def _judge(mask: np.ndarray, box: tuple[int, int, int, int], kp: np.ndarray,
           sam_score: float) -> tuple[str, str | None, dict]:
    """Accept or reject one silhouette, and say which gate decided it."""
    x0, y0, x1, y1 = box
    box_area = float((x1 - x0) * (y1 - y0))
    mask_area = float(mask.sum())
    inside = float(mask[y0:y1, x0:x1].sum())
    coverage = _coverage(mask, kp)
    scores = {
        "sam_score": round(float(sam_score), 4),
        "kp_coverage": None if coverage is None else round(coverage, 4),
        "box_fill": round(inside / box_area, 4) if box_area else 0.0,
        "outside_box": round((mask_area - inside) / mask_area, 4) if mask_area else 1.0,
        "area_fraction": round(mask_area / float(mask.size), 5),
    }
    if mask_area <= 0:
        return STATUS_NO_EVIDENCE, "empty_mask", scores
    if scores["sam_score"] < MIN_SAM_SCORE:
        return STATUS_NO_EVIDENCE, "low_sam_score", scores
    if scores["box_fill"] >= MAX_BOX_FILL:
        return STATUS_NO_EVIDENCE, "mask_is_the_box", scores
    # Keypoint coverage is checked before the spill check on purpose. Joints
    # that are *not* in the mask are direct evidence the mask is not this
    # person — a decisive wrong answer. Spill with good coverage is the weaker
    # claim "the right person, plus something else", which is unusable but not
    # refuted.
    if coverage is not None and coverage < MIN_KP_COVERAGE:
        return STATUS_NO_EVIDENCE, "keypoints_outside_mask", scores
    if scores["outside_box"] > MAX_OUTSIDE_BOX:
        return STATUS_AMBIGUOUS, "mask_leaves_box", scores
    if coverage is None:
        # Unverifiable, not wrong. Good enough to exclude from the background,
        # never good enough to call a garment.
        return STATUS_AMBIGUOUS, "no_confident_keypoints", scores
    return STATUS_READY, None, scores


def segment_people(image: Image.Image, people: list[dict], *,
                   negative_from_others: bool = True,
                   device: str | None = None,
                   segmenter=None) -> dict:
    """Segment every detected person in one image, in one image encode.

    ``people`` items need ``bbox`` (normalized ``[x0,y0,x1,y1]``) and may carry
    ``kp2d`` (``(N,3)`` normalized keypoints) and ``id``. ``segmenter`` is
    injectable so the acceptance logic can be tested without a GPU.

    Returns a dict with ``people`` (``PersonMask`` per input, same order),
    ``union`` (all accepted silhouettes, plus box fallbacks — what the
    background axis subtracts), ``union_sources`` (``"mask"``/``"box"`` per
    person, so a fallback is never invisible), ``contested`` (pixels claimed by
    more than one person) and ``status``.
    """
    width, height = image.size
    if not people:
        # Says "the detector found nobody", which is not the same claim as
        # "there is nobody" — callers must not read it as a clean background.
        return {"people": [], "union": np.zeros((height, width), dtype=bool),
                "union_sources": [], "contested": np.zeros((height, width), dtype=bool),
                "status": "no_people", "version": sam2_seg.MODEL_VERSION,
                "device": None, "seconds": 0.0}

    segmenter = segmenter or sam2_seg.segment
    # Converted once. Three separate conversions drifted apart too easily, and
    # a coordinate-unit mistake in exactly this call is the worst bug this
    # module has had.
    boxes_px = [_box_to_pixels(person["bbox"], width, height) for person in people]
    boxes = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes_px]
    points: list[list[tuple[float, float]]] = []
    labels: list[list[int]] = []
    keypoints: list[np.ndarray] = []
    for person, box in zip(people, boxes_px):
        kp = (_keypoints_px(person["kp2d"], width, height)
              if person.get("kp2d") is not None else np.zeros((0, 3), np.float32))
        keypoints.append(kp)
        positives = _prompt_points(kp, box)
        if not positives:
            # Every object must carry at least one positive point BEFORE any
            # negative is appended. Deferring this until after the negative
            # loop left a person whose own joints are all low-confidence with
            # nothing but "not you" prompts pointing at their neighbour.
            positives = [((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)]
        points.append(positives)
        labels.append([1] * len(positives))

    if negative_from_others:
        # A neighbour's confident joints are the cheapest available "not this
        # person" evidence, and crowd contamination is the failure the plan
        # asks for a check on. Only joints outside *this* person's box are
        # used: inside it they may genuinely belong to the target.
        for i, box in enumerate(boxes):
            x0, y0, x1, y1 = box
            for j, other in enumerate(keypoints):
                if i == j or not len(other):
                    continue
                confident = other[other[:, 2] >= KP_CONF]
                for point in confident[:2]:
                    x, y = float(point[0]), float(point[1])
                    if x0 <= x < x1 and y0 <= y < y1:
                        continue
                    points[i].append((x, y))
                    labels[i].append(0)

    # The torso variant of each person who has one, appended as extra objects
    # of the same call: same box, same negatives, plus sternum and belly.
    alternates: dict[int, int] = {}           # person index -> object index
    all_boxes, all_points, all_labels = list(boxes), list(points), list(labels)
    for i, box in enumerate(boxes_px):
        extra = _torso_points(keypoints[i], box)
        if extra:
            alternates[i] = len(all_boxes)
            all_boxes.append(boxes[i])
            all_points.append(points[i] + extra)
            all_labels.append(labels[i] + [1] * len(extra))

    try:
        result = segmenter(image, boxes=all_boxes, points=all_points,
                           point_labels=all_labels, device=device, multimask=True)
    except Exception as exc:
        failed = [PersonMask(index=i, instance_id=person.get("id"), box_px=box,
                             status=STATUS_ERROR, reason=f"{type(exc).__name__}: {exc}")
                  for i, (person, box) in enumerate(zip(people, boxes_px))]
        return {"people": failed, "union": np.zeros((height, width), dtype=bool),
                "union_sources": ["error"] * len(people),
                "contested": np.zeros((height, width), dtype=bool),
                "status": STATUS_ERROR, "reason": f"{type(exc).__name__}: {exc}",
                "version": sam2_seg.MODEL_VERSION, "device": None, "seconds": 0.0}

    results: list[PersonMask] = []
    for i, (person, box) in enumerate(zip(people, boxes_px)):
        mask = np.asarray(result["masks"][i], dtype=bool)
        status, reason, scores = _judge(mask, box, keypoints[i], result["scores"][i])
        scores["prompt"] = "joints"
        # Ready beats not-ready; between ready answers the largest, because
        # the failure being repaired is a mask that left part of the person
        # (their clothes) out. The gates already refuse a mask that grew by
        # swallowing the box or the backdrop. Without ``candidates`` (a
        # segmenter that answers once per object) only the two prompt sets'
        # single answers compete.
        best_size = int(mask.sum()) if status == STATUS_READY else -1
        for obj, prompt in ((i, "joints"), (alternates.get(i), "joints+torso")):
            if obj is None:
                continue
            options = (list(zip(result["candidates"][obj], result["candidate_scores"][obj]))
                       if "candidates" in result
                       else [(result["masks"][obj], result["scores"][obj])])
            for granularity, (candidate, sam_score) in enumerate(options):
                candidate = np.asarray(candidate, dtype=bool)
                size = int(candidate.sum())
                if size <= best_size:
                    continue
                c_status, c_reason, c_scores = _judge(candidate, box, keypoints[i], sam_score)
                if c_status != STATUS_READY:
                    continue
                mask, status, reason, scores = candidate, c_status, c_reason, c_scores
                scores["prompt"] = prompt
                if "candidates" in result:
                    scores["granularity"] = granularity
                best_size = size
        results.append(PersonMask(
            index=i, instance_id=person.get("id"), box_px=box, status=status,
            mask=mask if status in (STATUS_READY, STATUS_AMBIGUOUS) else None,
            reason=reason, scores=scores))

    # Contested pixels: claimed by two or more *accepted* silhouettes. Built by
    # folding rather than with a per-pixel counter — on a 19 Mpx photo the
    # uint8 accumulator was another full-frame array for a question that only
    # needs "have I seen this pixel before".
    seen = np.zeros((height, width), dtype=bool)
    contested = np.zeros((height, width), dtype=bool)
    for entry in results:
        if entry.mask is not None:
            contested |= seen & entry.mask
            seen |= entry.mask
    for entry in results:
        if entry.mask is not None:
            entry.owned = entry.mask & ~contested
            if entry.status == STATUS_READY and not entry.owned.any():
                entry.status, entry.reason = STATUS_AMBIGUOUS, "fully_contested"

    # Background union. A rejected silhouette contributes its box instead: for
    # the scene axis over-excluding a rectangle is the safe direction, and the
    # substitution is recorded rather than blended in.
    union = np.zeros((height, width), dtype=bool)
    sources: list[str] = []
    for entry in results:
        if entry.mask is not None:
            union |= entry.mask
            sources.append("mask")
        else:
            x0, y0, x1, y1 = entry.box_px
            union[y0:y1, x0:x1] = True
            sources.append("box")

    ready = sum(1 for entry in results if entry.status == STATUS_READY)
    status = STATUS_READY if ready else (
        STATUS_AMBIGUOUS if any(e.status == STATUS_AMBIGUOUS for e in results)
        else STATUS_NO_EVIDENCE)
    return {"people": results, "union": union, "union_sources": sources,
            "contested": contested, "status": status,
            "version": result.get("version", sam2_seg.MODEL_VERSION),
            "device": result.get("device"), "seconds": result.get("seconds", 0.0)}
