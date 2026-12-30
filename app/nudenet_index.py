"""NudeNet as the exposure verdict of record — one row per detected person.

NudeNet first ran only as a *second opinion* on a since-removed Sapiens2
segmentation debug page.  After comparing the two on a real library, NudeNet
became the verdict and the area-ratio method was retired, so this module owns
the index the search filters read:

  nudenet_persons — per pose instance (photos: ``pose_instance``, sampled
                    video frames: ``video_pose_instance``, the same scope names
                    region_embeddings uses): the crop that was looked at, every
                    box the detector kept, and the *derived* verdict columns
                    (level 0–3, and 0/1/2 = none/covered/exposed for breast,
                    genitalia, buttocks, anus, belly).

Three rules keep this honest:

* Boxes are facts, the level is a preference.  ``rules`` (which class earns
  which grade, the confidence floor, "only boxes inside the pose box") live in
  settings; changing them re-derives the columns in milliseconds and never
  re-runs the model.  The part columns ignore the grade table on purpose — they
  answer "did the detector see this part, bare or covered", which is what the
  part filters ask.
* One image answers with its most exposed person (MAX over people); a video
  with any sampled frame that matches.  The older level/part filters never match
  media without pose instances, and "unknown" means "has people, not indexed
  yet".  The three-state filter additionally reads ``nudenet_scenes`` — the
  whole picture run through the detector once, uncropped — so a person the pose
  detector missed, or a box that belongs to nobody it found, still counts.
* The crop is the pose box padded by 0.3 of its longer side — the definition
  validated in the comparison — so nothing here depends on a Sapiens2 run.

Licence: the weights declare AGPL-3.0 (docs/MODEL-LICENSES.md Note E).  They are
downloaded by the user on demand, the inference code is our own, and nothing
here is shipped with the repository.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import db, image_io, jobs, licenses, nudenet, util
from .i18n import tr
from .infrastructure.resources import artifact_leases

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/nudenet", tags=["nudenet"])

SETTINGS_KEY = "nudenet_index.settings"
LEGACY_SETTINGS_KEY = "sapiens_exposure.settings"     # where the removed debug page kept the table
JOB_KIND = "nudenet_index"
FRAME_AXIS = "nudenet"                                 # video_axis_scans.axis
SCOPE_IMAGE = "pose_instance"
SCOPE_FRAME = "video_pose_instance"
SCOPES = (SCOPE_IMAGE, SCOPE_FRAME)
# nudenet_scenes.scope: the whole photo / whole sampled frame, run once on top of
# the per-person crops (see "whole-picture sweep" below).
SCENE_IMAGE = "image"
SCENE_FRAME = "frame"
CROP_PAD = 0.3
MIN_BOX_PX = 48

GRADES = ("none", "low", "medium", "high")             # level 0..3
LEVEL_CHOICES = GRADES + ("unknown",)                  # what the filter accepts
STATES = ("none", "covered", "exposed")                # part state 0..2
# The four pose regions of the labeling station, so the debug page can say
# which region a class belongs to.  Feet, armpits and faces sit in none.
REGION_PARTS = ("chest", "waist", "hips", "legs")
NUDENET_REGION = {
    "FEMALE_BREAST_EXPOSED": "chest", "FEMALE_BREAST_COVERED": "chest", "MALE_BREAST_EXPOSED": "chest",
    "BELLY_EXPOSED": "waist", "BELLY_COVERED": "waist",
    "FEMALE_GENITALIA_EXPOSED": "hips", "FEMALE_GENITALIA_COVERED": "hips", "MALE_GENITALIA_EXPOSED": "hips",
    "BUTTOCKS_EXPOSED": "hips", "BUTTOCKS_COVERED": "hips", "ANUS_EXPOSED": "hips", "ANUS_COVERED": "hips",
}
# Body parts the index answers about.  NudeNet has no "male breast covered"
# class, so a clothed man's chest reads as "none" here — the docs say so.
PART_LABELS = {
    "breast": {"covered": ("FEMALE_BREAST_COVERED",),
               "exposed": ("FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED")},
    "genitalia": {"covered": ("FEMALE_GENITALIA_COVERED",),
                  "exposed": ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED")},
    "buttocks": {"covered": ("BUTTOCKS_COVERED",), "exposed": ("BUTTOCKS_EXPOSED",)},
    "anus": {"covered": ("ANUS_COVERED",), "exposed": ("ANUS_EXPOSED",)},
    "belly": {"covered": ("BELLY_COVERED",), "exposed": ("BELLY_EXPOSED",)},
}
PARTS = tuple(PART_LABELS)
FILTER_PARTS = ("breast", "genitalia", "buttocks")      # the ones the search UI offers
# Three-state nudity filter: none / exposed / full, mutually exclusive per person.
NUDITY_CLASSES = ("none", "exposed", "full")
# "full" requires an exposed chest above and exposed crotch/buttocks below;
# the belly is not consulted at all.
UPPER_PARTS = ("breast",)
LOWER_PARTS = ("genitalia", "buttocks", "anus")
NUDE_PARTS = UPPER_PARTS + LOWER_PARTS
# Covered breasts / genitalia / buttocks are underwear or swimwear on view, so
# they count as a little rather than nothing (the table the user settled on
# after the first real-library comparison, 2026-09-20).
NUDENET_GRADE_DEFAULTS = {label: "none" for label in nudenet.LABELS}
NUDENET_GRADE_DEFAULTS.update({
    "FEMALE_GENITALIA_EXPOSED": "high", "MALE_GENITALIA_EXPOSED": "high", "ANUS_EXPOSED": "high",
    "FEMALE_BREAST_EXPOSED": "high",
    "BUTTOCKS_EXPOSED": "medium", "FEMALE_GENITALIA_COVERED": "medium",
    "BELLY_EXPOSED": "low", "MALE_BREAST_EXPOSED": "low",
    "FEMALE_BREAST_COVERED": "low", "BUTTOCKS_COVERED": "low",
})
# Pseudo-score pulling a part's covered share towards one half (part_coverage):
# a lone 0.3 box is weak evidence, not a verdict.
COVER_PRIOR = 0.3


# ---------- settings ----------

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class NudeNetSettings(StrictModel):
    """The rule table: instant, over stored boxes."""
    grades: dict[str, Literal["none", "low", "medium", "high"]] = Field(
        default_factory=lambda: dict(NUDENET_GRADE_DEFAULTS))
    min_score: float = Field(0.25, ge=0.0, le=1.0)
    # Only boxes whose centre lies inside this person's pose box: the crop is
    # padded, so a neighbour's body can poke into it.
    inside_bbox: bool = True

    @model_validator(mode="after")
    def consistent(self):
        unknown = set(self.grades) - set(nudenet.LABELS)
        if unknown:
            raise ValueError(tr("{name} 不是 NudeNet 的類別", name=sorted(unknown)[0]))
        for label in nudenet.LABELS:
            self.grades.setdefault(label, NUDENET_GRADE_DEFAULTS[label])
        return self

    def key(self) -> str:
        return hashlib.sha1(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:12]


class IndexSettings(StrictModel):
    rules: NudeNetSettings = Field(default_factory=NudeNetSettings)


def _legacy_rules() -> NudeNetSettings | None:
    """The table tuned on the removed Sapiens2 debug page before this index existed."""
    raw = db.get_setting(LEGACY_SETTINGS_KEY)
    if not raw:
        return None
    try:
        return NudeNetSettings.model_validate(json.loads(raw)["scoring"]["nudenet"])
    except Exception:
        return None


def load_settings() -> IndexSettings:
    raw = db.get_setting(SETTINGS_KEY)
    if raw:
        try:
            return IndexSettings.model_validate(json.loads(raw))
        except Exception:
            pass
    legacy = _legacy_rules()
    return IndexSettings(rules=legacy) if legacy is not None else IndexSettings()


def save_settings(settings: IndexSettings) -> None:
    db.set_setting(SETTINGS_KEY, settings.model_dump_json())


def rules() -> NudeNetSettings:
    return load_settings().rules


# ---------- one person: from boxes to a verdict ----------

def crop_person(rgb: Image.Image, bbox: list[float], pad: float = CROP_PAD,
                min_box_px: int = MIN_BOX_PX) -> tuple[Image.Image, list[float]] | None:
    """Pad the pose box by ``pad`` × its longer side and cut it out of the
    oriented image.  Returns the crop and its normalised box."""
    width, height = rgb.size
    x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) for v in bbox)
    if (x1 - x0) * width < min_box_px or (y1 - y0) * height < min_box_px:
        return None
    margin = pad * max((x1 - x0) * width, (y1 - y0) * height)
    px0, py0 = max(0, int(round(x0 * width - margin))), max(0, int(round(y0 * height - margin)))
    px1, py1 = min(width, int(round(x1 * width + margin))), min(height, int(round(y1 * height + margin)))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return None
    return rgb.crop((px0, py0, px1, py1)), [px0 / width, py0 / height, px1 / width, py1 / height]


def _box_inside_person(box: list[float], crop: dict) -> bool:
    """Is the box centre (crop-normalised) inside this person's pose box?"""
    bbox, crop_box = crop.get("bbox"), crop.get("crop_box")
    if not bbox or not crop_box:
        return True
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0, y0, x1, y1 = ((bbox[i] - crop_box[i % 2]) / max(1e-9, crop_box[i % 2 + 2] - crop_box[i % 2]) for i in range(4))
    return x0 <= cx <= x1 and y0 <= cy <= y1


def kept_boxes(boxes: list[dict], crop: dict, settings: NudeNetSettings) -> list[dict]:
    """The boxes that pass the two thresholds, each annotated with its grade
    and pose region.  Order is preserved (the detector emits best-first)."""
    kept = []
    for box in boxes:
        if box["score"] < settings.min_score:
            continue
        if settings.inside_bbox and not _box_inside_person(box["box"], crop):
            continue
        kept.append({**box, "grade": settings.grades.get(box["label"], "none"),
                     "region": NUDENET_REGION.get(box["label"])})
    return kept


def kept_by_person(scope: str, ref_ids: list[int] | None = None,
                   settings: NudeNetSettings | None = None) -> dict[int, list[dict]]:
    """Every person's kept boxes (:func:`kept_boxes` under the current rule
    table), by instance id; every person of ``scope`` when ``ref_ids`` is
    None. People not run yet, or whose run failed, are absent — "no row" is
    "unknown", never "nothing found"."""
    if ref_ids is not None and not ref_ids:
        return {}
    settings = settings or rules()
    out: dict[int, list[dict]] = {}
    base_sql = ("SELECT ref_id, crop, boxes FROM nudenet_persons "
                "WHERE scope=? AND error IS NULL AND boxes IS NOT NULL")
    if ref_ids is None:
        rows = db.query(base_sql, (scope,))
    else:
        rows = util.query_in_chunks(
            f"{base_sql} AND ref_id IN ({{holes}})",
            [int(v) for v in ref_ids],
            prefix_args=(scope,),
        )
    for r in rows:
        try:
            out[int(r["ref_id"])] = kept_boxes(json.loads(r["boxes"]), json.loads(r["crop"]), settings)
        except (TypeError, ValueError, KeyError):
            continue
    return out


def score_nudenet(boxes: list[dict] | None, crop: dict, settings: NudeNetSettings) -> dict:
    """One person's verdict from its stored boxes.

    grade  = the highest grade any kept box earns ("none" when nothing is
             kept — the detector ran and saw nothing it grades);
    score  = 0 for none, else (grade index + best score at that grade) / 4,
             so grades sort first and confidence breaks ties;
    regions = per pose region, the highest grade among its classes, or
              unknown when no class of that region was detected at all.
    ``boxes`` None means the detector has not run (or failed) for this person.
    """
    if boxes is None:
        return {"score": None, "grade": None, "top": None, "detections": [], "regions": {}, "reason": "not_run"}
    kept = kept_boxes(boxes, crop, settings)
    regions: dict[str, dict] = {}
    for part in REGION_PARTS:
        hits = [b for b in kept if b["region"] == part]
        if not hits:
            regions[part] = {"grade": None, "labels": []}
            continue
        best = max(hits, key=lambda b: (GRADES.index(b["grade"]), b["score"]))
        regions[part] = {"grade": best["grade"], "labels": sorted({b["label"] for b in hits})}
    if not kept:
        return {"score": 0.0, "grade": "none", "top": None, "detections": [], "regions": regions, "reason": None}
    top = max(kept, key=lambda b: (GRADES.index(b["grade"]), b["score"]))
    index = GRADES.index(top["grade"])
    score = 0.0 if index == 0 else round((index + top["score"]) / 4, 4)
    # A "none" verdict has no most-sensitive box worth naming (it would be a face or a covered part).
    return {"score": score, "grade": top["grade"], "top": {"label": top["label"], "score": top["score"]} if index else None,
            "detections": kept, "regions": regions, "reason": None}


def part_states(kept: list[dict]) -> dict[str, int]:
    """0 none / 1 covered / 2 exposed per body part, from the kept boxes.  A
    part both covered and exposed (an open shirt) counts as exposed."""
    labels = {b["label"] for b in kept}
    out = {}
    for part, classes in PART_LABELS.items():
        if labels & set(classes["exposed"]):
            out[part] = 2
        elif labels & set(classes["covered"]):
            out[part] = 1
        else:
            out[part] = 0
    return out


def part_coverage(kept: list[dict], prior: float = COVER_PRIOR) -> dict[str, float]:
    """Covered share 0…1 per body part, from the kept boxes' *scores*; parts
    with no kept box are absent.

    (Σ covered scores + prior/2) / (Σ covered + Σ exposed + prior): a part
    boxed both ways (one breast covered and one bare, a sheer top) lands in
    between instead of counting as bare the way :func:`part_states` does, and
    a lone weak box is pulled towards one half rather than reading as fully
    covered or fully bare (coverage v2)."""
    out = {}
    for part, classes in PART_LABELS.items():
        cov = sum(float(b["score"]) for b in kept if b["label"] in classes["covered"])
        exp = sum(float(b["score"]) for b in kept if b["label"] in classes["exposed"])
        if cov + exp > 0:
            out[part] = (cov + prior / 2) / (cov + exp + prior)
    return out


def derive(boxes: list[dict] | None, crop: dict, settings: NudeNetSettings) -> dict:
    """The columns the filters read, for one person."""
    if boxes is None:
        return {"level": None, "top_label": None, **{part: None for part in PARTS}}
    verdict = score_nudenet(boxes, crop, settings)
    states = part_states(verdict["detections"])
    return {"level": GRADES.index(verdict["grade"]),
            "top_label": verdict["top"]["label"] if verdict["top"] else None, **states}


def to_image_coords(box: list[float], crop: dict) -> list[float]:
    x0, y0, x1, y1 = crop["crop_box"]
    return [round(x0 + box[0] * (x1 - x0), 4), round(y0 + box[1] * (y1 - y0), 4),
            round(x0 + box[2] * (x1 - x0), 4), round(y0 + box[3] * (y1 - y0), 4)]


# ---------- storage ----------

_COLUMNS = ("scope", "ref_id", "media_id", "ts", "model", "crop", "boxes", "error", "indexed_at",
            "level", "top_label", "breast", "genitalia", "buttocks", "anus", "belly", "rules_key")


def store_person(scope: str, ref_id: int, media_id: int, ts: float | None, crop: dict,
                 boxes: list[dict] | None, error: str | None, settings: NudeNetSettings) -> dict:
    derived = derive(boxes, crop, settings)
    row = (scope, int(ref_id), int(media_id), ts, nudenet.MODEL["key"], json.dumps(crop),
           json.dumps(boxes) if boxes is not None else None, error, db.now(),
           derived["level"], derived["top_label"], derived["breast"], derived["genitalia"],
           derived["buttocks"], derived["anus"], derived["belly"], settings.key())
    db.execute(f"INSERT OR REPLACE INTO nudenet_persons({','.join(_COLUMNS)}) "
               f"VALUES({','.join('?' * len(_COLUMNS))})", row)
    return derived


def store_scene(scope: str, media_id: int, ts: float | None, boxes: list[dict] | None,
                error: str | None, settings: NudeNetSettings) -> dict:
    """One whole-picture detection.  The rule table applies as for a person, with
    no person box to be inside of."""
    derived = derive(boxes, {}, settings)
    db.execute(
        "INSERT OR REPLACE INTO nudenet_scenes(scope, media_id, ts, boxes, error, indexed_at, level, top_label, "
        "breast, genitalia, buttocks, anus, belly, rules_key) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (scope, int(media_id), float(ts or 0), json.dumps(boxes) if boxes is not None else None, error, db.now(),
         derived["level"], derived["top_label"], derived["breast"], derived["genitalia"],
         derived["buttocks"], derived["anus"], derived["belly"], settings.key()))
    return derived


def rederive(settings: NudeNetSettings | None = None, *, only_stale: bool = True) -> int:
    """Recompute the derived columns from the stored boxes.  Milliseconds per
    thousand people; never touches the model."""
    settings = settings or rules()
    key = settings.key()
    where = "WHERE boxes IS NOT NULL" + (" AND (rules_key IS NULL OR rules_key != ?)" if only_stale else "")
    rows = db.query(f"SELECT scope, ref_id, crop, boxes FROM nudenet_persons {where}", (key,) if only_stale else ())
    updates = []
    for r in rows:
        try:
            d = derive(json.loads(r["boxes"]), json.loads(r["crop"]), settings)
        except (TypeError, ValueError):
            continue
        updates.append((d["level"], d["top_label"], d["breast"], d["genitalia"], d["buttocks"],
                        d["anus"], d["belly"], key, r["scope"], int(r["ref_id"])))
    scene_where = "WHERE boxes IS NOT NULL" + (" AND (rules_key IS NULL OR rules_key != ?)" if only_stale else "")
    scene_updates = []
    for r in db.query(f"SELECT scope, media_id, ts, boxes FROM nudenet_scenes {scene_where}",
                      (key,) if only_stale else ()):
        try:
            d = derive(json.loads(r["boxes"]), {}, settings)
        except (TypeError, ValueError):
            continue
        scene_updates.append((d["level"], d["top_label"], d["breast"], d["genitalia"], d["buttocks"],
                              d["anus"], d["belly"], key, r["scope"], int(r["media_id"]), float(r["ts"])))
    if scene_updates:
        db.executemany("UPDATE nudenet_scenes SET level=?, top_label=?, breast=?, genitalia=?, buttocks=?, "
                       "anus=?, belly=?, rules_key=? WHERE scope=? AND media_id=? AND ts=?", scene_updates)
    if updates:
        db.executemany("UPDATE nudenet_persons SET level=?, top_label=?, breast=?, genitalia=?, buttocks=?, "
                       "anus=?, belly=?, rules_key=? WHERE scope=? AND ref_id=?", updates)
        # The exposure axis and front/back read the same kept boxes: a changed
        # score threshold or inside-box rule must reach them too.
        from . import pose, regions
        regions.rescore_coverage_from_nudenet()
        pose.reclassify_stored_orientations()
    return len(updates) + len(scene_updates)


def prune() -> int:
    """Drop rows whose pose instance no longer exists (re-detected poses get
    new ids; deleted media cascade their instances but not these rows)."""
    before = db.query("SELECT COUNT(*) n FROM nudenet_persons")[0]["n"]
    db.execute("DELETE FROM nudenet_persons WHERE scope=? AND ref_id NOT IN (SELECT id FROM pose_instances)",
               (SCOPE_IMAGE,))
    db.execute("DELETE FROM nudenet_persons WHERE scope=? AND ref_id NOT IN (SELECT id FROM video_pose_instances)",
               (SCOPE_FRAME,))
    after = db.query("SELECT COUNT(*) n FROM nudenet_persons")[0]["n"]
    # Whole-picture rows follow their media: a deleted photo, a deleted video, or a
    # frame the sampler no longer has (nothing else cascades into this table).
    before_scenes = db.query("SELECT COUNT(*) n FROM nudenet_scenes")[0]["n"]
    db.execute("DELETE FROM nudenet_scenes WHERE scope=? AND media_id NOT IN (SELECT id FROM images)",
               (SCENE_IMAGE,))
    db.execute("DELETE FROM nudenet_scenes WHERE scope=? AND NOT EXISTS ("
               "SELECT 1 FROM video_pose_scans s WHERE s.video_id=nudenet_scenes.media_id AND s.ts=nudenet_scenes.ts) "
               "AND NOT EXISTS (SELECT 1 FROM video_pose_instances p "
               "WHERE p.video_id=nudenet_scenes.media_id AND p.ts=nudenet_scenes.ts)", (SCENE_FRAME,))
    after_scenes = db.query("SELECT COUNT(*) n FROM nudenet_scenes")[0]["n"]
    return int(before - after) + int(before_scenes - after_scenes)


def person_row(scope: str, ref_id: int) -> dict | None:
    rows = db.query("SELECT * FROM nudenet_persons WHERE scope=? AND ref_id=?", (scope, int(ref_id)))
    return dict(rows[0]) if rows else None


def person_verdict(scope: str, ref_id: int, settings: NudeNetSettings | None = None) -> dict | None:
    """One person's stored boxes, verdict and part states, boxes in image
    coordinates — what the debug pages draw."""
    row = person_row(scope, ref_id)
    if row is None:
        return None
    settings = settings or rules()
    crop = json.loads(row["crop"])
    boxes = json.loads(row["boxes"]) if row["boxes"] else None
    verdict = score_nudenet(boxes, crop, settings)
    out = {"scope": scope, "ref_id": int(ref_id), "crop": crop, "error": row["error"],
           "indexed_at": row["indexed_at"], "grade": verdict["grade"], "score": verdict["score"],
           "top": verdict["top"], "regions": verdict["regions"],
           "parts": {part: STATES[row[part]] if row[part] is not None else None for part in PARTS},
           "detections": [{**b, "box": to_image_coords(b["box"], crop)} for b in verdict["detections"]],
           "raw": [{**b, "box": to_image_coords(b["box"], crop)} for b in (boxes or [])],
           "reason": "error" if row["error"] else verdict["reason"]}
    return out


# ---------- the index job ----------

def pending_images(limit: int | None = None) -> list:
    """Photos with people whose NudeNet pass is missing or older than their
    pose pass (a re-detected skeleton has new instance ids)."""
    sql = """SELECT i.id, i.path FROM images i
             WHERE i.missing=0 AND i.pose_indexed_at IS NOT NULL
               AND (i.nudenet_indexed_at IS NULL OR i.nudenet_indexed_at < i.pose_indexed_at)
               AND EXISTS (SELECT 1 FROM pose_instances p WHERE p.image_id=i.id)
             ORDER BY i.id"""
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql)


def pending_frames(limit: int | None = None) -> list:
    """Sampled frames with people this index has not looked at.  Keyed like
    regions.pending_video_frames: a frame is (video_id, ts)."""
    # Skip reference-only frames; they do not contribute to video nudity verdicts (reference_frames).
    sql = f"""SELECT DISTINCT p.video_id, p.ts, v.path FROM video_pose_instances p
             JOIN videos v ON v.id = p.video_id
             WHERE v.missing = 0 AND {db.not_reference_frame("p")}
               AND NOT EXISTS (SELECT 1 FROM video_axis_scans s
                               WHERE s.video_id = p.video_id AND s.ts = p.ts AND s.axis = ?)
             ORDER BY p.video_id, p.ts"""
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql, (FRAME_AXIS,))


def pending_scene_images(limit: int | None = None) -> list:
    """Photos the pose pass has looked at (people or not) whose whole picture has
    not been through the detector since — a re-detected skeleton means the file
    or the pose settings changed, so the sweep is redone with it."""
    sql = f"""SELECT i.id, i.path FROM images i
             WHERE i.missing=0 AND i.pose_indexed_at IS NOT NULL
               AND NOT EXISTS (SELECT 1 FROM nudenet_scenes s WHERE s.scope='{SCENE_IMAGE}'
                               AND s.media_id=i.id AND s.indexed_at >= i.pose_indexed_at)
             ORDER BY i.id"""
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql)


def pending_scene_frames(limit: int | None = None, only: tuple[int, float] | None = None) -> list:
    """Sampled frames the pose pass scanned — with people or without — whose
    whole picture the detector has not seen.  Reference-only frames are skipped,
    as in :func:`pending_frames`.  ``only`` re-asks about one (video_id, ts)."""
    where = ""
    args: tuple = ()
    if only is not None:
        where = "AND f.video_id = ? AND f.ts = ?"
        args = (int(only[0]), float(only[1]))
    sql = f"""SELECT f.video_id, f.ts, v.path
             FROM (SELECT video_id, ts FROM video_pose_scans
                   UNION SELECT video_id, ts FROM video_pose_instances) f
             JOIN videos v ON v.id = f.video_id
             WHERE v.missing = 0 AND {db.not_reference_frame("f")}
               AND NOT EXISTS (SELECT 1 FROM nudenet_scenes s WHERE s.scope='{SCENE_FRAME}'
                               AND s.media_id = f.video_id AND s.ts = f.ts)
               {where}
             ORDER BY f.video_id, f.ts"""
    if limit:
        sql += f" LIMIT {int(limit)}"
    return db.query(sql, args)


def _mark_image(image_id: int) -> None:
    db.execute("UPDATE images SET nudenet_indexed_at=? WHERE id=?", (db.now(), int(image_id)))


def _mark_frame(video_id: int, ts: float) -> None:
    db.execute("INSERT OR REPLACE INTO video_axis_scans(video_id, ts, axis, scanned_at) VALUES (?,?,?,?)",
               (int(video_id), float(ts), FRAME_AXIS, db.now()))


def _index_people(rgb: Image.Image, scope: str, media_id: int, ts: float | None,
                  instances: list, settings: NudeNetSettings, *,
                  checkpoint=None) -> tuple[int, list[str]]:
    """Run the detector over every instance of one decoded picture."""
    errors: list[str] = []
    done = 0
    for inst in instances:
        if checkpoint is not None:
            checkpoint()
        try:
            bbox = json.loads(inst["bbox"]) if inst["bbox"] else [0.0, 0.0, 1.0, 1.0]
        except (TypeError, ValueError):
            bbox = [0.0, 0.0, 1.0, 1.0]
        crop_meta = {"bbox": [float(v) for v in bbox], "size": [rgb.width, rgb.height]}
        cut = crop_person(rgb, bbox)
        if cut is None:
            if checkpoint is not None:
                checkpoint()
            store_person(scope, inst["id"], media_id, ts, crop_meta, None, "too_small", settings)
            done += 1
            continue
        crop, crop_box = cut
        crop_meta["crop_box"] = crop_box
        try:
            boxes = nudenet.detect(crop)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:                       # one bad crop must not sink the run
            if checkpoint is not None:
                checkpoint()
            store_person(scope, inst["id"], media_id, ts, crop_meta, None, f"detect: {exc}"[:300], settings)
            errors.append(f"{scope} {inst['id']}: {exc}")
        else:
            if checkpoint is not None:
                checkpoint()
            store_person(scope, inst["id"], media_id, ts, crop_meta, boxes, None, settings)
        done += 1
        if checkpoint is not None:
            checkpoint()
    return done, errors


def run_index_job(context: jobs.JobContext) -> None:
    """Index every pending photo person, then every pending frame person.

    Resumable and interruptible: a photo is marked only after all its people
    are stored, and a frame is marked only after all of its people are stored
    while its video artifact lease is held.  A shutdown or user cancellation
    is raised through ``JobContext`` so the runner can apply its typed state
    transition; it is never converted into a per-person detector error.
    The weights are fetched here when missing, so the settings card's one
    button is enough.
    """
    from . import pose, video as video_mod

    payload = context.payload
    progress = context.report_progress
    checkpoint = context.checkpoint
    settings = rules()
    want_frames = bool(payload.get("frames", True))
    started = time.time()
    state = {"phase": "load", "done": 0, "total": 0, "images": 0, "frames": 0, "persons": 0,
             "errors": [], "provider": None}
    checkpoint()
    progress(dict(state))

    if not nudenet.is_downloaded():
        state["phase"] = "download"
        progress(dict(state))

        def download_progress(info):
            checkpoint()
            progress({**state, "download": info})

        nudenet.download(download_progress)
        checkpoint()
    prune()
    checkpoint()
    rederive(settings)
    checkpoint()

    images = pending_images()
    frames = pending_frames() if want_frames else []
    scene_images = pending_scene_images()
    scene_frames = pending_scene_frames() if want_frames else []
    checkpoint()
    image_ids = [int(r["id"]) for r in images]
    person_total = 0
    if image_ids:
        for row in util.query_in_chunks(
            "SELECT COUNT(*) n FROM pose_instances WHERE image_id IN ({holes})",
            image_ids,
        ):
            person_total += row["n"]
    if frames:
        for frame in frames:
            checkpoint()
            person_total += db.query(
                "SELECT COUNT(*) n FROM video_pose_instances WHERE video_id=? AND ts=?",
                (int(frame["video_id"]), float(frame["ts"])))[0]["n"]
    sweep_total = len(scene_images) + len(scene_frames)
    person_total += sweep_total
    state.update({"total": person_total, "images_total": len(images), "frames_total": len(frames),
                  "scenes_total": sweep_total})
    if not person_total:
        state["phase"] = "done"
        progress(dict(state))
        return

    checkpoint()
    nudenet.load()
    checkpoint()
    state["provider"] = nudenet.provider()
    reported = time.time()

    def report(force: bool = False) -> None:
        nonlocal reported
        if not force and time.time() - reported < 2:
            return
        reported = time.time()
        elapsed = reported - started
        rate = state["done"] / elapsed if elapsed > 0 else 0
        state["pct"] = int(state["done"] / state["total"] * 100) if state["total"] else 100
        state["eta_s"] = int((state["total"] - state["done"]) / rate) if rate else None
        progress({**state, "errors": state["errors"][-5:]})

    state["phase"] = "images"
    for row in images:
        checkpoint()
        instances = db.query("SELECT id, bbox FROM pose_instances WHERE image_id=? ORDER BY person_idx",
                             (int(row["id"]),))
        checkpoint()
        db.execute("DELETE FROM nudenet_persons WHERE scope=? AND media_id=?", (SCOPE_IMAGE, int(row["id"])))
        checkpoint()
        try:
            with Image.open(row["path"]) as src:
                rgb = image_io.oriented_rgb(src)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            for inst in instances:
                checkpoint()
                store_person(SCOPE_IMAGE, inst["id"], int(row["id"]), None, {}, None, f"decode: {exc}"[:300], settings)
            state["errors"].append(f"image {row['id']}: {exc}")
            state["done"] += len(instances)
        else:
            done, errors = _index_people(
                rgb, SCOPE_IMAGE, int(row["id"]), None, instances, settings,
                checkpoint=checkpoint)
            state["done"] += done
            state["errors"].extend(errors)
        checkpoint()
        _mark_image(int(row["id"]))
        # front/back reads these boxes (pose.with_nudenet_facing)
        pose.reclassify_stored_orientations(photos=[int(inst["id"]) for inst in instances], frames=[])
        state["images"] += 1
        state["persons"] = state["done"]
        report()

    state["phase"] = "frames"
    max_side = int(video_mod.config()["frame_max_side"]) if frames else 0
    for row in frames:
        checkpoint()
        video_id, ts = int(row["video_id"]), float(row["ts"])
        try:
            # Candidate rows are only a snapshot.  Wait for the per-video
            # writer lease before re-reading the frame, pose instances, and
            # source path.  No database transaction is held while waiting.
            with artifact_leases.write(video_id, checkpoint=checkpoint):
                checkpoint()
                fresh = db.query(
                    "SELECT DISTINCT p.ts, v.path "
                    "FROM video_pose_instances p JOIN videos v ON v.id=p.video_id "
                    "WHERE p.video_id=? AND p.ts=? AND v.missing=0 "
                    "AND NOT EXISTS (SELECT 1 FROM video_axis_scans s "
                    "                WHERE s.video_id=p.video_id AND s.ts=p.ts AND s.axis=?)",
                    (video_id, ts, FRAME_AXIS),
                )
                if not fresh:
                    state["stale_frames"] = state.get("stale_frames", 0) + 1
                else:
                    ts = float(fresh[0]["ts"])
                    path = fresh[0]["path"]
                    instances = db.query(
                        "SELECT id, bbox FROM video_pose_instances "
                        "WHERE video_id=? AND ts=? ORDER BY person_idx",
                        (video_id, ts),
                    )
                    if not instances:
                        state["stale_frames"] = state.get("stale_frames", 0) + 1
                    else:
                        checkpoint()
                        db.execute(
                            "DELETE FROM nudenet_persons WHERE scope=? AND media_id=? AND ts=?",
                            (SCOPE_FRAME, video_id, ts),
                        )
                        checkpoint()
                        try:
                            rgb = video_mod.extract_frame_at(path, ts, max_side).convert("RGB")
                        except (jobs.JobCancelled, jobs.JobShutdownRequested):
                            raise
                        except Exception as exc:
                            for inst in instances:
                                checkpoint()
                                store_person(
                                    SCOPE_FRAME, inst["id"], video_id, ts, {}, None,
                                    f"decode: {exc}"[:300], settings)
                            state["errors"].append(f"video {video_id}@{ts:.2f}: {exc}")
                            state["done"] += len(instances)
                        else:
                            done, errors = _index_people(
                                rgb, SCOPE_FRAME, video_id, ts, instances, settings,
                                checkpoint=checkpoint)
                            state["done"] += done
                            state["errors"].extend(errors)
                        checkpoint()
                        _mark_frame(video_id, ts)
                        pose.reclassify_stored_orientations(
                            photos=[], frames=[int(inst["id"]) for inst in instances])
                        state["frames"] += 1
                        state["persons"] = state["done"]
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            state["errors"].append(f"video {video_id}@{ts:.2f}: {exc}")
        if state.get("frames", 0) or state.get("stale_frames", 0):
            # Keep progress updates outside the lease so a slow UI/database
            # write cannot extend the artifact critical section.
            report()

    _sweep_scenes(scene_images, scene_frames, settings, state, report, checkpoint)

    state["phase"] = "done"
    state["seconds"] = round(time.time() - started, 1)
    report(force=True)


def _sweep_scenes(scene_images: list, scene_frames: list, settings: NudeNetSettings, state: dict,
                  report, checkpoint) -> None:
    """The whole-picture pass: every photo and sampled frame goes through the
    detector once, uncropped.  The per-person crops cannot see a person the pose
    detector missed (an illustration, a cut-off body, someone half hidden) or a
    box that sits in a crop but belongs to nobody the pose pass found — this
    pass is what makes "none" mean "nothing exposed anywhere in the picture"."""
    from . import video as video_mod

    state["phase"] = "scenes"
    for row in scene_images:
        checkpoint()
        image_id = int(row["id"])
        try:
            with Image.open(row["path"]) as src:
                rgb = image_io.oriented_rgb(src)
            boxes = nudenet.detect(rgb)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            store_scene(SCENE_IMAGE, image_id, None, None, f"detect: {exc}"[:300], settings)
            state["errors"].append(f"scene image {image_id}: {exc}")
        else:
            store_scene(SCENE_IMAGE, image_id, None, boxes, None, settings)
        checkpoint()
        state["done"] += 1
        state["scenes"] = state.get("scenes", 0) + 1
        report()

    max_side = int(video_mod.config()["frame_max_side"]) if scene_frames else 0
    for row in scene_frames:
        checkpoint()
        video_id, ts = int(row["video_id"]), float(row["ts"])
        try:
            with artifact_leases.write(video_id, checkpoint=checkpoint):
                checkpoint()
                # The candidate row is a snapshot: wait for the lease, then ask again
                # whether the frame (and the video) is still there to be looked at.
                fresh = pending_scene_frames(only=(video_id, ts))
                if not fresh:
                    state["done"] += 1
                    continue
                try:
                    rgb = video_mod.extract_frame_at(fresh[0]["path"], ts, max_side).convert("RGB")
                    boxes = nudenet.detect(rgb)
                except (jobs.JobCancelled, jobs.JobShutdownRequested):
                    raise
                except Exception as exc:
                    store_scene(SCENE_FRAME, video_id, ts, None, f"detect: {exc}"[:300], settings)
                    state["errors"].append(f"scene video {video_id}@{ts:.2f}: {exc}")
                else:
                    store_scene(SCENE_FRAME, video_id, ts, boxes, None, settings)
        except (jobs.JobCancelled, jobs.JobShutdownRequested):
            raise
        except Exception as exc:
            state["errors"].append(f"scene video {video_id}@{ts:.2f}: {exc}")
        state["done"] += 1
        state["scenes"] = state.get("scenes", 0) + 1
        report()


def start_index(frames: bool = True) -> int | None:
    if jobs.has_active(JOB_KIND):
        return None
    return jobs.enqueue(JOB_KIND, {"frames": bool(frames)})


# ---------- what the filters read ----------

class ExposureFilter(BaseModel):
    """The parsed search filter.  Empty lists mean "no restriction"."""
    model_config = ConfigDict(extra="forbid")
    levels: list[str] = Field(default_factory=list)
    breast: list[str] = Field(default_factory=list)
    genitalia: list[str] = Field(default_factory=list)
    buttocks: list[str] = Field(default_factory=list)
    nudity: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def known_values(self):
        bad = [v for v in self.levels if v not in LEVEL_CHOICES]
        if bad:
            raise ValueError(f"exposure must be one of: {', '.join(LEVEL_CHOICES)}")
        for part in FILTER_PARTS:
            bad = [v for v in getattr(self, part) if v not in STATES]
            if bad:
                raise ValueError(f"{part} must be one of: {', '.join(STATES)}")
        bad = [v for v in self.nudity if v not in NUDITY_CLASSES]
        if bad:
            raise ValueError(f"nudity must be one of: {', '.join(NUDITY_CLASSES)}")
        return self

    def active(self) -> bool:
        return bool(self.levels or self.breast or self.genitalia or self.buttocks or self.nudity)

    def public(self) -> dict:
        """The request's own key names (``exposure``, not ``levels``) — what a
        response echoes back so the caller can compare it with what it sent."""
        return {"exposure": list(self.levels), "breast": list(self.breast),
                "genitalia": list(self.genitalia), "buttocks": list(self.buttocks),
                "nudity": list(self.nudity)}


def parse_filter(exposure: str | list | None = None, breast: str | list | None = None,
                 genitalia: str | list | None = None, buttocks: str | list | None = None,
                 nudity: str | list | None = None) -> ExposureFilter | None:
    """Query-string form ("medium,high") or list form → filter, or None when
    every field is empty.  Raises ValueError on unknown values."""
    def split(value):
        if value is None:
            return []
        if isinstance(value, str):
            value = value.split(",")
        return [str(v).strip() for v in value if str(v).strip()]
    try:
        flt = ExposureFilter(levels=split(exposure), breast=split(breast),
                             genitalia=split(genitalia), buttocks=split(buttocks),
                             nudity=split(nudity))
    except ValueError as exc:
        # Pydantic wraps the validator's sentence; hand the caller just that sentence.
        line = next((ln for ln in str(exc).splitlines() if "must be one of" in ln), str(exc))
        raise ValueError(line.split("Value error, ", 1)[-1].split(" [type=")[0].strip()) from None
    return flt if flt.active() else None


def nudity_class(level: int | None, parts: dict[str, int | None]) -> int | None:
    """One person's none (0) / exposed (1) / full (2), or None when unjudged.

    ``exposed`` is the top grade of the rule table — by default an exposed female
    breast, exposed genitalia or an exposed anus; a bare male chest or bare
    buttocks alone stay at ``none``.  ``full`` is ``exposed`` plus an exposed chest
    above and exposed genitalia, buttocks or anus below, with no covered box on any
    of those parts: a topless photo in jeans has no lower exposed box, and one
    in a bikini bottom has a covered one.  A cropped upper-body shot cannot
    prove the lower half and so stays ``exposed``.  The belly plays no part.
    """
    if level is None:
        return None
    if level < len(GRADES) - 1:
        return 0
    states = {part: parts.get(part) or 0 for part in NUDE_PARTS}
    if (any(states[p] == 1 for p in NUDE_PARTS)
            or not any(states[p] == 2 for p in UPPER_PARTS)
            or not any(states[p] == 2 for p in LOWER_PARTS)):
        return 1
    return 2


def _matches(flt: ExposureFilter, level: int | None, parts: dict[str, int | None],
             nude: int | None = None) -> bool:
    if flt.levels:
        name = GRADES[level] if level is not None else "unknown"
        if name not in flt.levels:
            return False
    for part in FILTER_PARTS:
        wanted = getattr(flt, part)
        if not wanted:
            continue
        state = parts.get(part)
        if state is None or STATES[state] not in wanted:
            return False
    if flt.nudity:
        if nude is None or NUDITY_CLASSES[nude] not in flt.nudity:
            return False
    return True


def _max(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else max(a, b)


def _media_verdicts(rows) -> dict:
    """Per-person rows → one verdict per media key: the most exposed person
    (D-4).  Level and part states are column-wise maxima, as before; the
    nudity class is decided per person first, so two half-dressed people can
    never add up to one ``full`` photo."""
    out: dict = {}
    for r in rows:
        parts = {part: r[part] for part in PARTS}
        nude = nudity_class(r["level"], parts)
        cur = out.get(r["media_key"])
        if cur is None:
            out[r["media_key"]] = {"level": r["level"], "parts": parts, "nude": nude}
            continue
        cur["level"] = _max(cur["level"], r["level"])
        cur["parts"] = {part: _max(cur["parts"][part], parts[part]) for part in PARTS}
        cur["nude"] = _max(cur["nude"], nude)
    return out


_PERSON_COLUMNS = "n.level, " + ", ".join(f"n.{part}" for part in PARTS)


def _scene_verdicts(scope: str) -> dict:
    """Whole-picture rows → {media key: {level, parts}}, key = image id for
    photos and (video_id, ts) for frames.  A row whose detection failed carries
    no verdict and is left out: that picture stays unknown."""
    rows = db.query(f"SELECT media_id, ts, {_PERSON_COLUMNS.replace('n.', '')} FROM nudenet_scenes "
                    "WHERE scope=? AND boxes IS NOT NULL AND level IS NOT NULL", (scope,))
    out = {}
    for r in rows:
        key = int(r["media_id"]) if scope == SCENE_IMAGE else (int(r["media_id"]), float(r["ts"]))
        out[key] = {"level": r["level"], "parts": {part: r[part] for part in PARTS}}
    return out


def _with_scenes(verdicts: dict, scenes: dict) -> dict:
    """Fold the whole-picture verdicts into the per-person ones.

    A picture the pose pass found nobody in is judged by its scene alone — that
    is the only look anyone took at it, and a figure the pose detector missed is
    exactly what it is for.  A picture with people keeps its per-person verdict
    and can only be lifted to ``exposed`` by the scene (a box that belongs to nobody
    the pose pass found), never to ``full``: the scene cannot tell one person from
    two, and two half-dressed people never add up to one nude."""
    out = dict(verdicts)
    for key, scene in scenes.items():
        nude = nudity_class(scene["level"], scene["parts"])
        cur = out.get(key)
        if cur is None:
            out[key] = {"level": scene["level"], "parts": dict(scene["parts"]), "nude": nude, "scene_only": True}
            continue
        out[key] = {"level": _max(cur["level"], scene["level"]),
                    "parts": {part: _max(cur["parts"][part], scene["parts"][part]) for part in PARTS},
                    "nude": _max(cur["nude"], min(nude, 1))}
    return out


def _image_verdicts(scenes: bool = True) -> dict[int, dict]:
    """image_id → verdict (most exposed person, plus the whole-picture sweep when
    ``scenes``)."""
    rows = db.query(f"""SELECT p.image_id AS media_key, {_PERSON_COLUMNS}
                        FROM pose_instances p
                        LEFT JOIN nudenet_persons n ON n.scope='{SCOPE_IMAGE}' AND n.ref_id = p.id""")
    out = {int(key): v for key, v in _media_verdicts(rows).items()}
    return _with_scenes(out, _scene_verdicts(SCENE_IMAGE)) if scenes else out


def image_ids(flt: ExposureFilter) -> set[int]:
    """Photos whose most exposed person — or whole picture — satisfies the filter.

    The three-state filter reads the whole-picture sweep too: a photo nobody was
    found in answers by what the sweep saw (nothing exposed -> ``none``, which a
    photo the sweep has not reached yet cannot claim), and a box the pose pass
    could not attribute to anyone still counts.  The older level/part filters
    are about a person's state and keep NUDENET D-4 (no people → no match)."""
    verdicts = _image_verdicts(scenes=bool(flt.nudity) and not _person_filter_active(flt))
    return {key for key, v in verdicts.items()
            if _matches(flt, v["level"], v["parts"], v["nude"])}


def _person_filter_active(flt: ExposureFilter) -> bool:
    """The older level/part filters, which judge each sampled frame alone."""
    return bool(flt.levels or any(getattr(flt, part) for part in FILTER_PARTS))


def _frame_verdicts(scenes: bool = False) -> dict[tuple[int, float], dict]:
    rows = db.query(f"""SELECT p.video_id, p.ts, {_PERSON_COLUMNS}
                        FROM video_pose_instances p
                        LEFT JOIN nudenet_persons n ON n.scope='{SCOPE_FRAME}' AND n.ref_id = p.id""")
    keyed = [{**dict(r), "media_key": (int(r["video_id"]), float(r["ts"]))} for r in rows]
    out = _media_verdicts(keyed)
    return _with_scenes(out, _scene_verdicts(SCENE_FRAME)) if scenes else out


def video_nudity() -> dict[int, int | None]:
    """video_id -> none (0) / exposed (1) / full (2), or None when no frame is
    judged yet.

    A video is as exposed as its most exposed sampled frame.  A frame is judged
    by its people and by the whole-picture sweep (:func:`_with_scenes`); a frame
    the pose pass
    found nobody in is judged by the sweep alone, and one the sweep has not
    reached adds nothing, the same way an unjudged person adds nothing to a
    photo.
    """
    out: dict[int, int | None] = {}
    for (video_id, _ts), verdict in _frame_verdicts(scenes=True).items():
        out[video_id] = _max(out.get(video_id), verdict["nude"])
    return out


def _videos_by_nudity(flt: ExposureFilter) -> set[int]:
    return {video_id for video_id, nude in video_nudity().items()
            if nude is not None and NUDITY_CLASSES[nude] in flt.nudity}


def frame_keys(flt: ExposureFilter) -> set[tuple[int, float]]:
    """(video_id, ts) of sampled frames that satisfy the filter.

    The level/part filters judge each frame on its own (its most exposed
    person).  The three-state filter judges the whole video, so every sampled
    frame of a matching video passes and no frame of a non-matching one does:
    a clothed moment of a video that is nude elsewhere is not ``none``.
    """
    out: set[tuple[int, float]] | None = None
    if _person_filter_active(flt):
        out = {key for key, v in _frame_verdicts().items()
               if _matches(flt, v["level"], v["parts"])}
    if flt.nudity:
        videos = _videos_by_nudity(flt)
        frames: set[tuple[int, float]] = set()
        if videos:
            frames.update(
                (int(r["video_id"]), float(r["ts"]))
                for r in util.query_in_chunks(
                    "SELECT DISTINCT video_id, ts FROM video_frames WHERE video_id IN ({holes})",
                    sorted(videos),
                )
            )
        out = frames if out is None else out & frames
    return out or set()


def video_ids(flt: ExposureFilter) -> set[int]:
    """Videos that satisfy the filter: for the level/part filters, at least
    one sampled frame does; for the three-state filter, the video as a whole
    (its most exposed frame) does."""
    out: set[int] | None = None
    if _person_filter_active(flt):
        out = {video_id for (video_id, _ts), v in _frame_verdicts().items()
               if _matches(flt, v["level"], v["parts"])}
    if flt.nudity:
        videos = _videos_by_nudity(flt)
        out = videos if out is None else out & videos
    return out or set()


# ---------- sorting by exposure ----------

def _rank_of(verdict: dict) -> tuple[int, int, int] | None:
    """(nudity class, rule-table level, exposed part count) — tie-broken left to right.
    Returns None when unjudged (nude is None)."""
    if verdict["nude"] is None:
        return None
    exposed = sum(1 for part in NUDE_PARTS if (verdict["parts"].get(part) or 0) == 2)
    return (verdict["nude"], verdict["level"] or 0, exposed)


def exposure_ranks() -> tuple[dict[int, tuple], dict[int, tuple]]:
    """({image_id: rank}, {video_id: rank}) for sorting collections by exposure.

    Matches filter semantics: most exposed person per photo, most exposed sampled
    frame per video, plus the whole-picture sweep (items with no detected people
    rely solely on the scene sweep). Unjudged items have no rank and sort last.
    """
    images = {key: rank for key, v in _image_verdicts().items()
              if (rank := _rank_of(v)) is not None}

    videos: dict[int, tuple] = {}
    for (video_id, _ts), v in _frame_verdicts(scenes=True).items():
        rank = _rank_of(v)
        if rank is not None and rank > videos.get(video_id, (-1,)):
            videos[video_id] = rank
    return images, videos


def sort_by_exposure(items: list[dict], descending: bool = True) -> list[dict]:
    """Sort collection items (photo ``id``, video ``video_id``) by exposure.
    Ties keep input order; unjudged items always go last."""
    images, videos = exposure_ranks()

    def rank(item: dict):
        if item.get("type") == "video":
            return videos.get(item["video_id"])
        return images.get(item["id"])

    ranked = [(rank(item), item) for item in items]
    judged = sorted((e for e in ranked if e[0] is not None),
                    key=lambda e: e[0], reverse=descending)      # sorted() is stable even with reverse=True
    unjudged = [e for e in ranked if e[0] is None]
    return [item for _, item in judged + unjudged]


# ---------- status & API ----------

def status() -> dict:
    settings = load_settings()
    key = settings.rules.key()
    counts = db.query("""SELECT scope, level, COUNT(*) n FROM nudenet_persons GROUP BY scope, level""")
    levels = {scope: {name: 0 for name in LEVEL_CHOICES} for scope in SCOPES}
    persons = {scope: 0 for scope in SCOPES}
    for r in counts:
        name = GRADES[r["level"]] if r["level"] is not None else "unknown"
        levels[r["scope"]][name] += int(r["n"])
        persons[r["scope"]] += int(r["n"])
    errors = db.query("SELECT COUNT(*) n FROM nudenet_persons WHERE error IS NOT NULL")[0]["n"]
    stale = db.query("SELECT COUNT(*) n FROM nudenet_persons WHERE boxes IS NOT NULL AND (rules_key IS NULL OR rules_key != ?)",
                     (key,))[0]["n"]
    images_eligible = db.query("""SELECT COUNT(*) n FROM images i WHERE i.missing=0 AND i.pose_indexed_at IS NOT NULL
                                  AND EXISTS (SELECT 1 FROM pose_instances p WHERE p.image_id=i.id)""")[0]["n"]
    images_pending = len(pending_images())
    frames_eligible = db.query("""SELECT COUNT(*) n FROM (SELECT DISTINCT p.video_id, p.ts FROM video_pose_instances p
                                  JOIN videos v ON v.id=p.video_id WHERE v.missing=0)""")[0]["n"]
    frames_pending = len(pending_frames())
    scene_images, scene_frames = len(pending_scene_images()), len(pending_scene_frames())
    scene_eligible = db.query(f"""SELECT
        (SELECT COUNT(*) FROM images i WHERE i.missing=0 AND i.pose_indexed_at IS NOT NULL)
        + (SELECT COUNT(*) FROM (SELECT video_id, ts FROM video_pose_scans
                                 UNION SELECT video_id, ts FROM video_pose_instances) f
           JOIN videos v ON v.id=f.video_id WHERE v.missing=0 AND {db.not_reference_frame("f")}) AS n""")[0]["n"]
    model = licenses.localized_spec(
        {k: v for k, v in nudenet.MODEL.items() if k not in ("sha256", "url")})
    return {
        "downloaded": nudenet.is_downloaded(), "provider": nudenet.provider(), "model": model,
        "license": licenses.localized(nudenet.MODEL["license"]),
        "images": {"eligible": int(images_eligible), "done": int(images_eligible - images_pending),
                   "pending": int(images_pending)},
        "frames": {"eligible": int(frames_eligible), "done": int(frames_eligible - frames_pending),
                   "pending": int(frames_pending)},
        "scenes": {"eligible": int(scene_eligible), "done": int(scene_eligible - scene_images - scene_frames),
                   "images_pending": int(scene_images), "frames_pending": int(scene_frames),
                   "pending": int(scene_images + scene_frames)},
        "persons": {"total": sum(persons.values()), "by_scope": persons, "errors": int(errors),
                    "levels": levels},
        "rules": settings.rules.model_dump(), "rules_key": key, "rules_stale": int(stale),
        "labels": list(nudenet.LABELS), "parts": {part: dict(classes) for part, classes in PART_LABELS.items()},
        "job": jobs.get_latest(JOB_KIND),
    }


class RulesIn(StrictModel):
    rules: NudeNetSettings


class IndexIn(StrictModel):
    frames: bool = True


@router.get("/status")
def api_status():
    return status()


@router.get("/rules")
def api_rules():
    settings = load_settings()
    return {"rules": settings.rules.model_dump(), "rules_key": settings.rules.key(),
            "defaults": dict(NUDENET_GRADE_DEFAULTS)}


@router.put("/rules")
def api_put_rules(body: RulesIn):
    settings = IndexSettings(rules=body.rules)
    save_settings(settings)
    changed = rederive(settings.rules)
    return {"rules": settings.rules.model_dump(), "rules_key": settings.rules.key(), "rederived": changed}


@router.post("/index")
def api_index(body: IndexIn | None = None):
    job_id = start_index(frames=body.frames if body else True)
    if job_id is None:
        raise HTTPException(409, tr("NudeNet 索引已在進行中"))
    return {"job_id": job_id}


@router.post("/index/cancel")
def api_index_cancel():
    job = jobs.get_latest(JOB_KIND)
    if not job or job["state"] not in ("queued", "running"):
        raise HTTPException(409, tr("沒有進行中的 NudeNet 索引"))
    jobs.cancel(int(job["id"]))
    return {"ok": True}


@router.post("/unload")
def api_unload():
    nudenet.unload()
    return {"ok": True}


@router.get("/persons/{scope}/{ref_id}")
def api_person(scope: str, ref_id: int):
    if scope not in SCOPES:
        raise HTTPException(400, f"scope must be one of: {', '.join(SCOPES)}")
    out = person_verdict(scope, ref_id)
    if out is None:
        raise HTTPException(404, tr("這個人還沒跑 NudeNet"))
    return out
