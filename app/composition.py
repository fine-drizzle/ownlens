"""Composition search: multi-reference ranking that prioritizes candidates close
on every selected dimension, pushing weaker matches down rather than excluding them.

The user supplies a reference for each desired dimension (e.g. A's scene, B's
clothing, D's pose), optionally selecting a specific subject/face inside that
reference. Any dimension may be omitted; selected dimensions only affect ranking
with no similarity cutoff.

Ranking (per candidate):
  1. Lowest percentile across primary conditions, higher is better (weakest link first)
  2. Equal-weight RRF across all primary conditions
  3. RRF across secondary preferences
  4. Stable media/frame ID tie-breaker
When all conditions are secondary, sort by equal-weight RRF alone.

Percentile = (N - mid_rank + 1) / N, computed over **all comparable** candidates
on each axis without truncating to the top 100. Candidates lacking comparable
evidence are marked `unknown` with percentile 0 and an explicit state —
unindexed is never conflated with dissimilar.

Subject binding: clothing, pose, and exposure must come from the **same person**
(pose instance), and a face preference must uniquely link to that person (face
center inside the person box, 1-to-1). In "any person" mode each dimension picks
the best subject in the media independently. Videos score all conditions on the
same sampled frame, then rank each video by its best frame's full sort key —
never mixing scene from one frame with clothing from another.

Read-only over existing indexes: search requests never launch inference or
decode video. Does not alter the existing neighborhood API; subject-level
evidence lives in search.py / pose.py / face.py (`*_instance_scores`, `face_scores`).
"""
import hashlib
import json
import math

import numpy as np

from . import axes as axis_registry, db, models, search, search_context, util
from .i18n import tr

AXES = axis_registry.composition_axes()
# Three axes targeting a specific person (pose instance), plus one targeting a face.
SUBJECT_AXES = axis_registry.composition_axes(role="subject")
FACE_AXES = axis_registry.composition_axes(role="face")
# Whole-media axes (not per-person): overall appearance and background scene.
MEDIA_AXES = axis_registry.composition_axes(role="media")
PRIORITIES = ("primary", "secondary")
BINDINGS = ("same", "any")
REFERENCE_KINDS = ("image", "frame")
DEFAULT_LIMIT = 60
MAX_LIMIT = 200
MAX_CONDITIONS = len(AXES)
RRF_K = search._RRF_K

# Candidate subject scope strings, matching regions.SCOPE_* / pose.SCOPE_*.
SCOPE_IMAGE_PERSON = "pose_instance"
SCOPE_FRAME_PERSON = "video_pose_instance"
# Face-side kind strings (matching face.py).
FACE_IMAGE, FACE_FRAME = "image", "frame"

AXIS_NOUN = axis_registry.axis_nouns()
UNKNOWN_FRAMES = "frames_unindexed"     # no video-frame vectors exist for this axis yet
UNKNOWN_NO_EVIDENCE = "no_evidence"     # inspected, but nothing comparable could be measured


class CompositionError(ValueError):
    """Request cannot execute as given (missing reference, missing feature,
    subject mismatch, stale version, ...). Carries `code` and `axis` for the UI."""

    def __init__(self, code: str, message: str, axis: str | None = None):
        super().__init__(message)
        self.code = code
        self.axis = axis

    def detail(self) -> dict:
        return {"code": self.code, "message": str(self), "axis": self.axis}


# ---------- References ----------

def _media_key(ref: dict) -> tuple:
    return (search._image_cand(ref["image_id"]) if ref["kind"] == "image"
            else search._frame_cand(ref["video_id"], ref["ts"]))


def normalize_reference(raw: dict, axis: str | None = None) -> dict:
    """Normalize user-supplied reference to {kind, image_id | video_id+ts,
    subject_id?, face_id?, version?}. Raises CompositionError if missing."""
    if not isinstance(raw, dict):
        raise CompositionError("reference_invalid", tr("參考格式不正確。"), axis)
    kind = raw.get("kind")
    if kind not in REFERENCE_KINDS:
        raise CompositionError("reference_invalid",
                               tr("參考的 kind 必須是 image 或 frame。"), axis)
    out: dict = {"kind": kind}
    try:
        if kind == "image":
            out["image_id"] = int(raw["image_id"])
        else:
            out["video_id"] = int(raw["video_id"])
            out["ts"] = float(raw["ts"])
    except (KeyError, TypeError, ValueError):
        raise CompositionError("reference_invalid", tr("參考缺少媒體 ID。"), axis)
    if kind == "image":
        rows = db.query("SELECT 1 FROM images WHERE id=? AND missing=0",
                        (out["image_id"],))
        if not rows:
            raise CompositionError("reference_missing",
                                   tr("參考照片不存在或已失蹤。"), axis)
    else:
        if not math.isfinite(out["ts"]) or out["ts"] < 0:
            raise CompositionError("reference_invalid", tr("影片時間位置無效。"), axis)
        if not search._frame_exists(out["video_id"], out["ts"]):
            raise CompositionError("reference_missing",
                                   tr("這支影片在這個時間點沒有取樣幀(可能已重新抽樣)。"), axis)
    for field in ("subject_id", "face_id"):
        value = raw.get(field)
        if value is not None:
            try:
                out[field] = int(value)
            except (TypeError, ValueError):
                raise CompositionError("reference_invalid", tr("{field} 必須是整數。", field=field), axis)
    version = raw.get("version")
    if version is not None:
        out["version"] = str(version)
    return out


def _subject_rows(ref: dict) -> list:
    if ref["kind"] == "image":
        return db.query(
            "SELECT id, person_idx, bbox, quality2d FROM pose_instances "
            "WHERE image_id=? ORDER BY person_idx", (ref["image_id"],))
    return db.query(
        "SELECT id, person_idx, bbox, quality2d FROM video_pose_instances "
        "WHERE video_id=? AND ts=? ORDER BY person_idx", (ref["video_id"], ref["ts"]))


def _face_rows(ref: dict) -> list:
    if ref["kind"] == "image":
        return db.query(
            "SELECT f.id, f.face_idx, f.bbox, f.person_id, p.name person_name "
            "FROM faces f LEFT JOIN persons p ON p.id = f.person_id "
            "WHERE f.image_id=? ORDER BY f.face_idx", (ref["image_id"],))
    return db.query(
        "SELECT f.id, f.face_idx, f.bbox, f.person_id, p.name person_name "
        "FROM video_faces f LEFT JOIN persons p ON p.id = f.person_id "
        "WHERE f.video_id=? AND f.ts=? ORDER BY f.face_idx", (ref["video_id"], ref["ts"]))


def _bbox(raw) -> list[float] | None:
    if not raw:
        return None
    try:
        box = json.loads(raw) if isinstance(raw, str) else list(raw)
    except (TypeError, ValueError):
        return None
    if not (isinstance(box, list) and len(box) == 4):
        return None
    try:
        return [float(v) for v in box]
    except (TypeError, ValueError):
        return None


def _link_faces(faces: list[tuple[int, list | None]],
                subjects: list[tuple[int, list | None]]) -> dict[int, int]:
    """Conservative face <-> subject linking within one media item: {face_id: subject_id}.

    Accepts only **mutually unique** pairs where the face center falls inside the
    person bbox; overlapping boxes or multiple faces in one box stay unlinked.
    """
    inside: dict[int, list[int]] = {}
    for face_id, fbox in faces:
        if fbox is None:
            continue
        cx, cy = (fbox[0] + fbox[2]) / 2.0, (fbox[1] + fbox[3]) / 2.0
        for subject_id, sbox in subjects:
            if sbox is None:
                continue
            if sbox[0] <= cx <= sbox[2] and sbox[1] <= cy <= sbox[3]:
                inside.setdefault(face_id, []).append(subject_id)
    faces_in: dict[int, list[int]] = {}
    for face_id, owners in inside.items():
        for subject_id in owners:
            faces_in.setdefault(subject_id, []).append(face_id)
    return {face_id: owners[0] for face_id, owners in inside.items()
            if len(owners) == 1 and len(faces_in[owners[0]]) == 1}


def _subject_axes(ref: dict, subject_rows: list) -> dict[int, dict[str, bool]]:
    """Whether each subject has usable features for clothing, pose, and exposure."""
    from . import pose, regions, visual_model
    scope = SCOPE_IMAGE_PERSON if ref["kind"] == "image" else SCOPE_FRAME_PERSON
    ids = [int(r["id"]) for r in subject_rows]
    out = {i: {"clothing": False, "pose": False, "exposure": False} for i in ids}
    if not ids:
        return out
    dino = visual_model.active_key() is not None
    cloth_recipe, _ = regions.effective_recipe(regions.AXIS_CLOTHING, True, True)
    cloth_spaces = (regions.CLOTH_SAM2_SPACES if cloth_recipe == regions.RECIPE_SAM2
                    else regions.CLOTH_SPACES)
    cover = regions.cover_spec(
        regions.effective_recipe(regions.AXIS_EXPOSURE, True, True)[0])
    min_q = float(pose.strictness_params(None)["min_quality"])
    for r in subject_rows:
        out[int(r["id"])]["pose"] = float(r["quality2d"]) >= min_q
    rows = db.query(
        f"SELECT ref_id, space, vector FROM region_embeddings WHERE scope=? "
        f"AND ref_id IN ({','.join('?' * len(ids))})", (scope, *ids))
    for r in rows:
        space, subject_id = r["space"], int(r["ref_id"])
        if space in cloth_spaces and dino:
            out[subject_id]["clothing"] = True
        elif space == cover["space"]:
            vec = np.frombuffer(r["vector"], dtype=np.float32)
            parts = len(cover["parts"])
            if vec.shape[0] == cover["dim"] and float(vec[parts:].max()) >= 0.5:
                out[subject_id]["exposure"] = True
    return out


def _scene_available(ref: dict) -> tuple[bool, str | None]:
    from . import regions, visual_model
    key = visual_model.active_key()
    if key is None:
        return False, tr("DINOv2 關閉,場景軸無法使用。")
    # Composition ranks photos and frames together; resolve like that query.
    space = regions.scene_space(regions.effective_recipe(regions.AXIS_SCENE, True, True)[0])
    if ref["kind"] == "image":
        vec = regions.get_vector(regions.SCOPE_IMAGE, ref["image_id"], space, key)
        if vec is None:
            info = regions.reach(regions.SPACE_WORDING[space]["axis"],
                                 len(search.region_matrix(space, key)[0]))
            return False, search._no_vector_note(space, ref["image_id"], info)
    else:
        vec = regions.get_frame_vector(ref["video_id"], ref["ts"], space, key)
        if vec is None:
            return False, tr("這一幀沒有場景向量(還沒補跑,或畫面幾乎被人物填滿)。")
    return True, None


def _overall_available(ref: dict) -> tuple[bool, str | None]:
    """The overall axis always has at least a CLIP row (written by image indexing
    and the sampler); `search._overall_space` decides DINO availability at query time."""
    primary = models.primary_model()
    if ref["kind"] == "image":
        ok = db.query("SELECT 1 FROM embeddings WHERE image_id=? AND model=?",
                      (ref["image_id"], primary))
        return (True, None) if ok else (False, tr("這張圖還沒有整體向量(尚未索引)。"))
    ok = db.query("SELECT 1 FROM video_frames WHERE video_id=? AND ts=? AND model=?",
                  (ref["video_id"], ref["ts"], primary))
    return (True, None) if ok else (False, tr("這一幀沒有整體向量(尚未索引)。"))


def version_of(ref: dict, subject_ids: list[int], face_ids: list[int]) -> str:
    """Source version token for a reference, covering file mtime, current
    subject/face ID lists, and active models. Any change (reindex, subject
    rebuild, model swap) invalidates stale references instead of silently rebinding."""
    from . import face, pose, visual_model
    if ref["kind"] == "image":
        rows = db.query("SELECT mtime FROM images WHERE id=?", (ref["image_id"],))
        ident = ["image", ref["image_id"]]
    else:
        rows = db.query("SELECT mtime FROM videos WHERE id=?", (ref["video_id"],))
        ident = ["frame", ref["video_id"], ref["ts"]]
    mtime = rows[0]["mtime"] if rows else None
    payload = json.dumps([ident, mtime, sorted(subject_ids), sorted(face_ids),
                          visual_model.active_key(), models.primary_model(),
                          pose.config().get("model_variant"), face.MODEL_KEY],
                         sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def resolve(raw: dict) -> dict:
    """`POST /api/composition/resolve`: normalize media identity, optional
    subject/face candidates, per-axis availability, and source version.
    Multi-person references require explicit selection; single usable subjects
    auto-select (`default_subject_id` / `default_face_id`)."""
    from . import face as face_mod
    ref = normalize_reference(raw)
    subject_rows = _subject_rows(ref)
    face_rows = _face_rows(ref)
    subject_axes = _subject_axes(ref, subject_rows)
    links = _link_faces([(int(r["id"]), _bbox(r["bbox"])) for r in face_rows],
                        [(int(r["id"]), _bbox(r["bbox"])) for r in subject_rows])
    linked_subject = {s: f for f, s in links.items()}
    subjects = [{
        "subject_id": int(r["id"]), "person_idx": int(r["person_idx"]),
        "bbox": _bbox(r["bbox"]), "quality": round(float(r["quality2d"]), 4),
        "face_id": linked_subject.get(int(r["id"])),
        "axes": subject_axes[int(r["id"])],
    } for r in subject_rows]
    face_on = face_mod.is_enabled()
    faces = [{
        "face_id": int(r["id"]), "face_idx": int(r["face_idx"]),
        "bbox": _bbox(r["bbox"]), "person_id": r["person_id"],
        "person_name": r["person_name"], "subject_id": links.get(int(r["id"])),
    } for r in face_rows]

    scene_ok, scene_reason = _scene_available(ref)
    overall_ok, overall_reason = _overall_available(ref)
    axes = {"overall": {"available": overall_ok, "reason": overall_reason},
            "scene": {"available": scene_ok, "reason": scene_reason}}
    for axis in SUBJECT_AXES:
        usable = [s["subject_id"] for s in subjects if s["axes"][axis]]
        if usable:
            axes[axis] = {"available": True, "reason": None, "subjects": usable}
        else:
            axes[axis] = {"available": False, "subjects": [],
                          "reason": _subject_axis_reason(axis, ref, subjects)}
    if not face_on:
        axes["person"] = {"available": False, "faces": [],
                          "reason": tr("人臉辨識未啟用,人物軸無法使用。")}
    elif faces:
        axes["person"] = {"available": True, "reason": None,
                          "faces": [f["face_id"] for f in faces]}
    else:
        axes["person"] = {"available": False, "faces": [],
                          "reason": (tr("這張圖沒有已索引的人臉。") if ref["kind"] == "image"
                                     else tr("這一幀沒有已索引的人臉。"))}

    out = dict(ref)
    out.pop("version", None)
    out.update(_media_fields(ref))
    out["version"] = version_of(ref, [s["subject_id"] for s in subjects],
                                [f["face_id"] for f in faces])
    out["subjects"] = subjects
    out["faces"] = faces
    out["axes"] = axes
    # Auto-select only when unambiguous; require explicit user choice when multiple exist.
    usable_any = [s["subject_id"] for s in subjects if any(s["axes"].values())]
    out["default_subject_id"] = usable_any[0] if len(usable_any) == 1 else None
    out["default_face_id"] = faces[0]["face_id"] if face_on and len(faces) == 1 else None
    return out


def _subject_axis_reason(axis: str, ref: dict, subjects: list[dict]) -> str:
    from . import visual_model
    is_image = ref["kind"] == "image"
    if not subjects:
        noun = tr(AXIS_NOUN[axis])
        if is_image:
            return tr("這張圖沒有偵測到人物,無法當作{noun}參考。", noun=noun)
        return tr("這一幀沒有偵測到人物,無法當作{noun}參考。", noun=noun)
    if axis == "clothing":
        if visual_model.active_key() is None:
            return tr("DINOv2 關閉,衣著軸無法使用。")
        from . import regions
        scope = SCOPE_IMAGE_PERSON if is_image else SCOPE_FRAME_PERSON
        subject_ids = ([int(s["subject_id"]) for s in subjects if s.get("subject_id") is not None]
                       or [int(r["id"]) for r in _subject_rows(ref)])
        recipe, _ = regions.effective_recipe(regions.AXIS_CLOTHING, True, True)
        if search._all_exposed_in_nudenet(scope, subject_ids):
            return search._no_clothing_crop_reason(
                scope, subject_ids, recipe, frame=not is_image)
        if is_image:
            return tr("這張圖的人物沒有可用的衣著裁切(背影、太小,或衣著軸還沒建到這裡)。")
        return tr("這一幀的人物沒有可用的衣著裁切(背影、太小,或衣著軸還沒建到這裡)。")
    if axis == "pose":
        if is_image:
            return tr("這張圖的人物姿態信心太低,無法當作姿勢參考。")
        return tr("這一幀的人物姿態信心太低,無法當作姿勢參考。")
    if is_image:
        return tr("這張圖的人物量不到可用的身體區域(穿著程度軸還沒建到這裡,或只拍到頭部)。")
    return tr("這一幀的人物量不到可用的身體區域(穿著程度軸還沒建到這裡,或只拍到頭部)。")


def _media_fields(ref: dict) -> dict:
    if ref["kind"] == "image":
        row = db.query("SELECT path, width, height, taken_at, rating FROM images WHERE id=?",
                       (ref["image_id"],))[0]
        return {"path": row["path"],
                "name": util.basename(row["path"]),
                "width": row["width"], "height": row["height"],
                "taken_at": row["taken_at"], "rating": row["rating"]}
    row = db.query("SELECT path, duration, play_status, vcodec, acodec, width, height "
                   "FROM videos WHERE id=?", (ref["video_id"],))[0]
    return {"name": util.basename(row["path"]),
            "duration": row["duration"], "play_status": row["play_status"],
            "vcodec": row["vcodec"], "acodec": row["acodec"],
            "width": row["width"], "height": row["height"]}


# ---------- Conditions ----------

class _Condition:
    __slots__ = ("axis", "priority", "ref", "subject_id", "face_id", "scope",
                 "face_kind", "warning", "notes", "meta", "frames", "mode", "weight")

    def __init__(self, axis: str, priority: str, ref: dict):
        self.axis = axis
        self.priority = priority
        self.ref = ref
        self.subject_id: int | None = None
        self.face_id: int | None = None
        self.scope = SCOPE_IMAGE_PERSON if ref["kind"] == "image" else SCOPE_FRAME_PERSON
        self.face_kind = FACE_IMAGE if ref["kind"] == "image" else FACE_FRAME
        self.warning: str | None = None
        self.notes: list[str] = []
        self.meta: dict = {}
        self.frames = False
        self.mode = "similar"
        self.weight = 1.0

    def public(self, candidates: int) -> dict:
        ref = {k: v for k, v in self.ref.items() if k not in ("subject_id", "face_id")}
        out = {"axis": self.axis, "priority": self.priority, "mode": self.mode, "weight": self.weight, "reference": ref,
               "candidates": candidates, "frames": self.frames,
               "warning": self.warning, "notes": list(self.notes), "meta": self.meta}
        if self.axis in SUBJECT_AXES:
            out["subject_id"] = self.subject_id
        if self.axis in FACE_AXES:
            out["face_id"] = self.face_id
        return out


def _parse_conditions(raw: list) -> list[_Condition]:
    if not isinstance(raw, list) or not raw:
        raise CompositionError("conditions_empty", tr("至少要有一個條件。"))
    if len(raw) > MAX_CONDITIONS:
        raise CompositionError("conditions_too_many",
                               tr("最多 {n} 個條件(每軸一項)。", n=MAX_CONDITIONS))
    seen: set[str] = set()
    out: list[_Condition] = []
    for item in raw:
        if not isinstance(item, dict):
            raise CompositionError("condition_invalid", tr("條件格式不正確。"))
        axis = item.get("axis")
        if axis not in AXES:
            raise CompositionError("axis_invalid",
                                   tr("axis 必須是 {axes} 之一。", axes=tr("、").join(AXES)), axis)
        if axis in seen:
            raise CompositionError("axis_duplicate",
                                   tr("{noun}只能有一個參考。", noun=tr(AXIS_NOUN[axis])), axis)
        seen.add(axis)
        priority = item.get("priority") or "primary"
        if priority not in PRIORITIES:
            raise CompositionError("priority_invalid",
                                   tr("priority 必須是 primary 或 secondary。"), axis)
        ref = normalize_reference(item.get("reference"), axis)
        condition = _Condition(axis, priority, ref)
        condition.mode = item.get("mode", "similar")
        weight = item.get("weight", 1.0)
        if condition.mode not in ("similar", "lock", "differ"):
            raise CompositionError("mode_invalid", "mode must be similar, lock or differ", axis)
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 < weight <= 5:
            raise CompositionError("weight_invalid", "weight must be > 0 and <= 5", axis)
        condition.weight = float(weight)
        out.append(condition)
    return out


def _bind_condition(cond: _Condition) -> None:
    """Resolve which subject/face this condition uses and validate ownership,
    feature availability, and version freshness. Raises CompositionError rather than guessing."""
    from . import face as face_mod
    ref, axis = cond.ref, cond.axis
    subject_rows = _subject_rows(ref)
    face_rows = _face_rows(ref)
    if "version" in ref:
        current = version_of(ref, [int(r["id"]) for r in subject_rows],
                             [int(r["id"]) for r in face_rows])
        if ref["version"] != current:
            raise CompositionError(
                "reference_stale",
                tr("參考來源已變更(重新索引、人物重建或模型更換),請重新選取這一槽。"), axis)
    if axis in MEDIA_AXES:
        ok, reason = (_scene_available if axis == "scene" else _overall_available)(ref)
        if not ok:
            raise CompositionError("reference_unusable", reason, axis)
        return
    if axis in SUBJECT_AXES:
        usable = {sid: flags for sid, flags in _subject_axes(ref, subject_rows).items()
                  if flags[axis]}
        subject_id = ref.get("subject_id")
        if subject_id is not None:
            if subject_id not in {int(r["id"]) for r in subject_rows}:
                raise CompositionError("subject_mismatch",
                                       tr("指定的人物不屬於這個參考(可能已重新偵測)。"), axis)
            if subject_id not in usable:
                raise CompositionError(
                    "reference_unusable",
                    tr("這個人物在{noun}上沒有可用的特徵,請更換或移除這一槽。",
                       noun=tr(AXIS_NOUN[axis])), axis)
        elif len(usable) == 1:
            subject_id = next(iter(usable))
        elif not usable:
            raise CompositionError("reference_unusable",
                                   _subject_axis_reason(axis, ref, [
                                       {"axes": {axis: False}} for _ in subject_rows]),
                                   axis)
        else:
            raise CompositionError("subject_required",
                                   tr("參考裡有 {n} 個人物可用,請指定要用哪一位的{noun}。",
                                      n=len(usable), noun=tr(AXIS_NOUN[axis])), axis)
        cond.subject_id = int(subject_id)
        return
    # person
    if not face_mod.is_enabled():
        raise CompositionError("reference_unusable",
                               tr("人臉辨識未啟用,人物軸無法使用。"), axis)
    face_ids = [int(r["id"]) for r in face_rows]
    face_id = ref.get("face_id")
    if face_id is not None:
        if face_id not in face_ids:
            raise CompositionError("subject_mismatch",
                                   tr("指定的人臉不屬於這個參考(可能已重新索引)。"), axis)
    elif len(face_ids) == 1:
        face_id = face_ids[0]
    elif not face_ids:
        raise CompositionError("reference_unusable",
                               tr("這個參考沒有已索引的人臉,無法當作人物參考。"), axis)
    else:
        raise CompositionError("subject_required",
                               tr("參考裡有 {n} 張臉,請指定要用哪一張。", n=len(face_ids)), axis)
    cond.face_id = int(face_id)


# ---------- Evidence ----------

class _Evidence:
    """Evidence for one axis: raw scores per candidate unit, unit-to-media map,
    and ranking metadata.

    Units depend on the axis: media itself for scene/overall; (scope, instance_id)
    for clothing/pose/exposure; (kind, face_id) for person. Ranks and percentiles
    are computed at unit level so toggling same-person vs any-person never alters
    single-axis rankings.
    """
    __slots__ = ("scores", "owner", "rank", "pct", "by_media")

    def __init__(self):
        self.scores: dict[tuple, float] = {}
        self.owner: dict[tuple, tuple] = {}
        self.rank: dict[tuple, float] = {}
        self.pct: dict[tuple, float] = {}
        self.by_media: dict[tuple, list[tuple]] = {}

    def finish(self, exclude_media: set[tuple]) -> None:
        """Exclude reference media, then rank **all** comparable units using
        mid-ranks for ties: percentile = (N - mid_rank + 1) / N (1-based)."""
        for unit in [u for u, m in self.owner.items() if m in exclude_media]:
            self.scores.pop(unit, None)
            self.owner.pop(unit, None)
        order = sorted(self.scores, key=lambda u: -self.scores[u])
        n = len(order)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and self.scores[order[j + 1]] == self.scores[order[i]]:
                j += 1
            mid = (i + 1 + j + 1) / 2.0
            pct = (n - mid + 1.0) / n
            for k in range(i, j + 1):
                self.rank[order[k]] = mid
                self.pct[order[k]] = pct
            i = j + 1
        for unit, media in self.owner.items():
            self.by_media.setdefault(media, []).append(unit)


def _score_condition(cond: _Condition, include_images: bool, include_frames: bool,
                     frame_axes: tuple[str, ...]) -> _Evidence:
    from . import face as face_mod, pose, regions
    ev = _Evidence()
    axis, ref = cond.axis, cond.ref
    cond.frames = axis in frame_axes or axis == "person"
    if axis in MEDIA_AXES:
        if axis == "overall" and ref["kind"] == "image":
            scores, warning, meta = search._axis_overall(
                ref["image_id"], include_images, include_frames)
        elif axis == "overall":
            scores, warning, meta = search._axis_overall_frame(
                ref["video_id"], ref["ts"], include_images, include_frames)
        elif ref["kind"] == "image":
            scores, warning, meta = search._scene_region(
                ref["image_id"], include_images, include_frames)
        else:
            scores, warning, meta = search._scene_region(
                None, include_images, include_frames,
                frame=(ref["video_id"], ref["ts"]))
        for media, score in scores.items():
            ev.scores[media] = score
            ev.owner[media] = media
    elif axis == "clothing":
        scores, warning, meta = search.clothing_instance_scores(
            cond.scope, cond.subject_id, include_images, include_frames)
        _attach_instances(ev, scores)
    elif axis == "exposure":
        scores, warning, meta = search.exposure_instance_scores(
            cond.scope, cond.subject_id, include_images, include_frames)
        _attach_instances(ev, scores)
    elif axis == "pose":
        scores, warning = pose.instance_similarity_scores(
            cond.subject_id, cond.scope, None, include_images, include_frames)
        meta = {"space": pose.POSE_SPACE, "strictness": pose.DEFAULT_STRICTNESS}
        _attach_instances(ev, scores)
    else:
        vector = face_mod.face_vector(cond.face_id, cond.face_kind)
        meta = {"space": "face"}
        warning = None
        if vector is None:
            warning = tr("找不到這張臉的向量(可能已重新索引)。")
        else:
            owners = _face_owner_map()
            for kind, on in ((FACE_IMAGE, include_images), (FACE_FRAME, include_frames)):
                if not on:
                    continue
                exclude = cond.face_id if kind == cond.face_kind else None
                for face_id, score in face_mod.face_scores([vector], kind, exclude).items():
                    media = owners.get((kind, face_id))
                    if media is None:
                        continue
                    ev.scores[(kind, face_id)] = score
                    ev.owner[(kind, face_id)] = media
    cond.warning = warning
    cond.meta = {k: v for k, v in meta.items() if k != "notes"}
    cond.notes = list(meta.get("notes") or ())
    if meta.get("reach_note") and meta.get("reach") != "unbuilt":
        cond.notes.append(meta["reach_note"])
    if include_frames and not cond.frames:
        cond.notes.append(tr("{noun}軸還沒有影片幀的向量:影片在這一項是未知,不是不像。",
                             noun=tr(AXIS_NOUN[axis])))
    return ev


def _attach_instances(ev: _Evidence, scores: dict[tuple[str, int], float]) -> None:
    image_of = search._instance_image_map()
    frame_of = search._video_instance_frame_map()
    for (scope, instance_id), score in scores.items():
        if scope == SCOPE_IMAGE_PERSON:
            image_id = image_of.get(instance_id)
            media = search._image_cand(image_id) if image_id is not None else None
        else:
            frame = frame_of.get(instance_id)
            media = search._frame_cand(*frame) if frame is not None else None
        if media is None:
            continue
        ev.scores[(scope, instance_id)] = score
        ev.owner[(scope, instance_id)] = media


def _face_owner_map() -> dict[tuple[str, int], tuple]:
    """(kind, face_id) -> media key for live (non-missing) media only."""
    out: dict[tuple[str, int], tuple] = {}
    for r in db.query("SELECT f.id, f.image_id FROM faces f "
                      "JOIN images i ON i.id = f.image_id WHERE i.missing = 0"):
        out[(FACE_IMAGE, int(r["id"]))] = search._image_cand(r["image_id"])
    for r in db.query("SELECT f.id, f.video_id, f.ts FROM video_faces f "
                      "JOIN videos v ON v.id = f.video_id WHERE v.missing = 0"):
        out[(FACE_FRAME, int(r["id"]))] = search._frame_cand(r["video_id"], r["ts"])
    return out


def _links_for(media_keys: set[tuple]) -> dict[tuple, dict[int, int]]:
    """Face <-> subject links for candidate media: {media: {face_id: subject_id}}.
    Computed only when needed (same-person binding with a person condition) and
    only for media inside the candidate pool."""
    images = sorted(m[1] for m in media_keys if m[0] == search.CAND_IMAGE)
    frames = sorted((m[1], m[2]) for m in media_keys if m[0] == search.CAND_VIDEO)
    faces: dict[tuple, list] = {}
    subjects: dict[tuple, list] = {}
    if images:
        ph = ",".join("?" * len(images))
        for r in db.query(f"SELECT id, image_id, bbox FROM faces WHERE image_id IN ({ph})",
                          tuple(images)):
            faces.setdefault(search._image_cand(r["image_id"]), []).append(
                (int(r["id"]), _bbox(r["bbox"])))
        for r in db.query(f"SELECT id, image_id, bbox FROM pose_instances "
                          f"WHERE image_id IN ({ph})", tuple(images)):
            subjects.setdefault(search._image_cand(r["image_id"]), []).append(
                (int(r["id"]), _bbox(r["bbox"])))
    if frames:
        vids = sorted({v for v, _ in frames})
        ph = ",".join("?" * len(vids))
        wanted = set(frames)
        for r in db.query(f"SELECT id, video_id, ts, bbox FROM video_faces "
                          f"WHERE video_id IN ({ph})", tuple(vids)):
            key = (int(r["video_id"]), float(r["ts"]))
            if key in wanted:
                faces.setdefault(search._frame_cand(*key), []).append(
                    (int(r["id"]), _bbox(r["bbox"])))
        for r in db.query(f"SELECT id, video_id, ts, bbox FROM video_pose_instances "
                          f"WHERE video_id IN ({ph})", tuple(vids)):
            key = (int(r["video_id"]), float(r["ts"]))
            if key in wanted:
                subjects.setdefault(search._frame_cand(*key), []).append(
                    (int(r["id"]), _bbox(r["bbox"])))
    return {media: _link_faces(faces.get(media, []), subjects.get(media, []))
            for media in media_keys}


# ---------- Ranking ----------

class _Ranked:
    """Scores and sort key for one media item (or one subject in same-person mode)."""
    __slots__ = ("media", "axes", "key", "tie", "matched", "soft")

    def __init__(self, media: tuple):
        self.media = media
        self.soft = False           # text match from library filter is only "possibly related"
        self.axes: dict[str, dict] = {}
        self.key: tuple = ()
        self.tie: tuple = ()
        self.matched: dict = {}


def _axis_entry(ev: _Evidence, unit: tuple | None, cond: _Condition,
                is_frame: bool) -> dict:
    """Card annotation for one axis. Subject/face axes include the matched
    subject_id or face_id (identical across axes in same-person mode; may differ
    per axis in any-person mode)."""
    if unit is None or unit not in ev.pct:
        reason = (UNKNOWN_FRAMES if (is_frame and not cond.frames) else UNKNOWN_NO_EVIDENCE)
        entry = {"state": "unknown", "reason": reason, "percentile": 0.0,
                 "score": None, "rank": None}
    else:
        entry = {"state": "ok", "reason": None, "percentile": round(ev.pct[unit], 6),
                 "score": round(ev.scores[unit], 4), "rank": ev.rank[unit]}
    if cond.mode != "similar" or cond.weight != 1.0:
        entry.update(mode=cond.mode, weight=cond.weight)
    if cond.axis in SUBJECT_AXES:
        entry["subject_id"] = unit[1] if entry["state"] == "ok" else None
    elif cond.axis in FACE_AXES:
        entry["face_id"] = unit[1] if entry["state"] == "ok" else None
    return entry


def _sort_key(axes: dict[str, dict], primary: list[str], secondary: list[str]) -> tuple:
    """(weakest primary percentile, primary RRF, secondary RRF), or (secondary RRF,)
    when all conditions are secondary. Uses RRF k=60 with zero contribution for
    missing axes (no weight redistribution), matching search._rrf_fuse."""
    def rrf(names: list[str]) -> float:
        if not names:
            return 0.0
        routes = [
            (a, axes[a].get("weight", 1.0),
             {0: axes[a]["rank"]} if axes[a]["rank"] is not None else {})
            for a in names
        ]
        fused = util.rrf_fuse(routes, (0,), k=RRF_K, renormalize=False)
        return fused[0][0] if 0 in fused else 0.0

    if primary:
        weakest = min(axes[a]["percentile"] for a in primary)
        return (weakest, rrf(primary), rrf(secondary))
    return (rrf(secondary),)


def _tie(media: tuple) -> tuple:
    return ((0, media[1]) if media[0] == search.CAND_IMAGE
            else (1, media[1], media[2]))


def _compose_media(media: tuple, conds: list[_Condition], evidence: dict[str, _Evidence],
                   binding: str, links: dict[int, int] | None,
                   primary: list[str], secondary: list[str]) -> _Ranked:
    is_frame = media[0] == search.CAND_VIDEO
    out = _Ranked(media)
    out.tie = _tie(media)
    if binding == "any" or not any(c.axis not in MEDIA_AXES for c in conds):
        # Independently pick each dimension's best unit within this media item.
        for cond in conds:
            ev = evidence[cond.axis]
            units = ev.by_media.get(media, [])
            unit = max(units, key=lambda u: ev.pct[u]) if units else None
            out.axes[cond.axis] = _axis_entry(ev, unit, cond, is_frame)
        out.key = _sort_key(out.axes, primary, secondary)
        return out

    # Same-person mode: score all conditions per person and pick the best person for this media.
    # Candidate persons are pose instances with any subject-axis evidence plus unlinked faces
    # (face-only candidates have unknown values on other subject axes).
    links = links or {}
    face_of_subject = {s: f for f, s in links.items()}
    subjects: dict[tuple, dict] = {}
    for cond in conds:
        ev = evidence[cond.axis]
        for unit in ev.by_media.get(media, []):
            if cond.axis in SUBJECT_AXES:
                subjects.setdefault(("subject", unit[1]), {})
            elif cond.axis in FACE_AXES:
                linked = links.get(unit[1])
                if linked is not None:
                    subjects.setdefault(("subject", linked), {})
                else:
                    subjects.setdefault(("face", unit[1]), {})
    if not subjects:
        subjects[("none", 0)] = {}
    best: _Ranked | None = None
    for skind, sid in subjects:
        cand = _Ranked(media)
        cand.tie = out.tie
        for cond in conds:
            ev = evidence[cond.axis]
            if cond.axis in MEDIA_AXES:
                units = ev.by_media.get(media, [])
                unit = units[0] if units else None
            elif cond.axis in SUBJECT_AXES:
                unit = None
                if skind == "subject":
                    scope = SCOPE_FRAME_PERSON if is_frame else SCOPE_IMAGE_PERSON
                    unit = (scope, sid) if (scope, sid) in ev.pct else None
            else:
                face_id = (sid if skind == "face" else face_of_subject.get(sid)
                           if skind == "subject" else None)
                kind = FACE_FRAME if is_frame else FACE_IMAGE
                unit = (kind, face_id) if face_id is not None and (kind, face_id) in ev.pct else None
            cand.axes[cond.axis] = _axis_entry(ev, unit, cond, is_frame)
        cand.key = _sort_key(cand.axes, primary, secondary)
        if skind == "subject":
            cand.matched = {"subject_id": sid, "face_id": face_of_subject.get(sid)}
        elif skind == "face":
            cand.matched = {"subject_id": None, "face_id": sid}
        else:
            cand.matched = {"subject_id": None, "face_id": None}
        if best is None or cand.key > best.key or (
                cand.key == best.key and _subject_tie(cand.matched) < _subject_tie(best.matched)):
            best = cand
    return best


def _subject_tie(matched: dict) -> tuple:
    return (matched.get("subject_id") is None, matched.get("subject_id") or 0,
            matched.get("face_id") or 0)


# ---------- Search ----------

def _exposure_filter(filters: dict | None):
    """`filters` accepts only the five NudeNet keys; invalid values report axis=None."""
    if not filters:
        return None
    if not isinstance(filters, dict):
        raise CompositionError("filters_invalid", tr("filters 必須是物件。"))
    unknown = set(filters) - {"exposure", "breast", "genitalia", "buttocks", "nudity"}
    if unknown:
        raise CompositionError("filters_invalid", tr("不認得的篩選:{name}", name=sorted(unknown)[0]))
    from . import nudenet_index
    try:
        return nudenet_index.parse_filter(filters.get("exposure"), filters.get("breast"),
                                          filters.get("genitalia"), filters.get("buttocks"),
                                          filters.get("nudity"))
    except ValueError as exc:
        raise CompositionError("filters_invalid", str(exc))


@search_context.reuse_inputs()
def library_candidates(lanes: list[dict]) -> search.CandidateScope:
    """Candidates matched by library filters (tags, people, headcount, nudity,
    date, folder, text, ...). Each lane is a `search.search` parameter dict;
    lanes are unioned just like filename/OCR/semantic match scopes.

    Non-text lanes keep only hard matches (explore tails would loosen filters).
    Semantic text lanes split via `search.text_bands` (robust z-score): strong
    hits go into candidates and softer matches are ranked after them."""
    hard: set[tuple] = set()
    soft: set[tuple] = set()
    for kw in lanes:
        entries = search.search(**kw, entries_only=True)["entries"]
        if kw.get("q"):
            z_images, z_videos = search.text_match_z(
                kw.get("model") or models.primary_model(), kw["q"])
            lane_hard, lane_soft = search.text_bands(
                entries, z_images, z_videos, strict=kw.get("match_mode") == "strict")
            hard |= lane_hard
            soft |= lane_soft
        else:
            hard |= {(kind, int(eid)) for kind, eid, is_hard, _ in entries if is_hard}
    soft -= hard
    pick = lambda keys, kind: {i for k, i in keys if k == kind}
    return search.CandidateScope(pick(hard, "image"), pick(hard, "video"),
                                 pick(soft, "image"), pick(soft, "video"))


def search_composition(conditions: list, person_binding: str = "same",
                       media: str | None = "all", limit: int = DEFAULT_LIMIT,
                       filters: dict | None = None,
                       library: list[dict] | None = None,
                       exclude_reference_videos: bool = False) -> dict:
    """`POST /api/composition/search`. Optional `filters` applies NudeNet nudity
    filtering after scoring without changing percentiles or sort rules.

    Optional `library` restricts ranking to media matching current library filter
    lanes (see `library_candidates`); percentiles remain library-wide."""
    from . import video as video_mod
    if person_binding not in BINDINGS:
        raise CompositionError("binding_invalid", tr("person_binding 必須是 same 或 any。"))
    exposure = _exposure_filter(filters)
    try:
        include_images, include_frames = search._media_split(media)
    except ValueError as exc:
        raise CompositionError("media_invalid", str(exc))
    if not include_images and not include_frames:
        raise CompositionError("media_invalid", tr("影片索引未啟用,無法只搜尋影片。"))
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        raise CompositionError("limit_invalid", tr("limit 必須是整數。"))
    limit = max(1, min(MAX_LIMIT, limit))

    conds = _parse_conditions(conditions)
    for cond in conds:
        _bind_condition(cond)
    reference_media = {_media_key(c.ref) for c in conds}
    frame_axes = search.frame_capable_axes()
    evidence: dict[str, _Evidence] = {}
    for cond in conds:
        ev = _score_condition(cond, include_images, include_frames, frame_axes)
        if cond.mode == "differ":
            # Invert only known evidence; missing axes remain unknown/zero.
            ev.scores = {unit: -value for unit, value in ev.scores.items()}
        ev.finish(reference_media)
        evidence[cond.axis] = ev

    primary = [c.axis for c in conds if c.priority == "primary"]
    secondary = [c.axis for c in conds if c.priority == "secondary"]
    pool: set[tuple] = set()
    for ev in evidence.values():
        pool.update(ev.by_media)
    if exclude_reference_videos:
        reference_video_ids = {c.ref["video_id"] for c in conds if c.ref["kind"] == "frame"}
        pool = {m for m in pool if not (m[0] == search.CAND_VIDEO and m[1] in reference_video_ids)}
    if exposure is not None:
        # Filter after scoring and before sorting so percentiles remain library-wide.
        from . import nudenet_index
        allowed_images = nudenet_index.image_ids(exposure)
        allowed_frames = nudenet_index.frame_keys(exposure)
        pool = {m for m in pool
                if (m[0] == search.CAND_IMAGE and m[1] in allowed_images)
                or (m[0] == search.CAND_VIDEO and (m[1], m[2]) in allowed_frames)}
    soft_media: set[tuple] = set()
    if library:
        scope = library_candidates(library)
        lib_images = scope.images | scope.soft_images
        lib_videos = scope.videos | scope.soft_videos
        pool = {m for m in pool
                if (m[0] == search.CAND_IMAGE and m[1] in lib_images)
                or (m[0] == search.CAND_VIDEO and m[1] in lib_videos)}
        soft_media = {m for m in pool
                      if (m[0] == search.CAND_IMAGE and m[1] in scope.soft_images)
                      or (m[0] == search.CAND_VIDEO and m[1] in scope.soft_videos)}
    links = None
    if person_binding == "same" and any(c.axis in FACE_AXES for c in conds):
        links = _links_for(pool)
    ranked = [_compose_media(m, conds, evidence, person_binding,
                             links.get(m) if links else None, primary, secondary)
              for m in pool]
    # Lock is a visible percentile constraint, not a silently relaxed mode.
    locks = [c.axis for c in conds if c.mode == "lock"]
    ranked = [r for r in ranked if all(r.axes[a]["state"] == "ok" and r.axes[a]["percentile"] >= .8 for a in locks)]
    for r in ranked:
        r.soft = r.media in soft_media
    # Soft ("possibly related") text matches always sort after strong hits.
    ranked.sort(key=lambda r: (r.soft, tuple(-v for v in r.key), r.tie))

    # Videos: rank frames first, then collapse to one card per video positioned by its best frame.
    frames_by_video: dict[int, list[_Ranked]] = {}
    for r in ranked:
        if r.media[0] == search.CAND_VIDEO:
            frames_by_video.setdefault(r.media[1], []).append(r)
    segments = _video_segments(frames_by_video, video_mod)

    ordered: list[_Ranked] = []
    emitted: set[int] = set()
    for r in ranked:
        if r.media[0] == search.CAND_VIDEO:
            if r.media[1] in emitted:
                continue
            emitted.add(r.media[1])
        ordered.append(r)
    total = len(ordered)
    items = _cards(ordered[:limit], conds, segments, frames_by_video)
    for item in items:
        if item["type"] == "video":
            unknown_axes = [axis for axis, entry in item["axes"].items() if entry["state"] != "ok"]
            item["evidence"] = {
                "scope": "sampled_frame", "representative": "composition",
                "jump_ts": item["rep_ts"], "unknown_axes": unknown_axes,
                "person_binding": person_binding,
                # Library filters retain their own video-level semantics.
                "library_scope": "video_contains" if library else None,
                "all_filters_at_jump": not unknown_axes and not library,
                "low_confidence": item["low_confidence"],
            }

    evaluated_images = sum(1 for m in pool if m[0] == search.CAND_IMAGE)
    evaluated_frames = len(pool) - evaluated_images
    library_images = (db.query("SELECT COUNT(*) n FROM images WHERE missing=0")[0]["n"]
                      if include_images else 0)
    library_frames = (db.query(
        "SELECT COUNT(*) n FROM video_frames f JOIN videos v ON v.id=f.video_id "
        "WHERE v.missing=0 AND f.model=?", (models.primary_model(),))[0]["n"]
        if include_frames else 0)
    ref_images = sum(1 for m in reference_media if m[0] == search.CAND_IMAGE)
    ref_frames = len(reference_media) - ref_images
    notes: list[str] = []
    for cond in conds:
        notes.extend(f"{cond.axis}:{n}" for n in cond.notes)
    return {
        "status": "ok" if items else "no_candidates",
        "person_binding": person_binding,
        "media": (media or "all").lower(),
        "limit": limit,
        "total": total,
        "evaluated": {"images": evaluated_images, "frames": evaluated_frames,
                      "videos": len(frames_by_video)},
        "unevaluated": {"images": max(0, library_images - ref_images - evaluated_images),
                        "frames": max(0, library_frames - ref_frames - evaluated_frames)},
        "conditions": [c.public(len(evidence[c.axis].scores)) for c in conds],
        "filters": exposure.public() if exposure is not None else None,
        "items": items,
        "notes": notes,
    }


def _video_segments(frames_by_video: dict[int, list[_Ranked]], video_mod) -> dict[int, dict]:
    """Per-video segments using text search's `_merge_hits`, scored by
    composition rank rather than a single axis, with **no** sharpness swap —
    the representative frame is fixed by the full sort key."""
    if not frames_by_video:
        return {}
    vids, ts, scores = [], [], []
    position = 0
    for video_id, frames in frames_by_video.items():
        for r in frames:                      # frames are already ordered by sort key
            vids.append(video_id)
            ts.append(r.media[2])
            scores.append(1.0 / (1.0 + position))
            position += 1
    vids_a = np.array(vids, dtype=np.int64)
    ts_a = np.array(ts, dtype=np.float64)
    scores_a = np.array(scores, dtype=np.float64)
    vcfg = video_mod.config()
    merged = search._merge_hits(vids_a, ts_a, scores_a,
                                gap=float(vcfg["merge_gap_sec"]), top_k=len(vids),
                                min_score=0.0, sharpness=None,
                                vectors=search._frame_vectors(vids_a, ts_a),
                                dedup_cosine=float(vcfg["hit_dedup_cosine"]))
    return merged


def _cards(ordered: list[_Ranked], conds: list[_Condition], segments: dict[int, dict],
           frames_by_video: dict[int, list[_Ranked]]) -> list[dict]:
    image_ids = [r.media[1] for r in ordered if r.media[0] == search.CAND_IMAGE]
    rows = util.hydrate_image_meta(
        image_ids, "id, path, width, height, taken_at, rating", where="")
    video_ids = [r.media[1] for r in ordered if r.media[0] == search.CAND_VIDEO]
    vrows = util.hydrate_video_meta(
        video_ids, "id, path, duration, play_status, vcodec, acodec, width, height")
    primary = [c.axis for c in conds if c.priority == "primary"]
    items: list[dict] = []
    for r in ordered:
        weakest = None
        if primary:
            axis = min(primary, key=lambda a: r.axes[a]["percentile"])
            weakest = {"axis": axis, "percentile": r.axes[axis]["percentile"],
                       "state": r.axes[axis]["state"]}
        sort = ({"min_primary": round(r.key[0], 6), "rrf_primary": round(r.key[1], 6),
                 "rrf_secondary": round(r.key[2], 6)} if primary
                else {"min_primary": None, "rrf_primary": None,
                      "rrf_secondary": round(r.key[0], 6)})
        common = {"sort": sort, "weakest": weakest, "matched": r.matched, "axes": r.axes,
                  "low_confidence": r.soft}
        if r.media[0] == search.CAND_IMAGE:
            row = rows.get(r.media[1])
            if row is None:
                continue
            items.append(util.image_card(row, **common))
            continue
        row = vrows.get(r.media[1])
        if row is None:
            continue
        info = segments.get(r.media[1]) or {"segments": [], "frames": 0}
        items.append(util.video_card(
            row,
            rep_ts=r.media[2],
            segments=info["segments"],
            frames=len(frames_by_video.get(r.media[1], ())),
            **common,
        ))
    return items
