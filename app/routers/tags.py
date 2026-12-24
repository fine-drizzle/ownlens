"""Tag management, classifiers, review queue, suggestions, labeling, and frame-label routes."""

import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import auto_organize, classifiers, db, i18n, jobs, labels, util
from ._shared import (
    apply_exclusive_frames,
    apply_exclusive_images,
    validate_frame_label_target,
    validate_image_label_target,
)

router = APIRouter()

FRAME_LABEL_SOURCES = {"player", "detail", "batch", "group", "video_all"}


class TagIn(BaseModel):
    name: str
    group: str | None = None
    parent_id: int | None = None
    feature_space: str = "semantic"
    kind: str = "binary"
    prompt: str | None = None
    prompts: list[str] | None = None


@router.get("/api/tags")
def list_tags():
    return labels.list_tags_summary()


@router.get("/api/tags/quality")
def tags_quality(tag_id: int | None = None):
    return classifiers.tags_quality(tag_id)


@router.post("/api/tags")
def create_tag(body: TagIn):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "empty tag name")
    if body.feature_space != "semantic":
        raise HTTPException(400, "feature_space must be 'semantic'")
    if body.kind not in ("binary", "ordinal"):
        raise HTTPException(400, "kind must be 'binary' or 'ordinal'")
    group = (body.group or "").strip() or None
    cleaned_prompts = [s.strip() for s in (body.prompts or []) if s and s.strip()]
    prompts_json = (
        json.dumps(cleaned_prompts, ensure_ascii=False) if cleaned_prompts else None
    )
    try:
        tag_id = db.execute(
            "INSERT INTO tags(name, group_name, parent_id, feature_space, kind, prompt, "
            "prompts, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                name,
                group,
                body.parent_id,
                body.feature_space,
                body.kind,
                body.prompt,
                prompts_json,
                db.now(),
            ),
        )
    except Exception:
        raise HTTPException(409, "tag already exists at this level")
    auto_organize.start_watching_new_images(tag_id)
    if body.feature_space == "semantic":
        jobs.enqueue("rescore_all")
    tag = db.query("SELECT * FROM tags WHERE id=?", (tag_id,))[0]
    return {"id": tag_id, "prompt_warning": classifiers.prompt_language_warning(tag)}


class GroupRenameIn(BaseModel):
    old: str
    new: str


@router.post("/api/tags/rename-group")
def rename_tag_group(body: GroupRenameIn):
    new = body.new.strip() or None
    n = len(db.query("SELECT 1 FROM tags WHERE group_name=?", (body.old,)))
    db.execute("UPDATE tags SET group_name=? WHERE group_name=?", (new, body.old))
    groups = json.loads(db.get_setting("exclusive_groups", "[]"))
    if body.old in groups:
        groups = [g for g in groups if g != body.old]
        if new:
            groups.append(new)
        db.set_setting(
            "exclusive_groups", json.dumps(sorted(set(groups)), ensure_ascii=False)
        )
    return {"ok": True, "count": n}


@router.get("/api/tags/exclusive-groups")
def get_exclusive_groups():
    return json.loads(db.get_setting("exclusive_groups", "[]"))


class ExclusiveGroupIn(BaseModel):
    group: str
    exclusive: bool


@router.post("/api/tags/exclusive-groups")
def set_exclusive_group(body: ExclusiveGroupIn):
    group = body.group.strip()
    if not group:
        raise HTTPException(400, "empty group name")
    groups = set(json.loads(db.get_setting("exclusive_groups", "[]")))
    if body.exclusive:
        groups.add(group)
    else:
        groups.discard(group)
    db.set_setting("exclusive_groups", json.dumps(sorted(groups), ensure_ascii=False))
    return {"ok": True, "groups": sorted(groups)}


@router.delete("/api/tags/{tag_id}")
def delete_tag(tag_id: int):
    db.execute("DELETE FROM tags WHERE id=?", (tag_id,))
    return {"ok": True}


class TagPatch(BaseModel):
    name: str | None = None
    group: str | None = None
    prompt: str | None = None
    prompts: list[str] | None = None
    auto_hi: float | None = None
    auto_lo: float | None = None


@router.patch("/api/tags/{tag_id}")
def patch_tag(tag_id: int, body: TagPatch):
    rows = db.query("SELECT * FROM tags WHERE id=?", (tag_id,))
    if not rows:
        raise HTTPException(404, "tag not found")
    tag = rows[0]
    new_name = tag["name"]
    if body.name is not None:
        new_name = body.name.strip()
        if not new_name:
            raise HTTPException(400, "empty tag name")
    new_group = tag["group_name"] if body.group is None else (body.group.strip() or None)
    new_prompt = tag["prompt"] if body.prompt is None else (body.prompt.strip() or None)
    if body.prompts is None:
        new_prompts = tag["prompts"]
    else:
        cleaned = [s.strip() for s in body.prompts if s and s.strip()]
        new_prompts = json.dumps(cleaned, ensure_ascii=False) if cleaned else None
    new_auto_hi = tag["auto_hi"] if body.auto_hi is None else body.auto_hi
    new_auto_lo = tag["auto_lo"] if body.auto_lo is None else body.auto_lo
    if body.auto_hi is not None or body.auto_lo is not None:
        if new_auto_hi is None or new_auto_lo is None:
            raise HTTPException(400, i18n.tr("auto_hi 與 auto_lo 需同時提供"))
        if not (0.0 <= new_auto_lo <= new_auto_hi <= 1.0):
            raise HTTPException(400, i18n.tr("需滿足 0 ≤ auto_lo ≤ auto_hi ≤ 1"))
    try:
        db.execute(
            "UPDATE tags SET name=?, group_name=?, prompt=?, prompts=?, auto_hi=?, auto_lo=? "
            "WHERE id=?",
            (
                new_name,
                new_group,
                new_prompt,
                new_prompts,
                new_auto_hi,
                new_auto_lo,
                tag_id,
            ),
        )
    except Exception:
        raise HTTPException(409, i18n.tr("同層已有同名標籤"))
    if tag["feature_space"] == "semantic" and (
        new_name != tag["name"]
        or new_prompt != tag["prompt"]
        or new_prompts != tag["prompts"]
    ):
        jobs.enqueue("rescore_all")
    updated = db.query("SELECT * FROM tags WHERE id=?", (tag_id,))[0]
    return {"ok": True, "prompt_warning": classifiers.prompt_language_warning(updated)}


@router.delete("/api/tags/{tag_id}/auto-organize")
def disable_auto_organize(tag_id: int):
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise HTTPException(404, "tag not found")
    db.execute("UPDATE tags SET auto_hi=NULL, auto_lo=NULL WHERE id=?", (tag_id,))
    return {"ok": True}


@router.post("/api/auto-organize/scan")
def trigger_auto_organize_scan():
    job_id = jobs.enqueue("auto_organize_scan")
    return {"ok": True, "job_id": job_id}


@router.get("/api/review-queue")
def get_review_queue(tag_id: int | None = None, limit: int = 60):
    return auto_organize.review_queue_items(tag_id, limit=min(limit, 200))


class ReviewDecisionIn(BaseModel):
    image_id: int
    tag_id: int
    approve: bool


@router.post("/api/review-queue/decide")
def review_decide(body: ReviewDecisionIn):
    auto_organize.decide(body.image_id, body.tag_id, body.approve)
    if body.approve:
        apply_exclusive_images([body.image_id], body.tag_id)
    return {"ok": True}


class ReviewSkipIn(BaseModel):
    image_id: int
    tag_id: int


class ReviewBatchIn(BaseModel):
    items: list[ReviewSkipIn]
    action: str


@router.post("/api/review-queue/batch")
def review_batch(body: ReviewBatchIn):
    if body.action not in ("approve", "reject", "skip"):
        raise HTTPException(400, "action must be approve, reject or skip")
    pairs = [(item.image_id, item.tag_id) for item in body.items]
    for image_id, tag_id in pairs:
        validate_image_label_target(image_id, tag_id)
    if body.action == "skip":
        n = auto_organize.skip_many(pairs)
    else:
        approved = body.action == "approve"
        n = auto_organize.decide_many(pairs, approved)
        if approved:
            for image_id, tag_id in pairs:
                apply_exclusive_images([image_id], tag_id)
    return {"ok": True, "count": n}


@router.get("/api/tag-suggestions")
def get_tag_suggestions(tag_id: int | None = None, limit: int = 60):
    return auto_organize.suggestion_items(tag_id, limit=max(1, min(limit, 200)))


class SuggestionBatchIn(BaseModel):
    items: list[ReviewSkipIn]
    action: str


@router.post("/api/tag-suggestions/batch")
def tag_suggestions_batch(body: SuggestionBatchIn):
    if body.action not in ("approve", "reject", "skip"):
        raise HTTPException(400, "action must be approve, reject or skip")
    pairs = [(item.image_id, item.tag_id) for item in body.items]
    for image_id, tag_id in pairs:
        validate_image_label_target(image_id, tag_id)
    if body.action == "skip":
        n = auto_organize.skip_suggestions(pairs)
    else:
        approved = body.action == "approve"
        n = auto_organize.decide_suggestions(pairs, approved)
        if approved:
            for image_id, tag_id in pairs:
                apply_exclusive_images([image_id], tag_id)
    return {"ok": True, "count": n}


@router.delete("/api/labels/auto")
def clear_auto_labels(tag_id: int):
    n = auto_organize.clear_auto(tag_id)
    return {"ok": True, "count": n}


@router.delete("/api/labels/exclusive")
def clear_exclusive_labels(group: str):
    n = labels.clear_exclusive(group)
    return {"ok": True, "count": n}


class LabelIn(BaseModel):
    image_id: int
    tag_id: int
    value: int


@router.post("/api/labels")
def set_label(body: LabelIn):
    if body.value not in (1, -1, 0):
        raise HTTPException(400, "value must be 1, -1 or 0")
    validate_image_label_target(body.image_id, body.tag_id)
    labels.record(body.image_id, body.tag_id, body.value, source="detail")
    classifiers.maybe_auto_retrain(body.tag_id)
    if body.value == 1:
        apply_exclusive_images([body.image_id], body.tag_id)
    return {"ok": True}


class BatchLabelIn(BaseModel):
    image_ids: list[int]
    tag_id: int
    value: int


@router.post("/api/labels/batch")
def batch_label(body: BatchLabelIn):
    if body.value not in (1, -1, 0):
        raise HTTPException(400, "value must be 1, -1 or 0")
    for image_id in body.image_ids:
        validate_image_label_target(image_id, body.tag_id)
    n = labels.batch_record(body.image_ids, body.tag_id, body.value, source="batch")
    classifiers.maybe_auto_retrain(body.tag_id)
    if body.value == 1:
        apply_exclusive_images(body.image_ids, body.tag_id)
    return {"ok": True, "count": n}


@router.delete("/api/labels/{image_id}/{tag_id}")
def clear_label(image_id: int, tag_id: int):
    validate_image_label_target(image_id, tag_id)
    labels.clear(image_id, tag_id, source="detail_clear")
    classifiers.maybe_auto_retrain(tag_id)
    return {"ok": True}


@router.post("/api/tags/{tag_id}/train")
def train_tag(tag_id: int):
    result = classifiers.train(tag_id)
    if not result.get("ok"):
        raise HTTPException(400, result.get("error", "training failed"))
    return result


@router.get("/api/tags/{tag_id}/queue")
def label_queue(tag_id: int, limit: int = 30):
    return classifiers.labeling_queue_with_mode(tag_id, limit=min(limit, 100))


@router.get("/api/tags/{tag_id}/seed-candidates")
def tag_seed_candidates(tag_id: int, limit: int = 48):
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise HTTPException(404, "tag not found")
    limit = max(1, min(limit, 200))
    try:
        return classifiers.seed_candidates(tag_id, limit=limit)
    except ValueError as e:
        raise HTTPException(400, str(e))


class TagSeedIn(BaseModel):
    positive_ids: list[int]
    negative_ids: list[int]


@router.post("/api/tags/{tag_id}/seed")
def tag_seed(tag_id: int, body: TagSeedIn):
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise HTTPException(404, "tag not found")
    pos = list(dict.fromkeys(body.positive_ids))
    neg = list(dict.fromkeys(body.negative_ids))
    if not pos and not neg:
        raise HTTPException(400, i18n.tr("positive_ids 與 negative_ids 不可同時為空"))
    if set(pos) & set(neg):
        raise HTTPException(400, i18n.tr("positive_ids 與 negative_ids 不可重疊"))
    for image_id in pos + neg:
        validate_image_label_target(image_id, tag_id)
    n_pos = labels.batch_record(pos, tag_id, 1, source="seed") if pos else 0
    n_neg = labels.batch_record(neg, tag_id, -1, source="seed") if neg else 0
    if pos:
        apply_exclusive_images(pos, tag_id)
    classifiers.maybe_auto_retrain(tag_id)
    n_pos_total = db.query(
        "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value=1", (tag_id,)
    )[0]["c"]
    n_neg_total = db.query(
        "SELECT COUNT(*) c FROM labels WHERE tag_id=? AND value=-1", (tag_id,)
    )[0]["c"]
    return {
        "ok": True,
        "positive": n_pos,
        "negative": n_neg,
        "n_pos_total": n_pos_total,
        "n_neg_total": n_neg_total,
        "min_per_class": classifiers.MIN_PER_CLASS,
        "training_queued": jobs.has_active_for("retrain", "tag_id", tag_id),
    }


@router.get("/api/tags/{tag_id}/examples")
def tag_examples(tag_id: int, limit: int = 12):
    if not db.query("SELECT 1 FROM tags WHERE id=?", (tag_id,)):
        raise HTTPException(404, "tag not found")
    limit = max(1, min(limit, 60))

    def pick(value: int) -> list[dict]:
        rows = db.query(
            "SELECT l.image_id, l.labeled_at, i.path, i.mtime, i.size, "
            "       (SELECT source FROM label_events e WHERE e.image_id=l.image_id "
            "        AND e.tag_id=l.tag_id ORDER BY e.id DESC LIMIT 1) source "
            "FROM labels l JOIN images i ON i.id = l.image_id "
            "WHERE l.tag_id=? AND l.value=? AND i.missing=0 "
            "ORDER BY l.labeled_at DESC, l.image_id DESC LIMIT ?",
            (tag_id, value, limit),
        )
        return [
            {
                "image_id": r["image_id"],
                "labeled_at": r["labeled_at"],
                "source": r["source"],
                "mtime": r["mtime"],
                "size": r["size"],
                "name": util.basename(r["path"]),
            }
            for r in rows
        ]

    return {"positive": pick(1), "negative": pick(-1)}


class FrameLabelIn(BaseModel):
    video_id: int
    ts: float
    tag_id: int
    value: int
    source: str = "detail"


@router.post("/api/frame-labels")
def set_frame_label(body: FrameLabelIn):
    if body.value not in (1, -1, 0):
        raise HTTPException(400, "value must be 1, -1 or 0")
    if body.source not in FRAME_LABEL_SOURCES:
        raise HTTPException(
            400, f"source must be one of {sorted(FRAME_LABEL_SOURCES)}"
        )
    validate_frame_label_target(body.video_id, body.tag_id, body.ts)
    labels.frame_record(
        body.video_id, body.ts, body.tag_id, body.value, source=body.source
    )
    classifiers.maybe_auto_retrain(body.tag_id)
    if body.value == 1:
        apply_exclusive_frames([(body.video_id, body.ts)], body.tag_id)
    return {"ok": True}


class FrameLabelItem(BaseModel):
    video_id: int
    ts: float


class FrameBatchLabelIn(BaseModel):
    items: list[FrameLabelItem]
    tag_id: int
    value: int
    source: str = "batch"


@router.post("/api/frame-labels/batch")
def batch_frame_label(body: FrameBatchLabelIn):
    if body.value not in (1, -1, 0):
        raise HTTPException(400, "value must be 1, -1 or 0")
    if body.source not in FRAME_LABEL_SOURCES:
        raise HTTPException(
            400, f"source must be one of {sorted(FRAME_LABEL_SOURCES)}"
        )
    for item in body.items:
        validate_frame_label_target(item.video_id, body.tag_id, item.ts)
    n = labels.frame_batch_record(
        [(it.video_id, it.ts) for it in body.items],
        body.tag_id,
        body.value,
        source=body.source,
    )
    classifiers.maybe_auto_retrain(body.tag_id)
    if body.value == 1:
        apply_exclusive_frames(
            [(it.video_id, it.ts) for it in body.items], body.tag_id
        )
    return {"ok": True, "count": n}


@router.delete("/api/frame-labels/{video_id}/{ts_ms}/{tag_id}")
def clear_frame_label(video_id: int, ts_ms: int, tag_id: int):
    rows = db.query(
        "SELECT ts FROM frame_labels WHERE video_id=? AND tag_id=? AND ABS(ts*1000-?)<1",
        (video_id, tag_id, ts_ms),
    )
    if rows:
        labels.frame_clear(video_id, rows[0]["ts"], tag_id, source="detail_clear")
        classifiers.maybe_auto_retrain(tag_id)
    return {"ok": True}
