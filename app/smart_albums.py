"""Smart albums: a collection whose members are a saved set of library
conditions, evaluated every time it is read.

Nothing is materialised.  A rule is the same vocabulary the library's filter
rail already sends to ``search.search`` — tags, people, person count, nudity,
time, folders, filename, image text, media type — so a smart album always
agrees with what the library shows for the same conditions, and a newly
indexed photo joins the album the moment it would join that search.

What a rule deliberately cannot hold:

* a semantic text query or "similar to" — those rank the whole library rather
  than select from it, so "an album of sunsets" would be every photo, sorted;
* a collection — no album-of-albums, and so no cycles.

Membership is strict: tags use their hard threshold only, never the
recall-first soft band the library appends in Explore mode.  An album is a
set, and a "maybe" does not belong in it.
"""
from __future__ import annotations

import datetime as _dt
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import db, util
from .i18n import N_, tr

MAX_MEMBERS = 20000          # one read never builds more item rows than this


class DateRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # this_year is relative on purpose: "night scenes from this year" rolls over in January.
    mode: Literal["any", "this_year", "last_days", "range"] = "any"
    days: int | None = Field(None, ge=1, le=36500)
    date_from: str | None = Field(None, alias="from")
    date_to: str | None = Field(None, alias="to")

    @field_validator("date_from", "date_to")
    @classmethod
    def iso_date(cls, value):
        if value in (None, ""):
            return None
        _dt.date.fromisoformat(str(value)[:10])
        return str(value)[:10]


class SmartRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tags: list[int] = Field(default_factory=list)          # all of them (AND)
    persons: list[int] = Field(default_factory=list)
    person_count: Literal["1", "2", "3+"] | None = None
    nudity: list[Literal["none", "exposed", "full"]] = Field(default_factory=list)
    media: Literal["all", "photo", "video"] = "all"
    date: DateRule = Field(default_factory=DateRule)
    dirs: list[int] = Field(default_factory=list)
    name: str | None = None                                  # filename contains
    text: str | None = None                                  # image text (OCR), all words

    @field_validator("name", "text")
    @classmethod
    def blank_is_none(cls, value):
        value = (value or "").strip()
        return value or None

    @field_validator("tags", "persons", "dirs")
    @classmethod
    def unique_ids(cls, value):
        return list(dict.fromkeys(int(v) for v in value))

    @field_validator("nudity")
    @classmethod
    def unique_values(cls, value):
        return list(dict.fromkeys(value))

    def conditions(self) -> int:
        """How many conditions narrow the library.  Media type alone does
        not: "all videos" is a view of the library, not an album."""
        date_on = self.date.mode in ("this_year", "last_days") or (
            self.date.mode == "range" and (self.date.date_from or self.date.date_to))
        return sum(bool(v) for v in (self.tags, self.persons, self.person_count, self.nudity,
                                     date_on, self.dirs, self.name, self.text))

    def date_bounds(self, today: _dt.date | None = None) -> tuple[str | None, str | None]:
        today = today or _dt.date.today()
        if self.date.mode == "this_year":
            return f"{today.year}-01-01", None
        if self.date.mode == "last_days":
            return (today - _dt.timedelta(days=int(self.date.days or 30))).isoformat(), None
        if self.date.mode == "range":
            return (self.date.date_from,
                    f"{self.date.date_to}T23:59:59" if self.date.date_to else None)
        return None, None


class RuleError(ValueError):
    pass


def parse_rule(raw) -> SmartRule:
    """A rule from JSON (dict or string) → validated model.  Raises RuleError
    with one readable sentence."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise RuleError(tr("規則不是合法的 JSON。")) from None
    if not isinstance(raw, dict):
        raise RuleError(tr("規則必須是物件。"))
    try:
        rule = SmartRule.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ())) or "rule"
        raise RuleError(tr("規則的 {where} 不正確:{reason}", where=where, reason=first.get('msg'))) from None
    if not rule.conditions():
        raise RuleError(tr("智慧相簿至少要有一個條件(標籤、人物、人數、裸露、時間、資料夾、檔名或圖中文字)。"))
    return rule


def dump_rule(rule: SmartRule) -> str:
    return json.dumps(rule.model_dump(by_alias=True, exclude_defaults=True), ensure_ascii=False,
                      sort_keys=True)


def rule_of(collection_id: int) -> SmartRule | None:
    """The stored rule, or None for a manual album (or one whose rule no
    longer parses — it then reads as empty rather than as the whole library)."""
    rows = db.query("SELECT rule FROM collections WHERE id=?", (collection_id,))
    if not rows or not rows[0]["rule"]:
        return None
    try:
        return parse_rule(rows[0]["rule"])
    except RuleError:
        return None


def is_smart(collection_id: int) -> bool:
    rows = db.query("SELECT rule FROM collections WHERE id=?", (collection_id,))
    return bool(rows and rows[0]["rule"])


# ---------- describing a rule (the mono line on the album card) ----------

_NUDITY_NAMES = {"none": N_("無露點"), "exposed": N_("有露點"), "full": N_("全裸")}
_MEDIA_NAMES = {"photo": N_("照片"), "video": N_("影片")}


def _names(table: str, ids: list[int], column: str = "name") -> list[str]:
    if not ids:
        return []
    rows = {int(r["id"]): r[column] for r in db.query(
        f"SELECT id, {column} FROM {table} WHERE id IN ({','.join('?' * len(ids))})", tuple(ids))}
    return [rows.get(i) or f"#{i}" for i in ids]


def describe(rule: SmartRule) -> str:
    """Short rule summary using names instead of IDs (e.g. "Tag = Night AND This year")."""
    parts: list[str] = []
    if rule.media != "all":
        parts.append(tr("只有{media}", media=tr(_MEDIA_NAMES[rule.media])))
    parts += [tr("標籤 = {name}", name=n) for n in _names("tags", rule.tags)]
    people = _names("persons", rule.persons)
    if people:
        parts.append(tr("人物 = {names}", names=tr("、").join(people)))
    if rule.person_count:
        parts.append(tr("3 人以上") if rule.person_count == "3+"
                     else tr("{n} 人", n=rule.person_count))
    if rule.nudity:
        parts.append(tr("裸露 ∈ {names}",
                         names=tr("、").join(tr(_NUDITY_NAMES[v]) for v in rule.nudity)))
    if rule.date.mode == "this_year":
        parts.append(tr("今年"))
    elif rule.date.mode == "last_days":
        parts.append(tr("最近 {n} 天", n=rule.date.days or 30))
    elif rule.date.mode == "range" and (rule.date.date_from or rule.date.date_to):
        parts.append(f"{rule.date.date_from or '…'} ~ {rule.date.date_to or '…'}")
    if rule.dirs:
        parts.append(tr("{n} 個資料夾", n=len(rule.dirs)))
    if rule.name:
        parts.append(tr("檔名含「{name}」", name=rule.name))
    if rule.text:
        parts.append(tr("圖中文字「{text}」", text=rule.text))
    return " AND ".join(parts)


# ---------- evaluating a rule ----------

def _search(rule: SmartRule, limit: int, entries_only: bool = False) -> dict:
    from . import nudenet_index, search
    date_from, date_to = rule.date_bounds()
    threshold = float(db.get_setting("match_threshold", str(search.DEFAULT_THRESHOLD)))
    return search.search(
        require=rule.tags, threshold=threshold,
        dirs=rule.dirs or None, date_from=date_from, date_to=date_to,
        name_like=rule.name, media=rule.media, person_ids=rule.persons,
        person_count=rule.person_count,
        exposure=nudenet_index.parse_filter(nudity=rule.nudity) if rule.nudity else None,
        text=rule.text, match_mode="strict", limit=limit, offset=0,
        entries_only=entries_only,
        # When exceeding MAX_MEMBERS, trailing items are truncated; sorting by
        # capture time ensures the retained items are the newest ones (matching _when).
        sort="taken")


def _when(item: dict) -> float:
    """Newest first by capture time, falling back to file time — the same
    rule as the library's capture-time browse order."""
    from . import search
    value = search._iso_epoch(item.get("taken_at"))
    return value if value is not None else float(item.get("mtime") or 0.0)


def members(rule: SmartRule, limit: int = MAX_MEMBERS) -> dict:
    """{"items": [...newest first], "total": n, "truncated": bool, "warnings": [...]}"""
    result = _search(rule, min(int(limit), MAX_MEMBERS))
    items = sorted(result.get("items", []), key=_when, reverse=True)
    total = int(result.get("total", len(items)))
    return {"items": items, "total": total, "truncated": total > len(items),
            "warnings": list(result.get("warnings") or [])}


def member_ids(rule: SmartRule) -> tuple[set[int], set[int]]:
    """Return (image_ids, video_ids) for all matching members without building cards.

    Used for searching within an album, which only needs membership scope and
    therefore skips MAX_MEMBERS (that cap bounds card hydration cost)."""
    entries = _search(rule, 0, entries_only=True)["entries"]
    images = {int(eid) for kind, eid, _, _ in entries if kind == "image"}
    videos = {int(eid) for kind, eid, _, _ in entries if kind == "video"}
    return images, videos


def count(rule: SmartRule) -> int:
    return len(_search(rule, 0, entries_only=True)["entries"])


def _image_when(image_ids: list[int]) -> dict[int, float]:
    """Return {image_id: _when value}, reading only the timestamp columns."""
    from . import search
    out: dict[int, float] = {}
    for r in util.query_in_chunks("SELECT id, taken_at, mtime FROM images WHERE id IN ({holes})", image_ids):
        value = search._iso_epoch(r["taken_at"])
        out[int(r["id"])] = value if value is not None else float(r["mtime"] or 0.0)
    return out


def covers(rule: SmartRule, limit: int = 3) -> tuple[list[dict], int]:
    """Up to three cover refs (same shape as ``collections._covers``) and the
    member count, from one evaluation.

    Called for every smart album in the album list, so avoid members(): that
    would hydrate up to MAX_MEMBERS cards just to pick three covers. Instead,
    take the matching IDs and read only timestamp columns to pick the newest."""
    got = _search(rule, 0, entries_only=True)
    entries, video_items = got["entries"], got.get("video_items") or {}
    image_when = _image_when([int(eid) for kind, eid, _, _ in entries if kind == "image"])

    def when(entry) -> float:
        kind, eid = entry[0], int(entry[1])
        if kind == "video":
            return float((video_items.get(eid) or {}).get("mtime") or 0.0)
        return image_when.get(eid, 0.0)

    out = []
    for kind, eid, _, _ in sorted(entries, key=when, reverse=True)[:limit]:
        if kind == "video":
            out.append({"type": "video", "video_id": int(eid),
                        "ts": (video_items.get(int(eid)) or {}).get("rep_ts") or 0})
        else:
            out.append({"type": "image", "id": int(eid)})
    return out, len(entries)
