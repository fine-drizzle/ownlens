"""Named, reconstructible composition intentions, never permanent cache pins."""
import json
from . import composition, db, models, pose, regions, video_bookmarks, visual_model

RULE_VERSION = 1


def _rules():
    return {"recipe": RULE_VERSION, "model": models.primary_model(), "visual": visual_model.active_key(),
            "pose": pose.config().get("model_variant"),
            "regions": {axis: regions.selected_recipe(axis) for axis in (regions.AXIS_SCENE, regions.AXIS_CLOTHING)}}


def _source(ref):
    table, key = ("videos", "video_id") if ref["kind"] == "frame" else ("images", "image_id")
    rows = db.query(f"SELECT path,missing FROM {table} WHERE id=?", (ref[key],))
    if not rows or rows[0]["missing"]:
        raise video_bookmarks.BookmarkConflict("recipe source is missing; choose a new reference")
    signature = video_bookmarks._signature(rows[0])
    if signature is None:
        raise video_bookmarks.BookmarkConflict("recipe original is unavailable")
    return signature


def _conditions(draft):
    result = []
    if not isinstance(draft, dict) or not isinstance(draft.get("slots"), dict):
        raise ValueError("provide a composition draft")
    for axis, slot in draft["slots"].items():
        if not isinstance(slot, dict) or not isinstance(slot.get("ref"), dict):
            raise ValueError("recipe slot must contain a reference")
        ref = dict(slot["ref"])
        for key in ("version", "subject_id", "face_id"):
            if slot.get(key) is not None:
                ref[key] = slot[key]
        result.append({"axis": axis, "priority": slot.get("priority", "primary"),
                       "mode": slot.get("mode", "similar"), "weight": slot.get("weight", 1.), "reference": ref})
    return result


def list_all():
    return {"items": [dict(r) for r in db.query("SELECT id,name,revision,created_at,updated_at FROM search_recipes ORDER BY updated_at DESC,id DESC")]}


def get(recipe_id):
    rows = db.query("SELECT * FROM search_recipes WHERE id=?", (recipe_id,))
    if not rows:
        raise LookupError("search recipe not found")
    out = dict(rows[0]); out["payload"] = json.loads(out["payload"])
    return out


def save(name, draft, library=None):
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 200:
        raise ValueError("recipe name must contain 1 to 200 characters")
    if library is not None and (not isinstance(library, list) or len(library) > 4 or any(not isinstance(s, str) or len(s) > 8000 for s in library)):
        raise ValueError("library scope must contain at most four query strings")
    conditions = composition._parse_conditions(_conditions(draft))
    draft = json.loads(json.dumps(draft))
    sources = {}
    for cond in conditions:
        composition._bind_condition(cond)
        resolved = composition.resolve(cond.ref)
        selected = {"subject_id": cond.subject_id, "face_id": cond.face_id}
        draft["slots"][cond.axis].update(selected, version=resolved["version"])
        # Persist the selected geometry too: reused integer IDs must not quietly
        # point at a different person after rebuilding an index.
        units = {}
        for field, rows, id_key in (("subject_id", composition._subject_rows(cond.ref), "id"),
                                   ("face_id", composition._face_rows(cond.ref), "id")):
            if selected[field] is not None:
                units[field] = next((r["bbox"] for r in rows if r[id_key] == selected[field]), None)
        sources[cond.axis] = {"signature": _source(cond.ref), "version": resolved["version"], "units": units}
    payload = {"draft": draft, "library": library, "sources": sources, "rules": _rules()}
    encoded = json.dumps(payload, ensure_ascii=False)
    if len(encoded) > 100_000:
        raise ValueError("recipe is too large")
    stamp = db.now()
    recipe_id = db.execute("INSERT INTO search_recipes(name,payload,created_at,updated_at) VALUES (?,?,?,?)",
                           (name.strip(), encoded, stamp, stamp))
    return get(recipe_id)


def restore(recipe_id):
    from . import frame_capture, search
    record = get(recipe_id); payload = record["payload"]
    draft = payload["draft"]
    changed = payload["rules"] != _rules()
    rebuilt = []
    # Validate all originals before starting any expensive reconstruction.
    for axis, slot in draft["slots"].items():
        if _source(slot["ref"]) != payload["sources"][axis]["signature"]:
            raise video_bookmarks.BookmarkConflict("recipe original changed; confirm a new reference")
    for axis, slot in draft["slots"].items():
        ref = slot["ref"]
        if ref["kind"] == "frame" and not search._frame_exists(ref["video_id"], ref["ts"]):
            captured = frame_capture.capture(ref["video_id"], ref["ts"], exact=True)
            # Never silently shift to a near sampled frame while rebuilding.
            if abs(captured["ts"] - ref["ts"]) > .001:
                raise video_bookmarks.BookmarkConflict("recipe frame rebuilt at a different time; confirm reference")
            rebuilt.append(axis)
        resolved = composition.resolve(ref)
        selected = slot.get("subject_id") is not None or slot.get("face_id") is not None
        old = payload["sources"][axis]
        if selected:
            if resolved["version"] != old["version"] or changed or axis in rebuilt:
                raise video_bookmarks.BookmarkConflict("recipe person/face or rules changed; explicitly choose again")
            for field, rows in (("subject_id", composition._subject_rows(ref)), ("face_id", composition._face_rows(ref))):
                sid = slot.get(field)
                if sid is not None and not any(r["id"] == sid and r["bbox"] == old["units"].get(field) for r in rows):
                    raise video_bookmarks.BookmarkConflict("recipe selected person changed; explicitly choose again")
        slot["version"] = resolved["version"]
    return {"id": record["id"], "name": record["name"], "draft": draft, "library": payload.get("library"),
            "rules_changed": changed, "rebuilt_axes": rebuilt, "rules": _rules(),
            "explanation": "以目前資料庫重新搜尋；結果可能與保存時不同。"}


def remove(recipe_id):
    get(recipe_id)
    db.execute("DELETE FROM search_recipes WHERE id=?", (recipe_id,))
    return {"ok": True}
