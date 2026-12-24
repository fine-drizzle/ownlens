"""Face recognition and person-clustering management routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import db, face, jobs

router = APIRouter()


class FaceEnabledIn(BaseModel):
    enabled: bool


class PersonPatchIn(BaseModel):
    name: str | None = None


class PersonMergeIn(BaseModel):
    target_id: int
    source_ids: list[int]


class PersonSplitIn(BaseModel):
    face_ids: list[int]
    name: str | None = None


@router.get("/api/face/status")
def face_status():
    return face.status()


@router.post("/api/face/enabled")
def face_set_enabled(body: FaceEnabledIn):
    face.set_enabled(body.enabled)
    if not body.enabled:
        for row in db.query(
            "SELECT id FROM jobs WHERE kind='face_index' "
            "AND state IN ('queued','running')"
        ):
            jobs.cancel(row["id"])
        return face.status()
    job_id = face.start_index()
    result = face.status()
    result["job_id"] = job_id
    return result


@router.post("/api/face/index")
def face_index():
    if not face.is_enabled():
        raise HTTPException(409, "face recognition is disabled")
    job_id = face.start_index()
    if job_id is None:
        raise HTTPException(409, "face indexing is already running")
    return {"ok": True, "job_id": job_id}


@router.get("/api/persons")
def persons_list():
    return face.list_persons() if face.is_enabled() else []


@router.get("/api/persons/decisions")
def person_decisions_list(limit: int = 200):
    if not face.is_enabled():
        return []
    return face.list_decisions(max(1, min(int(limit), 1000)))


@router.post("/api/persons/decisions/{decision_id}/undo")
def person_decision_undo(decision_id: int):
    try:
        changed = face.undo_decision(decision_id)
    except KeyError:
        raise HTTPException(404, "decision not found")
    return {"ok": True, "changed": changed}


@router.post("/api/persons/merge")
def persons_merge(body: PersonMergeIn):
    try:
        count = face.merge_persons(body.target_id, body.source_ids)
    except KeyError:
        raise HTTPException(404, "target person not found")
    return {"ok": True, "count": count}


@router.get("/api/persons/{person_id}/faces")
def person_faces(person_id: int):
    if not db.query("SELECT 1 FROM persons WHERE id=?", (person_id,)):
        raise HTTPException(404, "person not found")
    return face.person_faces(person_id)


@router.get("/api/persons/{person_id}")
def person_detail(person_id: int):
    person = face.get_person(person_id) if face.is_enabled() else None
    if person is None:
        raise HTTPException(404, "person not found")
    return person


@router.patch("/api/persons/{person_id}")
def person_patch(person_id: int, body: PersonPatchIn):
    try:
        face.rename_person(person_id, body.name)
    except KeyError:
        raise HTTPException(404, "person not found")
    return {"ok": True}


@router.post("/api/persons/{person_id}/split")
def person_split(person_id: int, body: PersonSplitIn):
    try:
        new_id = face.split_faces(person_id, body.face_ids, body.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True, "person_id": new_id}
