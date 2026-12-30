"""Explicit lifecycle state for derived local data.

The old `images.indexed_at` / `videos.indexed_at` columns remain compatibility
summaries. This module records which exact step and model is ready or failed,
so the UI can explain partial work instead of showing a misleading all-or-none
status.
"""
from __future__ import annotations

import json
from typing import Any

from . import db

# ``no_evidence`` and ``ambiguous`` are *completed* outcomes, not failures.
# The distinction is a requirement, not a nicety
# (legacy/docs/plans/PLAN-MULTI-AXIS-SEARCH-SAM2-SAM3-2026-09-23.md §3.3):
#
#   ready        the analysis ran and produced something usable
#   no_evidence  the analysis ran and correctly produced nothing — a close-up
#                has no background, a back shot has no garment. Must NOT be
#                rescheduled: re-running it will reach the same answer.
#   ambiguous    the analysis ran but cannot attribute what it found, e.g. two
#                silhouettes claiming the same pixels. Also complete.
#   error        (spelled ``failed`` here for continuity) the analysis did not
#                run to completion. Must never be presented as finished.
#
# Collapsing the middle two into "failed" is what makes a progress bar sit at
# 94% forever while the user presses retry on images that were never going to
# produce anything.
VALID_STATES = {"pending", "running", "ready", "no_evidence", "ambiguous",
                "failed", "stale"}
# States that mean "this entity is done; do not queue it again".
SETTLED_STATES = {"ready", "no_evidence", "ambiguous"}


def source_fingerprint(size: int | None, mtime: float | None) -> str:
    """Cheap scan-time identity; content_hash remains the stronger identity."""
    return f"{int(size or 0)}:{int(float(mtime or 0) * 1_000_000_000)}"


def set_status(entity_type: str, entity_id: int, artifact: str, state: str,
               *, model: str = "", fingerprint: str | None = None,
               progress: float | None = None, error: str | None = None,
               detail: Any = None) -> None:
    if state not in VALID_STATES:
        raise ValueError(f"invalid artifact state: {state}")
    if detail is not None and not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=False)
    db.execute(
        """INSERT INTO artifact_status
           (entity_type, entity_id, artifact, model, source_fingerprint,
            state, progress, error, detail, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(entity_type, entity_id, artifact, model) DO UPDATE SET
             source_fingerprint=excluded.source_fingerprint,
             state=excluded.state, progress=excluded.progress,
             error=excluded.error, detail=excluded.detail,
             updated_at=excluded.updated_at""",
        (entity_type, entity_id, artifact, model, fingerprint, state,
         progress, error, detail, db.now()))


def pending(entity_type: str, entity_id: int, artifact: str, *, model: str = "",
            fingerprint: str | None = None, detail: Any = None) -> None:
    set_status(entity_type, entity_id, artifact, "pending", model=model,
               fingerprint=fingerprint, progress=0.0, detail=detail)


def running(entity_type: str, entity_id: int, artifact: str, *, model: str = "",
            fingerprint: str | None = None, progress: float | None = None,
            detail: Any = None) -> None:
    set_status(entity_type, entity_id, artifact, "running", model=model,
               fingerprint=fingerprint, progress=progress, detail=detail)


def ready(entity_type: str, entity_id: int, artifact: str, *, model: str = "",
          fingerprint: str | None = None, detail: Any = None) -> None:
    set_status(entity_type, entity_id, artifact, "ready", model=model,
               fingerprint=fingerprint, progress=1.0, detail=detail)


def no_evidence(entity_type: str, entity_id: int, artifact: str, reason: str, *,
                model: str = "", fingerprint: str | None = None,
                detail: Any = None) -> None:
    """Finished, and the correct answer was "nothing here".

    ``reason`` is a short stable slug, not a sentence: the UI groups by it and
    a free-text explanation cannot be filtered.
    """
    payload = {"reason": reason}
    if detail is not None:
        payload["detail"] = detail
    set_status(entity_type, entity_id, artifact, "no_evidence", model=model,
               fingerprint=fingerprint, progress=1.0, detail=payload)


def ambiguous(entity_type: str, entity_id: int, artifact: str, reason: str, *,
              model: str = "", fingerprint: str | None = None,
              detail: Any = None) -> None:
    """Finished, but the result cannot be attributed to this entity."""
    payload = {"reason": reason}
    if detail is not None:
        payload["detail"] = detail
    set_status(entity_type, entity_id, artifact, "ambiguous", model=model,
               fingerprint=fingerprint, progress=1.0, detail=payload)


def failed(entity_type: str, entity_id: int, artifact: str, error: str, *,
           model: str = "", fingerprint: str | None = None,
           detail: Any = None) -> None:
    set_status(entity_type, entity_id, artifact, "failed", model=model,
               fingerprint=fingerprint, error=str(error), detail=detail)


def for_entity(entity_type: str, entity_id: int) -> list[dict]:
    return [dict(r) for r in db.query(
        """SELECT artifact, model, source_fingerprint, state, progress,
                  error, detail, updated_at
           FROM artifact_status WHERE entity_type=? AND entity_id=?
           ORDER BY artifact, model""", (entity_type, entity_id))]


def invalidate_image(image_id: int, fingerprint: str) -> None:
    """Remove stale derived values while preserving hand labels/feedback."""
    # A changed source must never keep showing the previous pixels if decoding
    # its replacement fails. This file lives outside the SQLite transaction.
    try:
        (db.THUMB_DIR / f"{image_id}.jpg").unlink(missing_ok=True)
    except OSError:
        pass
    with db.transaction():
        db.execute("DELETE FROM embeddings WHERE image_id=?", (image_id,))
        # Region vectors (scene / clothing / interaction) describe the old
        # pixels and have no foreign key to clean them up. They must go before
        # pose_instances, whose ids the clothing vectors point at.
        from . import regions
        regions.forget_image(image_id)
        db.execute("DELETE FROM pose_instances WHERE image_id=?", (image_id,))
        db.execute("DELETE FROM faces WHERE image_id=?", (image_id,))
        db.execute(
            "UPDATE persons SET cover_face_id=(SELECT MIN(id) FROM faces "
            "WHERE person_id=persons.id) WHERE cover_face_id IS NULL OR NOT EXISTS "
            "(SELECT 1 FROM faces WHERE id=persons.cover_face_id AND person_id=persons.id)")
        db.execute("DELETE FROM persons WHERE NOT EXISTS "
                   "(SELECT 1 FROM faces WHERE person_id=persons.id) AND NOT EXISTS "
                   "(SELECT 1 FROM video_faces WHERE person_id=persons.id)")
        db.execute("DELETE FROM scores WHERE image_id=?", (image_id,))
        db.execute(
            """UPDATE images SET width=NULL, height=NULL, content_hash=NULL,
                      phash=NULL, taken_at=NULL, indexed_at=NULL,
                      pose_indexed_at=NULL
               WHERE id=?""", (image_id,))
        db.execute(
            """UPDATE artifact_status SET state='stale', source_fingerprint=?,
                      progress=NULL, error=NULL, updated_at=?
               WHERE entity_type='image' AND entity_id=?""",
            (fingerprint, db.now(), image_id))
        # Older libraries may have a thumbnail file without an artifact row.
        # Create the stale marker so the serving endpoint can reject a cache
        # file that Windows temporarily prevented us from deleting.
        set_status("image", image_id, "thumbnail", "stale",
                   fingerprint=fingerprint)


def clear_entity(entity_type: str, entity_id: int) -> None:
    db.execute("DELETE FROM artifact_status WHERE entity_type=? AND entity_id=?",
               (entity_type, entity_id))
