"""Derived-data purge (§9). Only ever deletes *derived* artifacts — thumbnails,
embeddings, scores — never the user's original files and never the hand-made
label history. Each option is independently reversible by re-indexing (or, for
scores, by retraining), which is exactly why originals and label_events are
deliberately out of scope here.
"""
from . import db, search as search_mod

# What each purge target clears. "all" runs every derived target below.
PURGE_TARGETS = {"thumbs", "embeddings", "scores", "video", "all"}


def _purge_thumbs() -> int:
    n = 0
    if db.THUMB_DIR.is_dir():
        for f in db.THUMB_DIR.glob("*.jpg"):
            try:
                f.unlink()
                n += 1
            except OSError:
                pass
    return n


def _purge_embeddings(model_key: str | None, *, lease_owner=None) -> int:
    from .infrastructure.resources import artifact_leases
    with artifact_leases.write(owner=lease_owner):
        return _purge_embeddings_locked(model_key)


def _purge_embeddings_locked(model_key: str | None) -> int:
    from . import regions

    axes = [a for a in regions.AXIS_MARK_COLUMN
            if not (model_key and a in regions.DINO_FREE_AXES)]
    marks = ", ".join(f"{regions.AXIS_MARK_COLUMN[a]}=NULL" for a in axes)
    with db.transaction():
        if model_key:
            n = db.query("SELECT COUNT(*) c FROM embeddings WHERE model=?", (model_key,))[0]["c"]
            db.execute("DELETE FROM embeddings WHERE model=?", (model_key,))
            db.execute("DELETE FROM region_embeddings WHERE model=?", (model_key,))
        else:
            n = db.query("SELECT COUNT(*) c FROM embeddings")[0]["c"]
            db.execute("DELETE FROM embeddings")
            # Region vectors (scene/clothing/interaction axes) are derived from the
            # same checkpoints, so a vector purge has to take them too — otherwise
            # a rebuilt library keeps ranking against vectors of the old pixels.
            db.execute("DELETE FROM region_embeddings")
        # The neighborhood axes track progress with a per-axis "looked at" mark
        # rather than the presence of a vector, so deleting vectors without
        # clearing the marks would leave those axes permanently empty *and*
        # permanently "done". Clear them all for a full purge, and for a
        # single-model purge every axis that depends on a checkpoint — one of them
        # mixes several (clothing = DINO + CLIP + a colour histogram), and
        # recomputing is cheaper than a silently half-built axis.
        #
        # The exception is the axes that use no checkpoint at all: purging one
        # model does not touch their vectors, so clearing their mark would make a
        # finished axis report itself as unbuilt and offer a button that changes
        # nothing — the exact lie the reach states exist to remove.
        db.execute(f"UPDATE images SET indexed_at=NULL, {marks}")
    search_mod.invalidate_embedding_cache()
    return n


def _purge_scores() -> int:
    n = db.query("SELECT COUNT(*) c FROM scores")[0]["c"]
    db.execute("DELETE FROM scores")
    return n


def _purge_targets(what: str, model_key: str | None, *, lease_owner=None) -> dict:
    result: dict[str, int] = {}
    if what in ("thumbs", "all"):
        result["thumbs"] = _purge_thumbs()
    if what in ("embeddings", "all"):
        result["embeddings"] = _purge_embeddings(
            None if what == "all" else model_key,
            lease_owner=lease_owner,
        )
    if what in ("scores", "all"):
        result["scores"] = _purge_scores()
    if what in ("video", "all"):
        from . import video as video_mod
        # One moment may have two rows (search model + DINOv2), but the user counts frames.
        n = db.query("SELECT COUNT(*) c FROM "
                     "(SELECT DISTINCT video_id, ts FROM video_frames)")[0]["c"]
        video_mod.purge_video_derived(None, lease_owner=lease_owner)
        result["video_frames"] = n
    return result


def _vacuum() -> None:
    # Reclaim space after large deletes; harmless (no-op-ish) for small ones.
    # VACUUM cannot run inside a transaction, so make sure nothing is pending.
    conn = db.get_conn()
    conn.commit()
    conn.execute("VACUUM")


def purge(what: str, model_key: str | None = None, *, lease_owner=None) -> dict:
    if what not in PURGE_TARGETS:
        raise ValueError(f"unknown purge target: {what}")

    # Embedding and video rows share the global artifact scope: a video index
    # can write pose/region rows while the purge is deciding what to delete.
    # Acquire before any count/query and keep this same lease through the
    # nested purge and VACUUM.  Thumbnails-only and scores-only purges do not
    # need to block video readers or writers.
    if what in ("embeddings", "video", "all"):
        from .infrastructure.resources import artifact_leases
        with artifact_leases.write(owner=lease_owner) as lease:
            result = _purge_targets(what, model_key, lease_owner=lease.owner)
            _vacuum()
            return result

    result = _purge_targets(what, model_key)
    _vacuum()
    return result
