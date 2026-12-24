"""S3 — protects the purge boundary (maintenance.py's own docstring:
"never the hand-made label history"). Purging video-derived data must wipe
video_frames but never touch labels/label_events, nor frame_labels/
frame_label_events (legacy/docs/PLAN-FRAME-LABELS.md §2.3: hand-made frame
labels must survive re-indexing exactly like image labels do)."""
import threading
import time

import pytest

from conftest import make_image, make_tag, make_video, make_video_frame, unit_vec

import app.labels as labels
import app.maintenance as maintenance
import app.video as video
from app.infrastructure.resources import ArtifactLeaseManager, artifact_leases

DIM = 8


def test_purge_video_preserves_label_history(app_db):
    tag_id = make_tag(app_db, "tag_purge")
    image_id = make_image(app_db, "img.jpg", unit_vec(DIM, 0))
    labels.record(image_id, tag_id, 1, source="detail")

    video_id = make_video(app_db, "v.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(DIM, 1))
    app_db.execute(
        "INSERT INTO frame_labels(video_id, ts, tag_id, value, source, labeled_at) "
        "VALUES (?,?,?,1,'detail',?)", (video_id, 1.0, tag_id, app_db.now()))
    app_db.execute(
        "INSERT INTO frame_label_events(video_id, ts, tag_id, value, source, created_at) "
        "VALUES (?,?,?,1,'detail',?)", (video_id, 1.0, tag_id, app_db.now()))
    assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 1

    video.purge_video_derived(None)
    maintenance.purge("video")

    assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 0
    row = app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id))[0]
    assert row["value"] == 1
    events = app_db.query(
        "SELECT value FROM label_events WHERE image_id=? AND tag_id=?", (image_id, tag_id))
    assert [e["value"] for e in events] == [1]
    frame_row = app_db.query(
        "SELECT value FROM frame_labels WHERE video_id=? AND ts=? AND tag_id=?",
        (video_id, 1.0, tag_id))
    assert [r["value"] for r in frame_row] == [1]
    frame_events = app_db.query(
        "SELECT value FROM frame_label_events WHERE video_id=? AND tag_id=?", (video_id, tag_id))
    assert [e["value"] for e in frame_events] == [1]


def test_purge_all_preserves_label_history(app_db):
    tag_id = make_tag(app_db, "tag_purge_all")
    image_id = make_image(app_db, "img2.jpg", unit_vec(DIM, 0))
    labels.record(image_id, tag_id, -1, source="batch")

    maintenance.purge("all")

    row = app_db.query(
        "SELECT value FROM labels WHERE image_id=? AND tag_id=?", (image_id, tag_id))[0]
    assert row["value"] == -1
    events = app_db.query(
        "SELECT value FROM label_events WHERE image_id=? AND tag_id=?", (image_id, tag_id))
    assert [e["value"] for e in events] == [-1]


def test_purging_vectors_reopens_the_neighborhood_axes(app_db):
    """The scene/clothing/interaction axes track progress with a per-axis
    "looked at" mark, not with the presence of a vector. Deleting the vectors
    without clearing those marks would leave the axes empty *and* marked done,
    so a rebuild would never refill them."""
    import app.regions as regions

    image_id = make_image(app_db, "img3.jpg", unit_vec(DIM, 0))
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   (app_db.now(), image_id))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, "m", unit_vec(DIM, 0))
    for axis in regions.ALL_AXES:
        regions.mark_indexed(axis, [image_id])
        assert regions.pending_image_rows(axis) == []

    maintenance.purge("embeddings")

    assert app_db.query("SELECT COUNT(*) c FROM region_embeddings")[0]["c"] == 0
    for axis in regions.ALL_AXES:
        assert app_db.query(
            f"SELECT {regions.AXIS_MARK_COLUMN[axis]} m FROM images WHERE id=?",
            (image_id,))[0]["m"] is None


def test_purging_one_model_leaves_the_model_free_axis_alone(app_db):
    """穿著程度 uses no checkpoint, so a per-model purge does not touch its
    vectors — and must not touch its mark either. Reopening it would make a
    finished axis claim it is unbuilt and offer a button that changes nothing.
    """
    import app.regions as regions

    image_id = make_image(app_db, "img4.jpg", unit_vec(DIM, 0))
    app_db.execute("UPDATE images SET pose_indexed_at=? WHERE id=?",
                   (app_db.now(), image_id))
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE, "m",
                  unit_vec(DIM, 0))
    for axis in regions.ALL_AXES:
        regions.mark_indexed(axis, [image_id])

    maintenance.purge("embeddings", model_key="m")

    marks = {axis: app_db.query(
        f"SELECT {regions.AXIS_MARK_COLUMN[axis]} m FROM images WHERE id=?",
        (image_id,))[0]["m"] for axis in regions.ALL_AXES}
    assert marks[regions.AXIS_EXPOSURE] is not None
    assert marks[regions.AXIS_SCENE] is None and marks[regions.AXIS_CLOTHING] is None


def test_purge_reenters_an_external_global_owner(app_db, monkeypatch):
    """The async maintenance route already owns the global lease.

    The synchronous worker must be able to reenter that exact scope while the
    route keeps its lease alive, otherwise a video/all purge deadlocks itself.
    """
    manager = ArtifactLeaseManager()
    monkeypatch.setattr(artifact_leases, "manager", manager)
    video_id = make_video(app_db, "owned-purge.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(DIM, 1))

    outer = artifact_leases.write()
    done = threading.Event()
    result: list[dict] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            result.append(maintenance.purge("video", lease_owner=outer.owner))
        except BaseException as exc:
            errors.append(exc)
        finally:
            app_db.close_current_thread()
            done.set()

    thread = threading.Thread(target=worker, name="maintenance-owner-reentry")
    thread.start()
    try:
        assert done.wait(2), "maintenance purge did not reenter the held global lease"
    finally:
        outer.release()
        thread.join(3)

    assert not thread.is_alive()
    assert not errors, repr(errors)
    assert result == [{"video_frames": 1}]
    assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 0


def test_video_purge_waits_before_counting_frames(app_db, monkeypatch):
    """A queued global purge counts the rows visible after it acquires."""
    manager = ArtifactLeaseManager()
    monkeypatch.setattr(artifact_leases, "manager", manager)
    video_id = make_video(app_db, "contended-purge.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(DIM, 1))

    held = artifact_leases.write()
    done = threading.Event()
    result: list[dict] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            result.append(maintenance.purge("video"))
        except BaseException as exc:
            errors.append(exc)
        finally:
            app_db.close_current_thread()
            done.set()

    thread = threading.Thread(target=worker, name="maintenance-contended")
    thread.start()
    try:
        deadline = time.monotonic() + 2
        while manager.waiting_global_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert manager.waiting_global_count() == 1
        assert not done.is_set()
        assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 1

        # This row is added while the purge is waiting. A pre-lease count
        # would return 1 even though both rows would eventually be deleted.
        make_video_frame(app_db, video_id, 2.0, unit_vec(DIM, 2))
    finally:
        held.release()
        thread.join(3)

    assert not thread.is_alive()
    assert not errors, repr(errors)
    assert result == [{"video_frames": 2}]
    assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 0


@pytest.mark.parametrize("what", ["video", "all"])
def test_http_maintenance_video_purge_completes_with_nested_owner(app_db, api_client,
                                                                   what):
    video_id = make_video(app_db, f"http-{what}.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(DIM, 1))

    response = api_client.post("/api/maintenance/purge", params={"what": what})

    assert response.status_code == 200, response.text
    assert response.json()["video_frames"] == 1
    assert app_db.query("SELECT COUNT(*) c FROM video_frames")[0]["c"] == 0
