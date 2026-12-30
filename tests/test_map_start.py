"""media_views.pick_map_start — the explore map's starting point: the most recently viewed
media that has people in it (falling back to the most recently added photo).

"Has people" is the same rule as the pose arm of the map (a pose instance whose
quality2d passes pose.strictness_params(...)["min_quality"]), so the start is
always one where that arm answers.
"""
import numpy as np
import pytest

from app import media_views, pose
from tests.conftest import insert_pose_instance, make_image, make_video, unit_vec

DIM = 8
# Fixed thresholds so a local pose_config.yaml cannot move these tests.
MIN_Q = {"嚴": 0.5, "寬": 0.2}


@pytest.fixture(autouse=True)
def fixed_strictness(monkeypatch):
    monkeypatch.setattr(pose, "strictness_params",
                        lambda name=None: {"min_quality": MIN_Q.get(name, 0.2)})


def _image(db, path, *, quality=None, indexed_at=None, missing=0):
    """quality=None -> no pose rows (a landscape)."""
    image_id = make_image(db, path, unit_vec(DIM, 0))
    if indexed_at is not None:
        db.execute("UPDATE images SET indexed_at=? WHERE id=?", (indexed_at, image_id))
    if missing:
        db.execute("UPDATE images SET missing=1 WHERE id=?", (image_id,))
    if quality is not None:
        insert_pose_instance(db, image_id, quality=quality)
    return image_id


def _view(db, media, media_id, created_at, *, ts=None, dwell_ms=None):
    db.execute(
        "INSERT INTO media_views(media, media_id, ts, dwell_ms, source, created_at) "
        "VALUES (?,?,?,?,?,?)", (media, media_id, ts, dwell_ms, "test", created_at))


def _video_person(db, video_id, ts, quality=0.8, person_idx=0):
    zeros = np.zeros(4, dtype=np.float32).tobytes()
    db.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,?)",
        (video_id, ts, person_idx, zeros, zeros, zeros, zeros, quality))


def test_newer_viewed_photo_with_people_beats_older_one(app_db):
    old = _image(app_db, "C:/pics/old.jpg", quality=0.9)
    new = _image(app_db, "C:/pics/new.jpg", quality=0.9)
    _view(app_db, "image", old, "2026-01-01T00:00:00")
    _view(app_db, "image", new, "2026-01-02T00:00:00")

    out = media_views.pick_map_start("寬")

    assert out["center"] == {"type": "image", "id": new, "name": "new.jpg"}
    assert out["source"] == "viewed"
    assert out["persons"] == 1
    assert out["viewed_at"] == "2026-01-02T00:00:00"


def test_name_is_the_basename_for_windows_and_posix_paths(app_db):
    win = _image(app_db, "D:\\photos\\sub\\win.jpg", quality=0.9)
    _view(app_db, "image", win, "2026-01-01T00:00:00")
    assert media_views.pick_map_start("寬")["center"]["name"] == "win.jpg"


def test_persons_counts_every_person_over_the_threshold(app_db):
    img = _image(app_db, "a.jpg")
    insert_pose_instance(app_db, img, quality=0.9, person_idx=0)
    insert_pose_instance(app_db, img, quality=0.5, person_idx=1)
    insert_pose_instance(app_db, img, quality=0.05, person_idx=2)   # below loose threshold
    _view(app_db, "image", img, "2026-01-01T00:00:00")
    assert media_views.pick_map_start("寬")["persons"] == 2


def test_viewed_photo_without_people_is_skipped(app_db):
    people = _image(app_db, "people.jpg", quality=0.9)
    landscape = _image(app_db, "landscape.jpg", quality=None)
    _view(app_db, "image", people, "2026-01-01T00:00:00")
    _view(app_db, "image", landscape, "2026-01-02T00:00:00")   # newer, but nobody in it

    out = media_views.pick_map_start("寬")

    assert out["center"]["id"] == people
    assert out["source"] == "viewed"


def test_low_quality_pose_below_threshold_is_skipped(app_db):
    good = _image(app_db, "good.jpg", quality=0.9)
    weak = _image(app_db, "weak.jpg", quality=0.1)
    _view(app_db, "image", good, "2026-01-01T00:00:00")
    _view(app_db, "image", weak, "2026-01-02T00:00:00")

    assert media_views.pick_map_start("寬")["center"]["id"] == good


def test_threshold_follows_strictness(app_db):
    mid = _image(app_db, "mid.jpg", quality=0.3)       # passes loose (0.2), fails strict (0.5)
    _view(app_db, "image", mid, "2026-01-01T00:00:00")

    assert media_views.pick_map_start("寬")["center"]["id"] == mid
    # Strict finds nothing viewed, and nothing added either.
    strict = media_views.pick_map_start("嚴")
    assert strict["center"] is None and strict["source"] is None


def test_quality_exactly_at_threshold_counts(app_db):
    edge = _image(app_db, "edge.jpg", quality=0.2)
    _view(app_db, "image", edge, "2026-01-01T00:00:00")
    assert media_views.pick_map_start("寬")["center"]["id"] == edge


def test_missing_images_are_skipped(app_db):
    ok = _image(app_db, "ok.jpg", quality=0.9)
    gone = _image(app_db, "gone.jpg", quality=0.9, missing=1)
    _view(app_db, "image", ok, "2026-01-01T00:00:00")
    _view(app_db, "image", gone, "2026-01-02T00:00:00")

    assert media_views.pick_map_start("寬")["center"]["id"] == ok


def test_video_frame_nearest_the_representative_ts_is_chosen(app_db):
    video = make_video(app_db, "C:/vids/clip.mp4")
    for ts in (1.0, 10.0, 20.0):
        _video_person(app_db, video, ts)
    # Two opens: the long dwell was at 18s (rep_ts); the later one at 2s is shorter.
    _view(app_db, "video", video, "2026-01-01T00:00:00", ts=18.0, dwell_ms=60000)
    _view(app_db, "video", video, "2026-01-01T00:05:00", ts=2.0, dwell_ms=1000)

    out = media_views.pick_map_start("寬")

    assert out["center"] == {"type": "video", "video_id": video, "ts": 20.0,
                             "name": "clip.mp4"}
    assert out["source"] == "viewed" and out["persons"] == 1


def test_video_frame_persons_counts_people_in_that_frame(app_db):
    video = make_video(app_db, "v.mp4")
    _video_person(app_db, video, 5.0, person_idx=0)
    _video_person(app_db, video, 5.0, person_idx=1)
    _video_person(app_db, video, 5.0, person_idx=2, quality=0.01)
    _view(app_db, "video", video, "2026-01-01T00:00:00", ts=5.0, dwell_ms=10)
    assert media_views.pick_map_start("寬")["persons"] == 2


def test_video_with_no_rep_ts_starts_from_the_beginning(app_db):
    video = make_video(app_db, "v.mp4")
    for ts in (7.0, 3.0, 30.0):
        _video_person(app_db, video, ts)
    _view(app_db, "video", video, "2026-01-01T00:00:00")     # ts NULL

    assert media_views.pick_map_start("寬")["center"]["ts"] == 3.0


def test_reference_frame_is_never_the_start(app_db):
    video = make_video(app_db, "v.mp4")
    for ts in (5.0, 6.0, 40.0):
        _video_person(app_db, video, ts)
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video, 5.0, app_db.now()))
    _view(app_db, "video", video, "2026-01-01T00:00:00", ts=5.0, dwell_ms=10)

    assert media_views.pick_map_start("寬")["center"]["ts"] == 6.0


def test_video_whose_only_people_frame_is_a_reference_falls_through(app_db):
    video = make_video(app_db, "v.mp4")
    _video_person(app_db, video, 5.0)
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video, 5.0, app_db.now()))
    photo = _image(app_db, "older.jpg", quality=0.9)
    _view(app_db, "image", photo, "2026-01-01T00:00:00")
    _view(app_db, "video", video, "2026-01-02T00:00:00", ts=5.0, dwell_ms=10)

    out = media_views.pick_map_start("寬")
    assert out["center"]["type"] == "image" and out["center"]["id"] == photo


def test_recency_is_interleaved_across_photos_and_videos(app_db):
    photo = _image(app_db, "p.jpg", quality=0.9)
    video = make_video(app_db, "v.mp4")
    _video_person(app_db, video, 1.0)
    _view(app_db, "video", video, "2026-01-01T00:00:00", ts=1.0, dwell_ms=10)
    _view(app_db, "image", photo, "2026-01-02T00:00:00")

    assert media_views.pick_map_start("寬")["center"]["type"] == "image"

    _view(app_db, "video", video, "2026-01-03T00:00:00", ts=1.0, dwell_ms=10)
    assert media_views.pick_map_start("寬")["center"]["type"] == "video"


def test_falls_back_to_most_recently_added_photo_with_people(app_db):
    older = _image(app_db, "older.jpg", quality=0.9, indexed_at="2026-01-01T00:00:00")
    newer = _image(app_db, "newer.jpg", quality=0.9, indexed_at="2026-02-01T00:00:00")
    # Newest of all has nobody in it, and a newer one is not indexed with a weak pose.
    _image(app_db, "newest_landscape.jpg", quality=None, indexed_at="2026-03-01T00:00:00")
    _image(app_db, "newest_weak.jpg", quality=0.01, indexed_at="2026-04-01T00:00:00")
    # A viewed landscape does not count as "viewed with people".
    landscape = _image(app_db, "viewed_landscape.jpg", quality=None)
    _view(app_db, "image", landscape, "2026-05-01T00:00:00")

    out = media_views.pick_map_start("寬")

    assert out["center"] == {"type": "image", "id": newer, "name": "newer.jpg"}
    assert out["source"] == "added"
    assert out["persons"] == 1
    assert "viewed_at" not in out
    assert older != newer


def test_fallback_skips_missing_images(app_db):
    ok = _image(app_db, "ok.jpg", quality=0.9, indexed_at="2026-01-01T00:00:00")
    _image(app_db, "gone.jpg", quality=0.9, indexed_at="2026-02-01T00:00:00", missing=1)
    assert media_views.pick_map_start("寬")["center"]["id"] == ok


def test_empty_library_returns_a_message(app_db):
    out = media_views.pick_map_start("寬")
    assert out["center"] is None
    assert out["source"] is None
    assert out["persons"] == 0
    assert isinstance(out["message"], str) and out["message"]


def test_library_with_photos_but_nobody_in_them_returns_message(app_db):
    _image(app_db, "a.jpg", quality=None)
    out = media_views.pick_map_start(None)
    assert out["center"] is None and out["source"] is None and out["message"]


def test_unknown_strictness_name_uses_the_default_threshold(app_db):
    img = _image(app_db, "a.jpg", quality=0.3)
    _view(app_db, "image", img, "2026-01-01T00:00:00")
    assert media_views.pick_map_start("no-such-level")["center"]["id"] == img


# ---- HTTP ----

def test_start_route_returns_the_picked_center(api_client, app_db):
    img = _image(app_db, "C:/pics/hello.jpg", quality=0.9)
    _view(app_db, "image", img, "2026-01-01T00:00:00")

    r = api_client.get("/api/neighborhood/start")

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["center"] == {"type": "image", "id": img, "name": "hello.jpg"}
    assert body["source"] == "viewed"


def test_start_route_is_not_swallowed_by_the_image_id_route(api_client):
    r = api_client.get("/api/neighborhood/start")
    assert r.status_code == 200
    assert r.json()["center"] is None


def test_start_route_passes_strictness_through(api_client, app_db):
    img = _image(app_db, "a.jpg", quality=0.3)
    _view(app_db, "image", img, "2026-01-01T00:00:00")

    assert api_client.get("/api/neighborhood/start").json()["center"]["id"] == img
    strict = api_client.get("/api/neighborhood/start", params={"strictness": "嚴"}).json()
    assert strict["center"] is None
