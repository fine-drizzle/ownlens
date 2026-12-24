"""Person-count filtering uses RTMPose detections, not face identities."""

import pytest

from app import search
from conftest import make_image, make_video, make_video_frame, unit_vec


def _add_people(db, image_id, count):
    for person_idx in range(count):
        db.execute(
            """INSERT INTO pose_instances
               (image_id, person_idx, bbox, kp2d, desc2d, desc2d_mirror, conf2d,
                quality2d, orientation, orientation_confidence, head_facing,
                head_facing_confidence)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (image_id, person_idx, None, b"kp", b"desc", b"mirror", b"conf",
             0.8, "unknown", 0.0, "unknown", 0.0))


def _add_video_people(db, video_id, ts, count):
    for person_idx in range(count):
        db.execute(
            """INSERT INTO video_pose_instances
               (video_id, ts, person_idx, bbox, kp2d, desc2d, desc2d_mirror, conf2d,
                quality2d, orientation, orientation_confidence, head_facing,
                head_facing_confidence)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (video_id, ts, person_idx, None, b"kp", b"desc", b"mirror", b"conf",
             0.8, "unknown", 0.0, "unknown", 0.0))


def test_person_count_filters_images_and_sampled_video_frames(app_db):
    one = make_image(app_db, "one.jpg", unit_vec(5, 0))
    two = make_image(app_db, "two.jpg", unit_vec(5, 1))
    three = make_image(app_db, "three.jpg", unit_vec(5, 2))
    unindexed = make_image(app_db, "unindexed.jpg", unit_vec(5, 3))
    _add_people(app_db, one, 1)
    _add_people(app_db, two, 2)
    _add_people(app_db, three, 3)

    app_db.set_setting("videos_enabled", "1")
    video_id = make_video(app_db, "changing-count.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(5, 4))
    make_video_frame(app_db, video_id, 2.0, unit_vec(5, 4))
    _add_video_people(app_db, video_id, 1.0, 1)
    _add_video_people(app_db, video_id, 2.0, 3)
    search.invalidate_video_cache()

    assert [item["id"] for item in search.search(media="photo", person_count="1")["items"]] == [one]
    assert [item["id"] for item in search.search(media="photo", person_count="2")["items"]] == [two]
    assert [item["id"] for item in search.search(media="photo", person_count="3+")["items"]] == [three]
    assert unindexed not in {item["id"] for item in search.search(media="photo", person_count="1")["items"]}

    video_result = search.search(media="video", person_count="3+")
    assert [item["video_id"] for item in video_result["items"]] == [video_id]


def test_person_count_rejects_unknown_choice(app_db):
    with pytest.raises(ValueError, match="person_count must be one of"):
        search.search(media="photo", person_count="4")
