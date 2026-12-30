"""`db.now()` must hand out strictly increasing stamps.

Every "did the upstream index run again after this mark?" check compares two
`db.now()` strings with a strict `<` (`regions._stale_sql`,
`regions.pending_image_rows`, `nudenet_index.pending_images`, the pose job's
`_PENDING_IMAGES_SQL`, `regions.frame_scan_current_sql`). On Windows, Python
3.12 — the Python the installer ships and CI runs — reads a clock that moves
every 15.6 ms, so two marks in one tick used to come out equal and a NudeNet
re-run read as "not newer". These tests freeze `app.db`'s clock, so they show
that tick on any Python, 3.14's 100 ns clock included.
"""
import threading
from datetime import datetime, timedelta, timezone

import pytest

from app import db, nudenet_index, regions
from tests.test_clothing_axis import STANDING, _cloth_image, _kp, _person

INSTANT = datetime(2026, 10, 21, 12, 0, 0, 500000, tzinfo=timezone.utc)
ONE_US = timedelta(microseconds=1)


@pytest.fixture
def frozen_clock(monkeypatch):
    """A clock that never moves unless the test moves it."""
    class Clock(datetime):
        instant = INSTANT

        @classmethod
        def now(cls, tz=None):
            return cls.instant.astimezone(tz)

    monkeypatch.setattr(db, "datetime", Clock)
    monkeypatch.setattr(db, "_last_now", None)
    return Clock


def test_stamps_from_one_clock_tick_still_come_out_in_order(frozen_clock):
    stamps = [db.now() for _ in range(3)]

    assert stamps[0] == INSTANT.isoformat()
    assert stamps == sorted(stamps) and len(set(stamps)) == 3   # SQL compares as text
    assert datetime.fromisoformat(stamps[1]) - datetime.fromisoformat(stamps[0]) == ONE_US


def test_a_nudge_onto_a_whole_second_still_sorts_as_text(frozen_clock):
    """isoformat() drops the fraction at .000000 — the text order must hold."""
    frozen_clock.instant = INSTANT.replace(microsecond=999999)
    stamps = [db.now() for _ in range(3)]

    assert stamps[1] == INSTANT.replace(second=1, microsecond=0).isoformat()
    assert stamps == sorted(stamps) and len(set(stamps)) == 3


def test_a_clock_that_steps_back_cannot_reorder_stamps(frozen_clock):
    first = db.now()
    frozen_clock.instant = INSTANT - timedelta(seconds=1)

    assert db.now() > first


def test_the_clock_takes_over_again_once_it_moves_past_the_nudges(frozen_clock):
    for _ in range(5):
        db.now()
    frozen_clock.instant = INSTANT + timedelta(seconds=1)

    assert db.now() == (INSTANT + timedelta(seconds=1)).isoformat()


def test_threads_writing_in_one_tick_never_share_a_stamp(frozen_clock):
    stamps: list[str] = []

    def write():
        for _ in range(500):
            stamps.append(db.now())

    workers = [threading.Thread(target=write) for _ in range(8)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    assert len(set(stamps)) == len(stamps) == 4000


def test_a_nudenet_rerun_in_the_same_tick_reopens_the_axis(app_db, frozen_clock):
    """NudeNet and visual axes run in parallel lanes: if an axis marks an image
    done and NudeNet finishes re-running on the same clock tick, the axis must
    still be requeued (previously equal timestamps failed `<`, leaving stale boxes)."""
    image_id = _cloth_image(app_db, "same-tick.jpg")
    _person(app_db, image_id, _kp(**STANDING))
    regions.mark_indexed(regions.AXIS_CLOTHING, [image_id])
    assert regions.pending_image_rows(regions.AXIS_CLOTHING) == []

    nudenet_index._mark_image(image_id)

    assert [r["id"] for r in regions.pending_image_rows(regions.AXIS_CLOTHING)] == [image_id]


def test_an_axis_mark_in_the_same_tick_after_nudenet_stands(app_db, frozen_clock):
    """Reverse case: the axis reads boxes and marks completion after NudeNet in
    the same tick, so it counts as done — the comparison cannot simply become `<=`."""
    image_id = _cloth_image(app_db, "same-tick-after.jpg")
    _person(app_db, image_id, _kp(**STANDING))
    nudenet_index._mark_image(image_id)

    regions.mark_indexed(regions.AXIS_CLOTHING, [image_id])

    assert regions.pending_image_rows(regions.AXIS_CLOTHING) == []
