"""Every axis must be wired everywhere, or it is wired nowhere useful.

Adding a direction to the visual neighborhood means touching five places: the
axis list, its progress mark, its wording, the ranking dispatch and the HTTP
surface. Miss one and the failure is quiet — a weight that is silently ignored,
an index that reports itself unbuilt forever, or a KeyError on one query shape
that no test happens to use.

These tests are deliberately mechanical: they read the registries and check
they agree with each other, so a new axis fails here first rather than in the
one code path someone forgot.
"""
import inspect

from app import main, regions, search
from tests.conftest import insert_pose_instance, make_image, unit_vec

DIM = 512


def test_every_region_axis_has_a_mark_column_that_exists(app_db):
    columns = {r[1] for r in app_db.query("PRAGMA table_info(images)")}
    for axis in regions.ALL_AXES:
        assert axis in regions.AXIS_MARK_COLUMN, axis
        assert regions.AXIS_MARK_COLUMN[axis] in columns, axis


def test_every_region_axis_can_say_what_it_is(app_db):
    """reach() needs the wording; without it a finished-but-empty axis raises
    instead of explaining itself."""
    for axis in regions.ALL_AXES:
        assert axis in regions.AXIS_REACH_WORDING, axis
        info = regions.reach(axis, 0)
        assert info["state"] in ("unbuilt", "empty", "narrow", "ready")
        assert info["text"]


def test_every_region_axis_can_be_queued_and_counted(app_db):
    for axis in regions.ALL_AXES:
        assert regions.pending_image_rows(axis) == []
        assert regions.axis_done_count(axis) == 0


def test_every_neighborhood_axis_answers_instead_of_raising(app_db):
    """The dispatch chain in neighborhood() is an if/elif ladder with a final
    `else`. An axis missing from it does not error — it silently becomes
    whatever the `else` branch computes."""
    image_id = make_image(app_db, "a.jpg", unit_vec(DIM, 0))
    other = make_image(app_db, "b.jpg", unit_vec(DIM, 1))
    insert_pose_instance(app_db, image_id)
    insert_pose_instance(app_db, other)
    search.invalidate_embedding_cache()
    search.invalidate_region_cache()

    for axis in search.NEIGHBORHOOD_AXES:
        out = search.neighborhood(image_id, {axis: 1.0})
        assert axis in out["axes"], axis
        # Either it ranked, or it said why not — never both silent.
        assert out["axes"][axis]["available"] or out["warnings"] or out["message"]


def test_every_neighborhood_axis_is_reachable_over_http():
    """A weight nobody can send is a weight nobody has."""
    params = inspect.signature(main.neighborhood).parameters
    for axis in search.NEIGHBORHOOD_AXES:
        assert f"w_{axis}" in params, axis
        assert f"mode_{axis}" in params, axis


def test_the_http_surface_invents_no_axes():
    """The mirror: a `w_something` with no axis behind it would be accepted and
    then dropped on the floor by neighborhood()'s own filter."""
    params = inspect.signature(main.neighborhood).parameters
    weights = {name[2:] for name in params if name.startswith("w_")}
    modes = {name[5:] for name in params if name.startswith("mode_")}
    assert weights == set(search.NEIGHBORHOOD_AXES)
    assert modes == set(search.NEIGHBORHOOD_AXES)
