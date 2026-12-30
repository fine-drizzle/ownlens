"""Near-duplicate hit-frame deduplication within a single video.

A nearly static shot produces several sampled frames that score equally well,
filling one video's hit list with three or four redundant results. Three
invariants are guarded here:

1. Deduplication compares vectors, not timestamps -- the whole reason this
   exists is to collapse the same scene appearing again minutes later, which
   neither `merge_gap_sec` nor adjacent sampling dedup can catch.
2. Greedy retention compares against *all* kept frames, not just the previous
   one; an unrelated high-scoring frame in between must not let a later
   duplicate slip through.
3. Missing vector means no opinion. Frames absent from `video_frame_matrix`
   receive a zero vector (cosine 0 against everything), so they are always kept
   and never suppress another frame.

Also verifies the default-off behavior: with `dedup_cosine=1.0` or
`vectors=None`, output matches the pre-feature result identically.
"""
import numpy as np

from app import search
from conftest import make_video, make_video_frame, unit_vec


def _normalize(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def _near(base: np.ndarray, other: np.ndarray, amount: float) -> np.ndarray:
    """A frame from the same near-still shot: same content, slightly nudged.

    Built by hand rather than by a model so the cosine is a known number —
    `amount` 0.05 lands at ~0.9988, comfortably above the 0.95 default and
    still not an exact copy.
    """
    return _normalize(np.asarray(base, dtype=np.float64)
                      + amount * np.asarray(other, dtype=np.float64))


# ---------- the greedy pass itself ----------

def test_a_shot_that_scores_well_three_times_survives_as_its_best_frame():
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vectors = np.vstack([_near(base, other, 0.05),      # row 0
                         base,                          # row 1
                         _near(base, other, 0.02),      # row 2
                         other])                        # row 3
    frames = [(1.0, 0.80, 0), (2.0, 0.95, 1), (3.0, 0.85, 2), (4.0, 0.70, 3)]

    kept = search._drop_near_duplicate_hits(frames, vectors, 0.95)

    assert kept == [(2.0, 0.95, 1), (4.0, 0.70, 3)]


def test_a_repeat_is_caught_even_after_an_unrelated_frame_scored_between_them():
    """The whole point of comparing against every kept frame: chaining only to
    the previously kept one would let row 2 through, because the frame directly
    above it in score order is the unrelated one."""
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vectors = np.vstack([base, other, _near(base, other, 0.05)])
    frames = [(1.0, 0.90, 0), (2.0, 0.80, 1), (3.0, 0.70, 2)]

    kept = search._drop_near_duplicate_hits(frames, vectors, 0.95)

    assert [f[2] for f in kept] == [0, 1]


def test_frames_without_a_vector_are_never_called_duplicates():
    """Zero rows are what `_frame_vectors` hands out for a frame the matrix has
    forgotten. Two of them are at cosine 0 from each other and from everything
    else, so all three frames here have to survive."""
    vectors = np.vstack([unit_vec(4, 0),
                         np.zeros(4, dtype=np.float32),
                         np.zeros(4, dtype=np.float32)])
    frames = [(1.0, 0.90, 0), (2.0, 0.80, 1), (3.0, 0.70, 2)]

    kept = search._drop_near_duplicate_hits(frames, vectors, 0.95)

    assert [f[2] for f in kept] == [0, 1, 2]


def test_a_frame_that_only_resembles_the_shot_a_little_stays():
    """De-duplication must not become clustering: below the threshold the two
    frames are different answers and both belong in the list."""
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vectors = np.vstack([base, _near(base, other, 0.5)])   # cosine ~0.894
    frames = [(1.0, 0.90, 0), (2.0, 0.80, 1)]

    kept = search._drop_near_duplicate_hits(frames, vectors, 0.95)

    assert [f[2] for f in kept] == [0, 1]


# ---------- what time-based rules cannot see ----------

def test_the_same_room_three_minutes_later_collapses_into_one_hit():
    """Two frames a whole merge_gap apart stay two segments under every
    time-based rule there is; only the vectors say they are one shot."""
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vids = np.array([7, 7], dtype=np.int64)
    ts = np.array([5.0, 185.0])
    scores = np.array([0.90, 0.88])
    vectors = np.vstack([base, _near(base, other, 0.05)])

    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              vectors=vectors, dedup_cosine=0.95)

    assert hits[7]["frames"] == 1
    assert [s["rep_ts"] for s in hits[7]["segments"]] == [5.0]


def test_de_duplication_removes_whole_segments_not_just_frames():
    """It runs on segments, after they are cut, so what disappears is a whole
    hit — not a frame that then comes back as a one-frame segment of its own."""
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vids = np.array([7, 7, 7], dtype=np.int64)
    ts = np.array([1.0, 100.0, 200.0])
    scores = np.array([0.90, 0.88, 0.86])
    vectors = np.vstack([base, _near(base, other, 0.05), other])

    plain = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5)
    deduped = search._merge_hits(vids, ts, scores, gap=10, top_k=10,
                                 min_score=0.5, vectors=vectors,
                                 dedup_cosine=0.95)

    assert plain[7]["frames"] == 3 and len(plain[7]["segments"]) == 3
    assert deduped[7]["frames"] == 2
    assert [s["rep_ts"] for s in deduped[7]["segments"]] == [1.0, 200.0]


def test_de_duplication_stays_inside_one_video():
    """Two cameras pointed at the same wall are two answers — the user still
    wants both videos back."""
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vids = np.array([7, 9], dtype=np.int64)
    ts = np.array([1.0, 1.0])
    scores = np.array([0.90, 0.88])
    vectors = np.vstack([base, _near(base, other, 0.05)])

    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              vectors=vectors, dedup_cosine=0.95)

    assert set(hits) == {7, 9}
    assert hits[7]["frames"] == 1 and hits[9]["frames"] == 1


def test_a_deduplicated_segment_still_scores_what_its_best_frame_scored():
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vids = np.array([7, 7], dtype=np.int64)
    ts = np.array([1.0, 2.0])
    scores = np.array([0.90, 0.88])
    vectors = np.vstack([base, _near(base, other, 0.05)])

    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              vectors=vectors, dedup_cosine=0.95)

    assert hits[7]["best"] == 0.9
    assert hits[7]["segments"][0]["score"] == 0.9


# ---------- off by default ----------

def test_the_default_leaves_every_hit_exactly_where_it_was():
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vids = np.array([7, 7, 7], dtype=np.int64)
    ts = np.array([1.0, 100.0, 200.0])
    scores = np.array([0.90, 0.88, 0.86])
    vectors = np.vstack([base, _near(base, other, 0.05), base])

    before = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5)

    assert search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              vectors=vectors, dedup_cosine=1.0) == before
    assert search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              vectors=None, dedup_cosine=0.95) == before
    assert before[7]["frames"] == 3 and len(before[7]["segments"]) == 3


# ---------- finding the vector behind a hit ----------

def test_frame_rows_locates_a_frame_and_admits_when_it_cannot(app_db):
    first = make_video(app_db, "a.mp4")
    second = make_video(app_db, "b.mp4")
    make_video_frame(app_db, first, 1.0, unit_vec(4, 0))
    make_video_frame(app_db, first, 2.0, unit_vec(4, 1))
    make_video_frame(app_db, second, 1.0, unit_vec(4, 2))
    search.invalidate_video_cache()

    all_vids, all_ts, _ = search.video_frame_matrix()
    rows = search._frame_rows(
        np.array([first, second, first, first, second + 1], dtype=np.int64),
        np.array([2.0, 1.0, 3.0, 1.5, 1.0]))

    assert rows[0] >= 0 and (int(all_vids[rows[0]]), all_ts[rows[0]]) == (first, 2.0)
    assert rows[1] >= 0 and (int(all_vids[rows[1]]), all_ts[rows[1]]) == (second, 1.0)
    assert rows[2] == -1        # ts past every frame of a video that does exist
    assert rows[3] == -1        # ts between two frames
    assert rows[4] == -1        # no such video


def test_frame_rows_answers_for_an_empty_library(app_db):
    search.invalidate_video_cache()

    rows = search._frame_rows(np.array([1], dtype=np.int64), np.array([1.0]))

    assert rows.tolist() == [-1]


def test_a_frame_the_matrix_has_forgotten_gets_a_zero_vector(app_db):
    video_id = make_video(app_db, "gap.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    search.invalidate_video_cache()

    vectors = search._frame_vectors(
        np.array([video_id, video_id], dtype=np.int64), np.array([1.0, 9.0]))

    assert vectors.shape == (2, 4)
    assert np.array_equal(vectors[0], unit_vec(4, 0))
    assert not vectors[1].any()


def test_a_hit_with_no_vector_survives_de_duplication_end_to_end(app_db):
    """The frames were ranked, then the matrix was rebuilt without one of them.
    That frame must not be deleted from the results by silence."""
    video_id = make_video(app_db, "gap.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(4, 0))
    search.invalidate_video_cache()

    vids = np.array([video_id, video_id], dtype=np.int64)
    ts = np.array([1.0, 60.0])
    vectors = search._frame_vectors(vids, ts)
    hits = search._merge_hits(vids, ts, np.array([0.90, 0.88]), gap=10,
                              top_k=10, min_score=0.5, vectors=vectors,
                              dedup_cosine=0.95)

    assert hits[video_id]["frames"] == 2


def test_a_still_shot_keeps_the_span_the_user_is_about_to_play():
    """De-duplicating loose frames would cut this shot's own segment down to
    the two-second minimum — and a near-still shot is exactly the case this
    feature exists for, so it would shrink the span of every hit it fires on."""
    base, other = unit_vec(4, 0), unit_vec(4, 1)
    vids = np.array([7, 7, 7, 7], dtype=np.int64)
    ts = np.array([10.0, 14.0, 18.0, 22.0])          # one shot, gaps under `gap`
    scores = np.array([0.90, 0.92, 0.89, 0.88])
    vectors = np.vstack([base, _near(base, other, 0.03),
                         _near(base, other, 0.04), _near(base, other, 0.05)])

    hits = search._merge_hits(vids, ts, scores, gap=10, top_k=10, min_score=0.5,
                              vectors=vectors, dedup_cosine=0.95)
    segment = hits[7]["segments"][0]

    assert len(hits[7]["segments"]) == 1
    assert (segment["start"], segment["end"]) == (10.0, 24.0)
    assert segment["rep_ts"] == 14.0                 # the best-scoring frame
    assert hits[7]["frames"] == 4                    # nothing was dropped
