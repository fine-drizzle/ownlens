"""P1-3 — classifiers.py training integration: frame_labels join the same
training matrix as weighted samples (legacy/docs/PLAN-FRAME-LABELS.md §3.1/§3.2).
test_train_baseline.py (S1) already pins the zero-frame-label case
byte-identical to pre-Phase-1 behavior; these tests cover the new
frame-aware behavior on top of that."""
import numpy as np
from conftest import make_image, make_tag, make_video, make_video_frame, unit_vec

import app.classifiers as classifiers
import app.labels as labels

DIM = 8


def test_mixed_image_and_frame_labels_can_train(app_db, no_network_model):
    tag_id = make_tag(app_db, "tag_mixed")
    pos_ids = [make_image(app_db, f"pos{i}.jpg", unit_vec(DIM, i)) for i in range(2)]
    for iid in pos_ids:
        labels.record(iid, tag_id, 1, source="detail")

    video_id = make_video(app_db, "v.mp4")
    for i, ts in enumerate([1.0, 2.0]):
        make_video_frame(app_db, video_id, ts, unit_vec(DIM, i + 2))
        labels.frame_record(video_id, ts, tag_id, -1, source="detail")

    result = classifiers.train(tag_id)

    assert result["ok"] is True
    assert result["n_pos"] == 2 and result["n_neg"] == 2   # 2 image pos + 2 frame neg
    row = app_db.query("SELECT coef FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    assert np.frombuffer(row["coef"], dtype=np.float32).shape == (DIM,)


def test_frame_label_without_matching_video_frame_is_skipped(app_db, no_network_model):
    """A frame_labels row with no matching video_frames row (e.g. left over
    after a sampling-preset change resampled the video) must not crash
    training and must not count toward n_pos/n_neg (legacy/docs/PLAN-FRAME-LABELS.md
    §2.1: unmatched labels are silently skipped, not an error)."""
    tag_id = make_tag(app_db, "tag_orphan_frame")
    pos_ids = [make_image(app_db, f"p{i}.jpg", unit_vec(DIM, i)) for i in range(2)]
    neg_ids = [make_image(app_db, f"n{i}.jpg", unit_vec(DIM, i + 2)) for i in range(2)]
    for iid in pos_ids:
        labels.record(iid, tag_id, 1, source="detail")
    for iid in neg_ids:
        labels.record(iid, tag_id, -1, source="detail")

    video_id = make_video(app_db, "v_orphan.mp4")
    labels.frame_record(video_id, 9.0, tag_id, 1, source="detail")   # no matching video_frames row

    result = classifiers.train(tag_id)

    assert result["ok"] is True
    assert result["n_pos"] == 2 and result["n_neg"] == 2   # orphan frame label not counted


def test_player_source_weighs_frame_labels_more_than_default(app_db, no_network_model, monkeypatch):
    """Verify source weighting in the actual scalar-gate fit, below its cap.

    Raw-embedding coefficients cannot measure a scalar-feature gate. Keep
    splits fixed so different tag IDs do not change the sampled evidence.
    """
    fitted_weights = []
    original_fit = classifiers.LogisticRegression.fit

    def capture_fit(self, *args, **kwargs):
        fitted_weights.append(kwargs["sample_weight"].copy())
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(classifiers.LogisticRegression, "fit", capture_fit)
    monkeypatch.setattr(classifiers, "_assign_splits",
                        lambda tag_id, samples, row: {s.key: "train" for s in samples})

    def build(tag_name: str, source: str) -> tuple[np.ndarray, float]:
        tag_id = make_tag(app_db, tag_name)
        pos_ids = [make_image(app_db, f"{tag_name}_pos{i}.jpg", unit_vec(DIM, i)) for i in range(2)]
        neg_ids = [make_image(app_db, f"{tag_name}_neg{i}.jpg", unit_vec(DIM, i + 2))
                   for i in range(2)]
        for iid in pos_ids:
            labels.record(iid, tag_id, 1, source="detail")
        for iid in neg_ids:
            labels.record(iid, tag_id, -1, source="detail")

        video_id = make_video(app_db, f"{tag_name}.mp4")
        for i in range(4):
            ts = float(i)
            make_video_frame(app_db, video_id, ts, unit_vec(DIM, 0))   # same direction as pos e0
            labels.frame_record(video_id, ts, tag_id, -1, source=source)

        result = classifiers.train(tag_id)
        assert result["ok"] is True
        row = app_db.query(
            "SELECT coef, intercept FROM classifiers WHERE tag_id=?", (tag_id,))[0]
        assert np.frombuffer(row["coef"], dtype=np.float32).shape == (len(classifiers.FEATURE_NAMES),)
        return fitted_weights[-1]

    weights_player = build("tag_player", "player")
    weights_detail = build("tag_detail", "detail")
    assert np.allclose(weights_player[-4:], weights_detail[-4:] * 2)
    assert np.isclose(weights_player[-4:].sum(), classifiers.FRAME_WEIGHT_CAP_PER_VIDEO)
    assert np.allclose(weights_player[:4], weights_detail[:4])


def test_label_count_includes_frame_labels(app_db):
    tag_id = make_tag(app_db, "tag_count")
    image_id = make_image(app_db, "img.jpg", unit_vec(DIM, 0))
    labels.record(image_id, tag_id, 1, source="detail")

    video_id = make_video(app_db, "v_count.mp4")
    make_video_frame(app_db, video_id, 1.0, unit_vec(DIM, 1))
    labels.frame_record(video_id, 1.0, tag_id, -1, source="detail")

    assert classifiers._label_count(tag_id) == 2


def test_label_count_caps_frames_per_video(app_db):
    """A bulk video_all pass must not inflate classifier trust: 12 frame
    labels on one video count as FRAME_WEIGHT_CAP_PER_VIDEO (8), matching
    the training-weight cap."""
    tag_id = make_tag(app_db, "tag_cap")
    video_id = make_video(app_db, "v_cap.mp4")
    for i in range(12):
        labels.frame_record(video_id, float(i), tag_id, 1, source="video_all")

    assert classifiers._label_count(tag_id) == 8
