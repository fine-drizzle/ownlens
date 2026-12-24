import numpy as np

from app import search
from conftest import PRIMARY_MODEL, make_tag, make_video, make_video_frame, unit_vec


def test_different_frames_do_not_claim_joint_timestamp(app_db, monkeypatch):
    app_db.set_setting("videos_enabled", "1")
    vid = make_video(app_db, "C:/synthetic/two-moments.mp4")
    make_video_frame(app_db, vid, 2, unit_vec(4, 0))
    make_video_frame(app_db, vid, 20, unit_vec(4, 1))
    a, b = make_tag(app_db, "A"), make_tag(app_db, "B")
    monkeypatch.setattr(search, "_video_frame_tag_scores",
                        lambda model, matrix, tag_id, vids, ts: np.array([1., 0.] if tag_id == a else [0., 1.]))
    result = search.search(media="video", require=[a, b], match_mode="strict", threshold=.5)
    item = result["items"][0]
    assert item["evidence"]["scope"] == "video_contains"
    assert item["evidence"]["filter_kinds"] == ["tags"]
    assert item["evidence"]["jump_ts"] is None
    assert not item["evidence"]["all_filters_at_jump"]


def test_semantic_jump_does_not_claim_video_filters_at_jump(app_db, monkeypatch):
    app_db.set_setting("videos_enabled", "1")
    vid = make_video(app_db, "C:/synthetic/semantic.mp4")
    make_video_frame(app_db, vid, 2, unit_vec(4, 0))
    make_video_frame(app_db, vid, 20, unit_vec(4, 1))
    tag = make_tag(app_db, "At another moment")
    monkeypatch.setattr(search, "_semantic_scores", lambda *args: np.array([1., .1]))
    monkeypatch.setattr(search, "_video_frame_tag_scores", lambda *args: np.array([0., 1.]))
    kwargs = dict(media="video", q="synthetic", match_mode="strict", threshold=.5)
    item = search.search(require=[tag], **kwargs)["items"][0]
    assert item["evidence"]["representative"] == "semantic"
    assert item["evidence"]["jump_ts"] == item["rep_ts"]
    assert not item["evidence"]["all_filters_at_jump"]
    pure = search.search(**kwargs)["items"][0]
    assert pure["evidence"]["scope"] == "sampled_frame"
    assert pure["evidence"]["all_filters_at_jump"]
