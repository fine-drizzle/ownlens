"""Training thresholds shown in the labeling workspace must match backend thresholds.

The "N more labels needed to train" prompt and disabled Train button tell users
how much labeling remains. The UI once hard-coded a total of 40, while the
backend enforces MIN_PER_CLASS per class across photos and video frames combined —
so frame-only labelers saw a stalled progress bar even when training was ready.

Without a frontend build step, the constants are duplicated; this test keeps
them in sync.
"""
import re
from pathlib import Path

from app import classifiers, db

APP_JS = Path(__file__).resolve().parents[1] / "static" / "app.js"


def _js_const(name: str) -> int:
    match = re.search(rf"^const {name} = (\d+);", APP_JS.read_text(encoding="utf-8"),
                      re.MULTILINE)
    assert match, f"static/app.js 找不到 const {name}"
    return int(match.group(1))


def test_frontend_mirrors_the_real_training_thresholds():
    assert _js_const("MIN_PER_CLASS") == classifiers.MIN_PER_CLASS
    assert _js_const("CV_MIN_LABELS") == classifiers.CV_MIN_LABELS


def test_tags_report_frame_label_counts_separately(api_client):
    client = api_client
    tag_id = client.post("/api/tags", json={"name": "beach"}).json()["id"]
    video_id = db.execute(
        "INSERT INTO videos(path, mtime, size) VALUES ('v.mp4', 0, 0)")
    for ts, value in ((1.0, 1), (2.0, 1), (3.0, -1), (4.0, 0)):
        db.execute(
            "INSERT INTO frame_labels(video_id, ts, tag_id, value, source, labeled_at) "
            "VALUES (?,?,?,?,'batch',?)", (video_id, ts, tag_id, value, db.now()))

    tag = next(t for t in client.get("/api/tags").json() if t["id"] == tag_id)

    # Existing field semantics unchanged: photos only.
    assert (tag["n_pos"], tag["n_neg"], tag["n_uncertain"]) == (0, 0, 0)
    assert (tag["n_pos_frames"], tag["n_neg_frames"], tag["n_uncertain_frames"]) == (2, 1, 1)
