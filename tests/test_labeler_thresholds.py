"""標記工作台顯示的門檻,必須是後端真的在用的門檻。

介面上那句「還差 N 張才能訓練」以及被 disable 的訓練鈕,是使用者判斷「我還要
標多久」的唯一依據。它曾經寫死 40 張總數 —— 但 classifiers 的硬門檻是
每一類各 MIN_PER_CLASS 張,而且照片與影片幀一起算。結果是:標了一整輪影片幀
的人看著進度條完全不動,訓練鈕永遠灰的,後端其實早就可以訓練了。

前端沒有建置步驟,兩邊的常數只能各寫一份;這個測試負責讓它們不要各走各的。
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

    # 既有欄位的語意不變:只算照片。
    assert (tag["n_pos"], tag["n_neg"], tag["n_uncertain"]) == (0, 0, 0)
    assert (tag["n_pos_frames"], tag["n_neg_frames"], tag["n_uncertain_frames"]) == (2, 1, 1)
