"""/api/tags 的「符合張數」(n_matching / n_matching_threshold)。

這個數字只算照片:影片幀的分數是查詢時才算的,scores 表裡沒有它們。「還沒打分」
必須回 null 而不是 0 —— 兩者在畫面上長得一樣,但意思天差地遠。
"""
from conftest import make_image, make_tag, unit_vec

import app.search as search


def _tag(body, name):
    return next(t for t in body if t["name"] == name)


def _score(app_db, image_id, tag_id, value):
    app_db.execute("INSERT INTO scores(image_id, tag_id, score) VALUES (?,?,?)",
                   (image_id, tag_id, value))


def _ready_gate(app_db, tag_id: int, threshold: float) -> None:
    """一列「可用」的校準 gate。

    ``classifiers._gate_row_is_usable()`` 檢查的每一項都要對得上,少一項
    ``gate_threshold()`` 就會回 None、測試會靜悄悄地退回通用門檻而看似通過:
    schema/狀態/CLIP 模型/DINO 模型鍵都要相符,coef 與標準化參數的長度也要等於
    ``FEATURE_NAMES``。``coef``/``intercept`` 則是 NOT NULL 的舊欄位(見 db.py 的
    schema 註解:純粹是儲存相容的空殼),塞合法值即可。
    """
    import numpy as np

    import app.classifiers as classifiers
    import app.models as models
    import app.visual_model as visual_model

    width = len(classifiers.FEATURE_NAMES)
    blob = np.zeros(width, dtype=np.float32).tobytes()
    app_db.execute(
        "INSERT INTO classifiers(tag_id, coef, intercept, model, trained_at, "
        "n_pos, n_neg, cv_score, feature_schema, feature_mean, feature_std, "
        "dino_model_key, gate_threshold, gate_status) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (tag_id, blob, 0.0, models.primary_model(), app_db.now(), 5, 5, 0.9,
         classifiers.FEATURE_SCHEMA, blob, np.ones(width, dtype=np.float32).tobytes(),
         visual_model.active_key(), threshold, "ready"))
    # 前提沒成立就直接說出來,不要讓測試在「退回通用門檻」的狀態下假通過。
    assert classifiers.gate_threshold(tag_id) == threshold


def test_counts_photos_at_or_above_the_threshold(api_client, app_db):
    tag_id = make_tag(app_db, "counted")
    app_db.set_setting("match_threshold", "0.5")
    above = make_image(app_db, "hi.jpg", unit_vec(4, 0))
    exact = make_image(app_db, "eq.jpg", unit_vec(4, 1))
    below = make_image(app_db, "lo.jpg", unit_vec(4, 2))
    _score(app_db, above, tag_id, 0.9)
    _score(app_db, exact, tag_id, 0.5)      # 等於門檻要算進去
    _score(app_db, below, tag_id, 0.49)

    t = _tag(api_client.get("/api/tags").json(), "counted")

    assert t["n_matching"] == 2
    assert t["n_matching_threshold"] == 0.5


def test_null_when_the_tag_has_no_scores_at_all(api_client, app_db):
    """「還沒打分」不是「零張符合」。"""
    make_tag(app_db, "unscored")
    make_image(app_db, "any.jpg", unit_vec(4, 0))

    t = _tag(api_client.get("/api/tags").json(), "unscored")

    assert t["n_matching"] is None
    assert t["n_matching_threshold"] is None


def test_zero_is_reported_when_scored_but_nothing_matches(api_client, app_db):
    tag_id = make_tag(app_db, "all_below")
    app_db.set_setting("match_threshold", "0.8")
    image_id = make_image(app_db, "weak.jpg", unit_vec(4, 0))
    _score(app_db, image_id, tag_id, 0.1)

    t = _tag(api_client.get("/api/tags").json(), "all_below")

    assert t["n_matching"] == 0


def test_default_threshold_is_the_search_default(api_client, app_db):
    """沒有設定過 match_threshold 時,跟 /api/search 用的是同一個預設。"""
    tag_id = make_tag(app_db, "default_thr")
    image_id = make_image(app_db, "d.jpg", unit_vec(4, 0))
    _score(app_db, image_id, tag_id, 1.0)

    t = _tag(api_client.get("/api/tags").json(), "default_thr")

    assert t["n_matching_threshold"] == search.DEFAULT_THRESHOLD


def test_calibrated_gate_threshold_wins_over_the_setting(api_client, app_db):
    """校準過的 gate 門檻優先於通用設定值。"""
    tag_id = make_tag(app_db, "gated")
    _ready_gate(app_db, tag_id, threshold=0.9)
    app_db.set_setting("match_threshold", "0.1")
    hi = make_image(app_db, "g_hi.jpg", unit_vec(4, 0))
    lo = make_image(app_db, "g_lo.jpg", unit_vec(4, 1))
    _score(app_db, hi, tag_id, 0.95)
    _score(app_db, lo, tag_id, 0.5)

    t = _tag(api_client.get("/api/tags").json(), "gated")

    assert t["n_matching_threshold"] == 0.9
    assert t["n_matching"] == 1     # 0.5 那張沒過校準門檻
