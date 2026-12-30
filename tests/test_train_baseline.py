"""Pure-image fitting stays deterministic across repeated v2 gate training.

The old v1 coefficient snapshot included self-matches in the prototype
features. Reusing it would require restoring the bias that v2 removes.
"""

import numpy as np
from conftest import make_image, make_tag, unit_vec

import app.classifiers as classifiers

DIM = 16


def test_image_only_gate_retraining_preserves_split_and_predictions(app_db, no_network_model):
    tag_id = make_tag(app_db, "baseline_tag")
    pos_ids = [make_image(app_db, f"pos{i}.jpg", unit_vec(DIM, i)) for i in range(2)]
    neg_ids = [make_image(app_db, f"neg{i}.jpg", unit_vec(DIM, i + 2)) for i in range(2)]
    for iid in pos_ids:
        app_db.execute(
            "INSERT OR REPLACE INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,1,?)",
            (iid, tag_id, app_db.now()))
    for iid in neg_ids:
        app_db.execute(
            "INSERT OR REPLACE INTO labels(image_id, tag_id, value, labeled_at) VALUES (?,?,-1,?)",
            (iid, tag_id, app_db.now()))

    result = classifiers.train(tag_id)

    assert result["ok"] is True
    assert result["n_pos"] == 2 and result["n_neg"] == 2

    row = app_db.query("SELECT coef, intercept FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    coef = np.frombuffer(row["coef"], dtype=np.float32)
    assert coef.shape == (len(classifiers.FEATURE_NAMES),)
    assignment = app_db.query("SELECT split_assignment FROM classifiers WHERE tag_id=?", (tag_id,))[0][0]
    before_scores = [tuple(r) for r in app_db.query("SELECT image_id,score FROM scores WHERE tag_id=? ORDER BY image_id", (tag_id,))]
    again = classifiers.train(tag_id)
    after = app_db.query("SELECT coef,intercept,split_assignment FROM classifiers WHERE tag_id=?", (tag_id,))[0]
    assert after["coef"] == row["coef"] and after["intercept"] == row["intercept"]
    assert after["split_assignment"] == assignment
    assert [tuple(r) for r in app_db.query("SELECT image_id,score FROM scores WHERE tag_id=? ORDER BY image_id", (tag_id,))] == before_scores
    assert not result["auto_label_allowed"] and not again["auto_label_allowed"]
