"""S-Z1 — captures today's single-prompt zero-shot formula in
classifiers.rescore() (prompt-or-name -> one embed_text call -> percentile
rank). legacy/docs/PLAN-LABELING-V3.md §V3-1 replaces this with a multi-prompt
max-then-percentile version; for any tag that does NOT set the new
`prompts` list this must stay byte-for-byte identical (the fallback chain
prompts -> prompt -> name collapses to today's single-prompt path)."""
import numpy as np
from conftest import make_image, make_tag, unit_vec

import app.classifiers as classifiers
import app.util as util

DIM = 8


def test_single_prompt_zeroshot_matches_percentile_formula(app_db, monkeypatch):
    import app.models as models

    tag_id = make_tag(app_db, "夜景", prompt="night scene")
    text_vec = unit_vec(DIM, 0)
    monkeypatch.setattr(models, "embed_text", lambda model, text: text_vec)

    ids = [make_image(app_db, f"img{i}.jpg", unit_vec(DIM, i % DIM), mtime=float(i))
           for i in range(5)]

    n = classifiers.rescore(tag_id)

    assert n == 5
    matrix = np.vstack([unit_vec(DIM, i % DIM) for i in range(5)])
    expected = util.percentile_rank(matrix @ text_vec)
    got = {r["image_id"]: r["score"] for r in app_db.query(
        "SELECT image_id, score FROM scores WHERE tag_id=?", (tag_id,))}
    for iid, e in zip(ids, expected):
        assert abs(got[iid] - e) < 1e-6


def test_prompt_falls_back_to_name_when_unset(app_db, monkeypatch):
    import app.models as models

    tag_id = make_tag(app_db, "夜景")   # no prompt set
    calls = []

    def fake_embed(model, text):
        calls.append(text)
        return unit_vec(DIM, 1)

    monkeypatch.setattr(models, "embed_text", fake_embed)
    make_image(app_db, "a.jpg", unit_vec(DIM, 1))

    classifiers.rescore(tag_id)

    assert calls == ["夜景"]   # prompt is NULL -> falls back to tag name
