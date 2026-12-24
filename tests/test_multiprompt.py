"""V3-1 — multi-prompt zero-shot: each sentence embedded and scored
independently, combined by per-image max BEFORE the percentile rank (not
after — see legacy/docs/PLAN-LABELING-V3.md §V3-1)."""
import numpy as np
from conftest import make_image, make_tag, unit_vec

import app.classifiers as classifiers

DIM = 8


def test_multi_prompt_scores_by_max_not_average(app_db, monkeypatch):
    import app.models as models

    tag_id = make_tag(app_db, "服裝", prompt=None)
    app_db.execute("UPDATE tags SET prompts=? WHERE id=?",
                    ('["red dress", "blue uniform"]', tag_id))

    p1, p2 = unit_vec(DIM, 0), unit_vec(DIM, 1)
    vecs = {"red dress": p1, "blue uniform": p2}
    monkeypatch.setattr(models, "embed_text", lambda model, text: vecs[text])

    # img_strong: near-perfect match to sentence 1, zero to sentence 2 ->
    # max=1.0, avg=0.5. img_moderate: middling match to BOTH -> max=0.6,
    # avg=0.6. Under (correct) max-combination img_strong outranks
    # img_moderate; under averaging the ranking would flip — this is what
    # actually distinguishes max-combination from averaging, not merely
    # "both beat an unrelated filler" (which either scheme would satisfy).
    img_strong = make_image(app_db, "strong.jpg", p1)
    img_moderate = make_image(app_db, "moderate.jpg", 0.6 * p1 + 0.6 * p2)
    img_filler = make_image(app_db, "filler.jpg", unit_vec(DIM, 3))

    classifiers.rescore(tag_id)

    scores = {r["image_id"]: r["score"] for r in app_db.query(
        "SELECT image_id, score FROM scores WHERE tag_id=?", (tag_id,))}
    assert scores[img_strong] > scores[img_moderate] > scores[img_filler]


def test_prompts_api_roundtrip_and_clear(app_db, api_client):
    r = api_client.post("/api/tags", json={
        "name": "細分服裝", "prompts": ["red dress", " blue uniform ", "", "  "]})
    tag_id = r.json()["id"]

    got = next(t for t in api_client.get("/api/tags").json() if t["id"] == tag_id)
    assert got["prompts"] == ["red dress", "blue uniform"]   # blanks dropped, trimmed

    # omitted -> unchanged
    api_client.patch(f"/api/tags/{tag_id}", json={"name": "細分服裝2"})
    got = next(t for t in api_client.get("/api/tags").json() if t["id"] == tag_id)
    assert got["prompts"] == ["red dress", "blue uniform"]

    # explicit [] -> clears back to prompt/name fallback
    api_client.patch(f"/api/tags/{tag_id}", json={"prompts": []})
    got = next(t for t in api_client.get("/api/tags").json() if t["id"] == tag_id)
    assert got["prompts"] == []


def test_existing_tag_without_prompts_unaffected(app_db, monkeypatch):
    """Regression guard: a tag created before this feature (prompts NULL)
    must keep using the legacy prompt-or-name single-sentence path."""
    import app.models as models

    tag_id = make_tag(app_db, "夜景", prompt="night scene")
    calls = []
    monkeypatch.setattr(models, "embed_text",
                        lambda model, text: (calls.append(text), unit_vec(DIM, 0))[1])
    make_image(app_db, "a.jpg", unit_vec(DIM, 0))

    classifiers.rescore(tag_id)

    assert calls == ["night scene"]
