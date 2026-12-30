"""Text-seeded tag initialization (classifiers.seed_candidates / POST
/api/tags/{id}/seed) and the prompt-language warning (classifiers.
prompt_language_warning): an English-only primary model (ViT-B-32) uses
LAION's CLIP tokenizer, so a CJK-only prompt (e.g. Chinese) silently
produces a near-meaningless zero-shot ranking. Together these two features
let a brand-new tag get a first batch of positives/negatives from one
prompt-similarity grid instead of one-by-one from the usual labeling queue.
"""
import json

import numpy as np
from conftest import make_image, make_tag, unit_vec

import app.classifiers as classifiers
import app.labels as labels
import app.models as models

DIM = 8


def _make_tag_with_prompts(db_mod, name: str, prompts: list[str],
                           feature_space: str = "semantic", kind: str = "binary") -> int:
    return db_mod.execute(
        "INSERT INTO tags(name, group_name, parent_id, feature_space, kind, prompt, "
        "prompts, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (name, None, None, feature_space, kind, None,
         json.dumps(prompts, ensure_ascii=False), db_mod.now()))


# ---------- classifiers.prompt_language_warning ----------

def test_prompt_warning_cjk_only_with_english_primary(app_db):
    tag_id = _make_tag_with_prompts(app_db, "旗袍", ["一件旗袍"])
    app_db.set_setting("enabled_models", "ViT-B-32")
    app_db.set_setting("primary_model", "ViT-B-32")
    tag = app_db.query("SELECT * FROM tags WHERE id=?", (tag_id,))[0]

    warning = classifiers.prompt_language_warning(tag)

    assert warning is not None
    assert warning["code"] == "prompt_language_unsupported"
    assert warning["primary_model"] == "ViT-B-32"
    assert warning["suggested_model"] == "SigLIP2-B16"
    assert warning["suggested_model_enabled"] is False
    assert "SigLIP2-B16" in warning["message"]


def test_prompt_warning_none_with_one_english_prompt(app_db):
    tag_id = _make_tag_with_prompts(app_db, "旗袍2", ["旗袍", "a qipao"])
    app_db.set_setting("enabled_models", "ViT-B-32")
    app_db.set_setting("primary_model", "ViT-B-32")
    tag = app_db.query("SELECT * FROM tags WHERE id=?", (tag_id,))[0]

    assert classifiers.prompt_language_warning(tag) is None


def test_prompt_warning_none_with_siglip_primary(app_db):
    tag_id = _make_tag_with_prompts(app_db, "旗袍3", ["一件旗袍"])
    app_db.set_setting("enabled_models", "SigLIP2-B16")
    app_db.set_setting("primary_model", "SigLIP2-B16")
    tag = app_db.query("SELECT * FROM tags WHERE id=?", (tag_id,))[0]

    assert classifiers.prompt_language_warning(tag) is None


def test_prompt_warning_none_for_pose_tag(app_db):
    tag_id = make_tag(app_db, "站姿", feature_space="pose")
    tag = app_db.query("SELECT * FROM tags WHERE id=?", (tag_id,))[0]

    assert classifiers.prompt_language_warning(tag) is None


# ---------- classifiers.seed_candidates ----------

def test_seed_candidates_orders_by_prompt_similarity(app_db, monkeypatch):
    tag_id = make_tag(app_db, "旗袍seed", prompt="a qipao")
    text_vec = unit_vec(DIM, 0)
    monkeypatch.setattr(models, "embed_text", lambda model, text: text_vec)

    hi = make_image(app_db, "hi.jpg", unit_vec(DIM, 0), mtime=0.0)          # sim = 1.0
    mid_vec = np.array([0.5, 0.8660254] + [0.0] * (DIM - 2), dtype=np.float32)
    mid = make_image(app_db, "mid.jpg", mid_vec, mtime=1.0)                 # sim = 0.5
    lo = make_image(app_db, "lo.jpg", unit_vec(DIM, 1), mtime=2.0)          # sim = 0.0

    result = classifiers.seed_candidates(tag_id, limit=10)

    ids = [item["image_id"] for item in result["items"]]
    assert ids == [hi, mid, lo]
    assert result["items"][0]["similarity"] == 1.0
    assert result["model"] == "SigLIP2-B16"
    assert result["prompts"] == ["a qipao"]
    assert result["prompt_warning"] is None   # English prompt


def test_seed_candidates_excludes_labeled_and_unindexed(app_db, monkeypatch):
    text_vec = unit_vec(DIM, 0)
    monkeypatch.setattr(models, "embed_text", lambda model, text: text_vec)
    tag_id = make_tag(app_db, "seed_exclude", prompt="p")

    labeled_img = make_image(app_db, "labeled.jpg", unit_vec(DIM, 0), mtime=0.0)
    labels.record(labeled_img, tag_id, 1, source="detail")

    missing_img = make_image(app_db, "missing.jpg", unit_vec(DIM, 0), mtime=1.0)
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (missing_img,))

    not_indexed = make_image(app_db, "ni.jpg", unit_vec(DIM, 0), mtime=2.0, indexed=False)

    ok_img = make_image(app_db, "ok.jpg", unit_vec(DIM, 0), mtime=3.0)

    result = classifiers.seed_candidates(tag_id, limit=10)

    ids = {item["image_id"] for item in result["items"]}
    assert ids == {ok_img}
    assert labeled_img not in ids and missing_img not in ids and not_indexed not in ids


def test_seed_candidates_diversifies_near_duplicates(app_db, monkeypatch):
    text_vec = unit_vec(DIM, 0)
    monkeypatch.setattr(models, "embed_text", lambda model, text: text_vec)
    tag_id = make_tag(app_db, "seed_diverse", prompt="p")

    v1 = unit_vec(DIM, 0)
    v2_raw = np.array([0.995, 0.0999] + [0.0] * (DIM - 2), dtype=np.float32)
    v2 = v2_raw / np.linalg.norm(v2_raw)   # cos(v1, v2) ~= 0.995 >= dedup_cos 0.97
    a = make_image(app_db, "a.jpg", v1, mtime=0.0)
    b = make_image(app_db, "b.jpg", v2, mtime=1.0)
    c = make_image(app_db, "c.jpg", unit_vec(DIM, 1), mtime=2.0)   # sim = 0, distinct

    result = classifiers.seed_candidates(tag_id, limit=2)

    ids = [item["image_id"] for item in result["items"]]
    assert ids == [a, c]   # b is a near-duplicate of a and gets diversified out


def test_seed_candidates_empty_library(app_db, monkeypatch):
    monkeypatch.setattr(models, "embed_text", lambda model, text: unit_vec(DIM, 0))
    tag_id = make_tag(app_db, "seed_empty", prompt="p")

    result = classifiers.seed_candidates(tag_id, limit=10)

    assert result["items"] == []


def test_seed_candidates_rejects_non_semantic_or_non_binary(app_db):
    pose_tag = make_tag(app_db, "pose_tag", feature_space="pose")
    try:
        classifiers.seed_candidates(pose_tag)
        assert False, "expected ValueError"
    except ValueError:
        pass

    ordinal_tag_id = make_tag(app_db, "ordinal_tag", kind="ordinal")
    try:
        classifiers.seed_candidates(ordinal_tag_id)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---------- HTTP: GET /api/tags/{id}/seed-candidates ----------

def test_get_seed_candidates_404_for_missing_tag(api_client):
    r = api_client.get("/api/tags/9999/seed-candidates")
    assert r.status_code == 404


def test_get_seed_candidates_400_for_pose_tag(app_db, api_client):
    tag_id = make_tag(app_db, "pose_api", feature_space="pose")
    r = api_client.get(f"/api/tags/{tag_id}/seed-candidates")
    assert r.status_code == 400


def test_get_seed_candidates_400_for_ordinal_tag(app_db, api_client):
    tag_id = make_tag(app_db, "ordinal_api", kind="ordinal")
    r = api_client.get(f"/api/tags/{tag_id}/seed-candidates")
    assert r.status_code == 400


def test_get_seed_candidates_via_api(app_db, api_client, monkeypatch):
    text_vec = unit_vec(DIM, 0)
    monkeypatch.setattr(models, "embed_text", lambda model, text: text_vec)
    tag_id = make_tag(app_db, "seed_api", prompt="p")
    make_image(app_db, "a.jpg", unit_vec(DIM, 0), mtime=0.0)

    r = api_client.get(f"/api/tags/{tag_id}/seed-candidates?limit=5")

    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["name"] == "a.jpg"


# ---------- HTTP: POST /api/tags/{id}/seed ----------

def test_post_seed_404_for_missing_tag(api_client):
    r = api_client.post("/api/tags/9999/seed", json={"positive_ids": [1], "negative_ids": []})
    assert r.status_code == 404


def test_post_seed_400_both_empty(app_db, api_client):
    tag_id = make_tag(app_db, "seed_post_empty")
    r = api_client.post(f"/api/tags/{tag_id}/seed",
                        json={"positive_ids": [], "negative_ids": []})
    assert r.status_code == 400


def test_post_seed_400_overlap(app_db, api_client):
    tag_id = make_tag(app_db, "seed_post_overlap")
    img_id = make_image(app_db, "o.jpg", unit_vec(DIM, 0))
    r = api_client.post(f"/api/tags/{tag_id}/seed",
                        json={"positive_ids": [img_id], "negative_ids": [img_id]})
    assert r.status_code == 400


def test_post_seed_writes_labels_with_source_seed_and_triggers_retrain(app_db, api_client):
    tag_id = make_tag(app_db, "seed_post_ok")
    pos_ids = [make_image(app_db, f"p{i}.jpg", unit_vec(DIM, 0), mtime=float(i))
               for i in range(2)]
    neg_ids = [make_image(app_db, f"n{i}.jpg", unit_vec(DIM, 1), mtime=float(i))
               for i in range(2)]

    r = api_client.post(f"/api/tags/{tag_id}/seed",
                        json={"positive_ids": pos_ids, "negative_ids": neg_ids})

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["positive"] == 2 and body["negative"] == 2
    assert body["n_pos_total"] == 2 and body["n_neg_total"] == 2
    assert body["min_per_class"] == classifiers.MIN_PER_CLASS
    assert body["training_queued"] is True   # 2 pos + 2 neg == MIN_PER_CLASS -> auto retrain

    events = app_db.query(
        "SELECT image_id, value, source FROM label_events WHERE tag_id=? ORDER BY image_id",
        (tag_id,))
    assert all(e["source"] == "seed" for e in events)
    pos_written = {e["image_id"] for e in events if e["value"] == 1}
    neg_written = {e["image_id"] for e in events if e["value"] == -1}
    assert pos_written == set(pos_ids)
    assert neg_written == set(neg_ids)


def test_post_seed_skipped_images_not_sent_are_untouched(app_db, api_client):
    tag_id = make_tag(app_db, "seed_post_skip")
    pos_id = make_image(app_db, "p.jpg", unit_vec(DIM, 0))
    skipped_id = make_image(app_db, "skip.jpg", unit_vec(DIM, 1))

    r = api_client.post(f"/api/tags/{tag_id}/seed",
                        json={"positive_ids": [pos_id], "negative_ids": []})

    assert r.status_code == 200
    labeled_ids = {row["image_id"] for row in app_db.query(
        "SELECT image_id FROM labels WHERE tag_id=?", (tag_id,))}
    assert labeled_ids == {pos_id}
    assert skipped_id not in labeled_ids


# ---------- prompt_warning surfaced through the tag admin API ----------

def _english_primary(db_mod):
    db_mod.set_setting("enabled_models", "ViT-B-32")
    db_mod.set_setting("primary_model", "ViT-B-32")

def test_create_tag_api_includes_prompt_warning(api_client, app_db):
    _english_primary(app_db)
    r = api_client.post("/api/tags", json={
        "name": "旗袍4", "feature_space": "semantic", "kind": "binary"})

    assert r.status_code == 200
    body = r.json()
    assert "prompt_warning" in body
    assert body["prompt_warning"]["code"] == "prompt_language_unsupported"


def test_list_tags_api_includes_prompt_warning(api_client, app_db):
    _english_primary(app_db)
    api_client.post("/api/tags", json={
        "name": "旗袍5", "feature_space": "semantic", "kind": "binary"})

    r = api_client.get("/api/tags")

    assert r.status_code == 200
    tags = r.json()
    assert tags and all("prompt_warning" in t for t in tags)
    assert any(t["prompt_warning"] is not None for t in tags)


def test_patch_tag_api_prompt_warning_clears_with_english_prompt(api_client, app_db):
    _english_primary(app_db)
    created = api_client.post("/api/tags", json={
        "name": "旗袍6", "feature_space": "semantic", "kind": "binary"}).json()
    tag_id = created["id"]
    assert created["prompt_warning"] is not None

    r = api_client.patch(f"/api/tags/{tag_id}", json={"prompt": "a qipao"})

    assert r.status_code == 200
    assert r.json()["prompt_warning"] is None
