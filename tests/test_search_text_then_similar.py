"""Search with both semantic text and a similar-to image: the text only decides
who is eligible (robust z-score against the whole library, ``search.text_bands``),
image similarity decides the order — the same rule composition search and the
screenshot search apply to their library lanes."""

import numpy as np

from app import models, search, visual_model
from conftest import make_image, unit_vec

DIM = 16


def _mix(*parts):
    v = np.sum(parts, axis=0).astype(np.float32)
    return v / np.linalg.norm(v)


def _noise(app_db, n=40):
    """n images unrelated to the text: a small, spread-out text component — the
    bulk of the distribution the robust z is measured against."""
    return [make_image(app_db, f"noise/{k}.jpg",
                       _mix((0.01 + 0.1 * k / n) * unit_vec(DIM, 1),
                            unit_vec(DIM, 2 + k % (DIM - 2))))
            for k in range(n)]


def _setup(app_db, monkeypatch):
    monkeypatch.setattr(visual_model, "active_key", lambda: None)
    monkeypatch.setattr(models, "embed_text", lambda model, text: unit_vec(DIM, 1))
    ref = make_image(app_db, "ref.jpg", unit_vec(DIM, 0))
    s = {
        "ref": ref,
        # Closest to text, unrelated to reference image
        "text_only": make_image(app_db, "text_only.jpg", unit_vec(DIM, 1)),
        # Clear text match, very similar to reference image
        "both": make_image(app_db, "both.jpg", _mix(0.6 * unit_vec(DIM, 1), 0.8 * unit_vec(DIM, 0))),
        # Nearly identical to reference image, unrelated to text
        "image_only": make_image(app_db, "image_only.jpg",
                                 _mix(unit_vec(DIM, 0), 0.05 * unit_vec(DIM, 1))),
    }
    s["noise"] = _noise(app_db)
    search.invalidate_embedding_cache()
    return s


def _ids(result):
    return [it["id"] for it in result["items"]]


def test_text_filters_then_similarity_orders(app_db, monkeypatch):
    s = _setup(app_db, monkeypatch)
    result = search.search(q="cat", similar_to=s["ref"], media="photo", match_mode="strict")
    assert _ids(result) == [s["both"], s["text_only"]]
    assert all("similarity" in it["explain"] for it in result["items"])


def test_maybe_related_comes_after_every_clear_text_match(app_db, monkeypatch):
    # Explore mode: weak items can enter via the minimum pool, but always rank after strong text matches regardless of image similarity.
    s = _setup(app_db, monkeypatch)
    items = search.search(q="cat", similar_to=s["ref"], media="photo", limit=200)["items"]
    ids = [it["id"] for it in items]
    assert ids[:2] == [s["both"], s["text_only"]]
    assert s["image_only"] in ids
    assert [it["explain"]["low_confidence"] for it in items[:2]] == [False, False]
    assert all(it["explain"]["low_confidence"] for it in items[2:])
    # Only fill up to the minimum pool: 43 images with min pool 50 keeps all; shrinking to 5 adds only 3.
    monkeypatch.setattr(search, "TEXT_MIN_POOL", 5)
    assert len(search.search(q="cat", similar_to=s["ref"], media="photo",
                             limit=200)["items"]) == 5


def test_text_only_and_similar_only_are_unchanged(app_db, monkeypatch):
    s = _setup(app_db, monkeypatch)
    assert _ids(search.search(q="cat", media="photo"))[:2] == [s["text_only"], s["both"]]
    assert _ids(search.search(similar_to=s["ref"], media="photo"))[0] == s["image_only"]


# ---------- text_bands / text_match_z ----------

def _entries(n):
    return [("image", i, True, 1.0) for i in range(n)]


def test_broad_text_keeps_every_standout_not_a_fixed_count(monkeypatch):
    monkeypatch.setattr(search, "TEXT_MIN_POOL", 0)
    z = {i: (5.0 if i < 800 else 0.0) for i in range(2000)}
    hard, soft = search.text_bands(_entries(2000), z, {})
    assert len(hard) == 800 and soft == set()


def test_narrow_text_does_not_pad_the_clear_band(monkeypatch):
    z = {i: (5.0 if i < 10 else 2.5 if i < 15 else 0.0) for i in range(2000)}
    hard, soft = search.text_bands(_entries(2000), z, {})
    assert hard == {("image", i) for i in range(10)}
    assert {("image", i) for i in range(10, 15)} <= soft
    assert len(hard) + len(soft) == search.TEXT_MIN_POOL       # minimum pool only pads with soft matches
    hard_s, soft_s = search.text_bands(_entries(2000), z, {}, strict=True)
    assert hard_s == hard and soft_s == set()


def test_other_conditions_soft_can_only_be_maybe_related(monkeypatch):
    monkeypatch.setattr(search, "TEXT_MIN_POOL", 0)
    entries = [("image", 1, False, 1.0), ("video", 2, True, 1.0)]
    hard, soft = search.text_bands(entries, {1: 9.0}, {2: 9.0})
    assert hard == {("video", 2)} and soft == {("image", 1)}


def test_text_match_z_takes_the_weakest_clause(app_db, monkeypatch):
    vecs = {"cat": unit_vec(DIM, 1), "red": unit_vec(DIM, 0)}
    monkeypatch.setattr(models, "embed_text", lambda model, text: vecs[text])
    cat_only = make_image(app_db, "cat_only.jpg", unit_vec(DIM, 1))
    red_cat = make_image(app_db, "red_cat.jpg", _mix(unit_vec(DIM, 0), unit_vec(DIM, 1)))
    _noise(app_db)
    search.invalidate_embedding_cache()
    z_images, _ = search.text_match_z(models.primary_model(), "red, cat")
    assert z_images[red_cat] >= search.TEXT_Z_HARD
    assert z_images[cat_only] < search.TEXT_Z_SOFT      # the "red" term did not match at all
