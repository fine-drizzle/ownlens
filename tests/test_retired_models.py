"""Retired CLIP models (models.RETIRED_MODELS): gone from the registry, and a
library that still used one is moved to a model that is still offered."""
from conftest import make_image, unit_vec

import app.models as models


def test_vit_b16_is_no_longer_offered():
    assert "ViT-B-16" not in models.MODEL_REGISTRY
    assert models.DEFAULT_PRIMARY in models.MODEL_REGISTRY
    assert not models.RETIRED_MODELS & set(models.MODEL_REGISTRY)


def test_fresh_library_needs_no_move(app_db):
    assert models.retire_removed_models() is None


def test_library_on_a_kept_model_is_left_alone(app_db):
    app_db.set_setting("enabled_models", "ViT-B-32")
    app_db.set_setting("primary_model", "ViT-B-32")
    assert models.retire_removed_models() is None
    assert models.primary_model() == "ViT-B-32"


def test_stored_retired_primary_moves_to_default(app_db):
    app_db.set_setting("enabled_models", "ViT-B-16")
    app_db.set_setting("primary_model", "ViT-B-16")
    assert models.retire_removed_models() == models.DEFAULT_PRIMARY
    assert app_db.get_setting("enabled_models") == models.DEFAULT_PRIMARY
    assert models.primary_model() == models.DEFAULT_PRIMARY


def test_retired_primary_prefers_a_model_already_enabled(app_db):
    app_db.set_setting("enabled_models", "ViT-B-16,ViT-L-14")
    app_db.set_setting("primary_model", "ViT-B-16")
    assert models.retire_removed_models() == "ViT-L-14"   # vectors already exist, no need to re-index
    assert app_db.get_setting("enabled_models") == "ViT-L-14"


def test_implicit_old_default_detected_from_vectors(app_db):
    # No saved setting (relying on the old default): check whether the DB holds vectors for the old model.
    make_image(app_db, "a.jpg", unit_vec(4, 0), model="ViT-B-16")
    assert models.retire_removed_models() == models.DEFAULT_PRIMARY
