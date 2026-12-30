"""Saved composition drafts rebuild against current sources and scoring rules."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app import (composition, frame_capture, models, regions, search,
                 search_recipes, video_bookmarks, visual_model)
from app.composition import CompositionError
from conftest import insert_pose_instance, make_image, make_video_frame, unit_vec
from test_video_bookmarks import make_original_video


def _recipe_stubs(monkeypatch, version="stable-v1"):
    state = {"version": version}

    def bind(condition):
        condition.subject_id = condition.ref.get("subject_id")
        condition.face_id = condition.ref.get("face_id")

    monkeypatch.setattr(composition, "_bind_condition", bind)
    monkeypatch.setattr(composition, "resolve",
                        lambda ref: {**ref, "version": state["version"]})
    return state


def _real_image(db, tmp_path, name, vector=None):
    source = tmp_path / name
    source.write_bytes(f"synthetic source: {name}".encode())
    image_id = make_image(db, str(source), vector if vector is not None else unit_vec(4, 0),
                          model=models.primary_model())
    return image_id, source


def _slot(image_id, *, mode="similar", weight=1.0, priority="primary", **extra):
    return {"ref": {"kind": "image", "image_id": image_id}, "priority": priority,
            "mode": mode, "weight": weight, **extra}


def _save_recipe(api_client, name, draft, library=None):
    response = api_client.post("/api/search-recipes", json={
        "name": name, "draft": draft, "library": library,
    })
    assert response.status_code == 200, response.text
    return response.json()


def _image_recipe(app_db, api_client, tmp_path, monkeypatch, *, axis="scene", name="recipe"):
    _recipe_stubs(monkeypatch)
    image_id, source = _real_image(app_db, tmp_path, f"{name}.jpg")
    recipe = _save_recipe(api_client, name, {"slots": {axis: _slot(image_id)}})
    return recipe, image_id, source


def _bind_test_vectors(monkeypatch):
    # Use the primary model key for both the synthetic scene vectors and CLIP
    # vectors, keeping the integration independent of external model files.
    key = models.primary_model()
    monkeypatch.setattr(visual_model, "active_key", lambda: key)
    return key


def _put_scene(image_id, vector, model_key):
    regions.store(regions.SCOPE_IMAGE, image_id, regions.SCENE_SPACE,
                  model_key, np.asarray(vector, dtype=np.float32))


def _finish_scene_index(db, image_ids):
    regions.mark_indexed(regions.AXIS_SCENE, image_ids)
    search.invalidate_embedding_cache()
    search.invalidate_region_cache()
    search.invalidate_video_cache()


def _ids(result):
    return [item["id"] for item in result["items"]]


def _graded(dim, near, far, t):
    vector = np.zeros(dim, dtype=np.float32)
    vector[near] = 1.0 - t
    vector[far] = t
    return vector / np.linalg.norm(vector)


def test_named_recipe_round_trips_axes_modes_weights_scopes_and_rules(
        app_db, api_client, tmp_path, monkeypatch):
    _recipe_stubs(monkeypatch)
    scene_ref, _ = _real_image(app_db, tmp_path, "scene-reference.jpg")
    overall_ref, _ = _real_image(app_db, tmp_path, "overall-reference.jpg", unit_vec(4, 1))
    draft = {"slots": {
        "scene": _slot(scene_ref, mode="differ", weight=2.5),
        "overall": _slot(overall_ref, mode="lock", weight=1.75, priority="secondary"),
    }}
    scopes = ["scene: low light", "clothing: red coat"]

    saved = _save_recipe(api_client, "  Night walk  ", draft, scopes)
    assert saved["name"] == "Night walk"
    payload = saved["payload"]
    assert set(payload) == {"draft", "library", "sources", "rules"}
    assert payload["library"] == scopes
    assert set(payload["draft"]["slots"]) == {"scene", "overall"}  # disabled axes stay absent
    assert payload["draft"]["slots"]["scene"]["mode"] == "differ"
    assert payload["draft"]["slots"]["scene"]["weight"] == 2.5
    assert payload["draft"]["slots"]["overall"]["mode"] == "lock"
    assert payload["draft"]["slots"]["overall"]["weight"] == 1.75
    assert payload["draft"]["slots"]["scene"]["version"] == "stable-v1"
    assert payload["draft"]["slots"]["overall"]["version"] == "stable-v1"
    assert payload["rules"]["recipe"] == search_recipes.RULE_VERSION
    assert {"model", "visual", "pose", "regions"}.issubset(payload["rules"])

    # A later library member does not become a saved result snapshot.
    late_candidate, _ = _real_image(app_db, tmp_path, "created-after-save.jpg")
    stored_reference_ids = {slot["ref"].get("image_id")
                            for slot in payload["draft"]["slots"].values()}
    assert late_candidate not in stored_reference_ids
    assert "items" not in payload and "results" not in payload
    restored = api_client.post(f"/api/search-recipes/{saved['id']}/restore")
    assert restored.status_code == 200, restored.text
    out = restored.json()
    assert out["rules_changed"] is False
    assert out["library"] == scopes
    assert set(out["draft"]["slots"]) == {"scene", "overall"}
    assert out["draft"]["slots"]["scene"]["mode"] == "differ"
    assert out["draft"]["slots"]["overall"]["weight"] == 1.75
    assert "items" not in out and "results" not in out
    assert api_client.get("/api/search-recipes").json()["items"][0]["name"] == "Night walk"


def _frame_draft(video_id, ts=12.345):
    return {"slots": {"scene": {"ref": {"kind": "frame", "video_id": video_id, "ts": ts},
                                  "mode": "similar", "weight": 1.0}}}


def _save_frame_recipe(app_db, api_client, tmp_path, monkeypatch, *, name="frame recipe"):
    _recipe_stubs(monkeypatch)
    video_id, source = make_original_video(app_db, tmp_path, "source.mp4", duration=60)
    ts = 12.345
    make_video_frame(app_db, video_id, ts, unit_vec(4, 1), model=models.primary_model())
    record = _save_recipe(api_client, name, _frame_draft(video_id, ts))
    return record, video_id, source, ts


def test_changed_frame_original_returns_conflict_without_capture_or_mutation(
        app_db, api_client, tmp_path, monkeypatch):
    record, video_id, source, ts = _save_frame_recipe(
        app_db, api_client, tmp_path, monkeypatch, name="changed source")
    before = search_recipes.get(record["id"])
    source.write_bytes(b"a replacement original with a new source signature")
    capture_calls = []
    monkeypatch.setattr(search, "_frame_exists", lambda *_args: False)
    monkeypatch.setattr(frame_capture, "capture",
                        lambda *args, **kwargs: capture_calls.append((args, kwargs)) or {"ts": ts})

    response = api_client.post(f"/api/search-recipes/{record['id']}/restore")
    assert response.status_code == 409, response.text
    assert capture_calls == []
    assert search_recipes.get(record["id"]) == before
    assert app_db.query("SELECT id FROM search_recipes WHERE id=?", (record["id"],))


def test_missing_recipe_source_returns_conflict(app_db, api_client, tmp_path, monkeypatch):
    record, image_id, _source = _image_recipe(
        app_db, api_client, tmp_path, monkeypatch, name="missing source")
    before = search_recipes.get(record["id"])
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (image_id,))

    response = api_client.post(f"/api/search-recipes/{record['id']}/restore")
    assert response.status_code == 409, response.text
    assert search_recipes.get(record["id"]) == before


def test_eight_day_temporary_frame_is_rebuilt_at_the_same_time(
        app_db, api_client, tmp_path, monkeypatch):
    record, video_id, _source, ts = _save_frame_recipe(
        app_db, api_client, tmp_path, monkeypatch, name="expired frame")
    old = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
    app_db.execute("INSERT INTO reference_frames(video_id,ts,created_at) VALUES (?,?,?)",
                   (video_id, ts, old))
    assert search._frame_exists(video_id, ts)
    assert frame_capture.sweep() == 1
    assert not search._frame_exists(video_id, ts)

    existence_checks = []
    real_exists = search._frame_exists

    def track_exists(vid, requested_ts):
        found = real_exists(vid, requested_ts)
        existence_checks.append((vid, requested_ts, found))
        return found

    capture_calls = []

    def capture(vid, requested_ts, *, exact=False):
        capture_calls.append((vid, requested_ts, exact))
        return {"ts": requested_ts + 0.0009, "created": True, "reference": True}

    monkeypatch.setattr(search, "_frame_exists", track_exists)
    monkeypatch.setattr(frame_capture, "capture", capture)
    restored = api_client.post(f"/api/search-recipes/{record['id']}/restore")
    assert restored.status_code == 200, restored.text
    result = restored.json()
    assert result["rebuilt_axes"] == ["scene"]
    assert existence_checks == [(video_id, ts, False)]
    assert capture_calls == [(video_id, ts, True)]
    assert abs((ts + 0.0009) - ts) <= 0.001


def test_exact_frame_capture_does_not_snap_to_a_nearby_sampled_frame(
        app_db, tmp_path, monkeypatch):
    from contextlib import nullcontext
    from app import video
    from app.infrastructure.resources import artifact_leases

    video_id, _source = make_original_video(app_db, tmp_path, name="exact-capture.mp4",
                                             duration=60)
    app_db.execute("UPDATE videos SET indexed_at=? WHERE id=?", (app_db.now(), video_id))
    model = models.primary_model()
    make_video_frame(app_db, video_id, 10.05, unit_vec(4, 0), model=model)
    assert frame_capture._nearest(video_id, 10.0, model) == pytest.approx(10.05)

    monkeypatch.setattr(video, "is_enabled", lambda: True)
    monkeypatch.setattr(artifact_leases.manager, "acquire_video_write",
                        lambda *_args, **_kwargs: nullcontext())
    indexed = []

    def fake_index(vid, ts, path, primary, *, reference=True):
        indexed.append((vid, ts, path, primary))
        return {"ts": ts, "created": True, "reference": True, "errors": []}

    monkeypatch.setattr(frame_capture, "_index_one", fake_index)
    result = frame_capture.capture(video_id, 10.0, exact=True)
    assert result["ts"] == 10.0
    assert result["created"] is True
    assert indexed == [(video_id, 10.0, str(_source), model)]


def test_reference_video_exclusion_and_recipe_flag_round_trip(
        app_db, api_client, tmp_path, monkeypatch):
    key = _bind_test_vectors(monkeypatch)
    app_db.set_setting("videos_enabled", "1")
    source_video, _source_path = make_original_video(
        app_db, tmp_path, name="seed-video.mp4", duration=60)
    candidate_video, _candidate_path = make_original_video(
        app_db, tmp_path, name="candidate-video.mp4", duration=60)
    primary = models.primary_model()

    # One frame anchors the recipe, while another frame from that same source
    # and a frame from a different video are both ordinary search candidates.
    for video_id, ts, distance in (
            (source_video, 1.0, 0.0),
            (source_video, 5.0, 0.2),
            (candidate_video, 3.0, 0.1)):
        make_video_frame(app_db, video_id, ts, unit_vec(4, 0), model=primary)
        regions.store_frame(video_id, ts, regions.SCENE_SPACE, key,
                            _graded(4, 0, 1, distance))

    image_candidate, _image_path = _real_image(app_db, tmp_path, "candidate.jpg")
    _put_scene(image_candidate, _graded(4, 0, 1, 0.15), key)
    _finish_scene_index(app_db, [image_candidate])

    conditions = [{"axis": "scene", "reference": {
        "kind": "frame", "video_id": source_video, "ts": 1.0,
    }}]
    default = composition.search_composition(conditions, media="all")
    excluded = composition.search_composition(
        conditions, media="all", exclude_reference_videos=True)
    media_ids = lambda result: {
        item["id"] if item["type"] == "image" else ("video", item["video_id"])
        for item in result["items"]
    }
    default_ids = media_ids(default)
    excluded_ids = media_ids(excluded)
    assert ("video", source_video) in default_ids
    source_card = next(item for item in default["items"]
                       if item["type"] == "video" and item["video_id"] == source_video)
    assert source_card["rep_ts"] == 5.0
    assert ("video", source_video) not in excluded_ids
    assert ("video", candidate_video) in excluded_ids
    assert image_candidate in excluded_ids
    assert {image_candidate, ("video", candidate_video)} <= default_ids

    # A saved single-frame recipe needs to retain the UI's whole-source
    # exclusion so restoring it cannot seed results from the reference video.
    _recipe_stubs(monkeypatch)
    draft = _frame_draft(source_video, 1.0)
    draft["excludeReferenceVideos"] = True
    saved = _save_recipe(api_client, "exclude seed video", draft)
    assert saved["payload"]["draft"]["excludeReferenceVideos"] is True
    restored = api_client.post(f"/api/search-recipes/{saved['id']}/restore")
    assert restored.status_code == 200, restored.text
    assert restored.json()["draft"]["excludeReferenceVideos"] is True


def test_reused_subject_id_with_changed_geometry_requires_reselection(
        app_db, api_client, tmp_path, monkeypatch):
    import json as json_module

    _recipe_stubs(monkeypatch)
    image_id, _source = _real_image(app_db, tmp_path, "person-reference.jpg")
    subject_id = insert_pose_instance(app_db, image_id)
    old_bbox = [0.1, 0.15, 0.55, 0.9]
    new_bbox = [0.22, 0.15, 0.72, 0.9]
    app_db.execute("UPDATE pose_instances SET bbox=? WHERE id=?",
                   (json_module.dumps(old_bbox), subject_id))
    draft = {"slots": {"clothing": {
        "ref": {"kind": "image", "image_id": image_id},
        "subject_id": subject_id, "mode": "similar", "weight": 1.0,
    }}}
    record = _save_recipe(api_client, "selected person", draft)
    before = search_recipes.get(record["id"])
    assert before["payload"]["sources"]["clothing"]["units"]["subject_id"] == json_module.dumps(old_bbox)

    # Keep the integer instance ID and version stable to model ID reuse after an
    # index rebuild; the persisted subject geometry still detects the mismatch.
    app_db.execute("UPDATE pose_instances SET bbox=? WHERE id=?",
                   (json_module.dumps(new_bbox), subject_id))
    response = api_client.post(f"/api/search-recipes/{record['id']}/restore")
    assert response.status_code == 409, response.text
    assert "explicitly choose again" in response.text
    assert search_recipes.get(record["id"]) == before


def test_model_rule_change_marks_whole_image_recipe_but_rejects_subject_recipe(
        app_db, api_client, tmp_path, monkeypatch):
    _recipe_stubs(monkeypatch)
    rules = {"recipe": 1, "model": "model-a"}
    monkeypatch.setattr(search_recipes, "_rules", lambda: dict(rules))
    whole_image, _ = _real_image(app_db, tmp_path, "whole-image.jpg")
    person_image, _ = _real_image(app_db, tmp_path, "subject-image.jpg")
    subject_id = insert_pose_instance(app_db, person_image)
    app_db.execute("UPDATE pose_instances SET bbox=? WHERE id=?",
                   (json.dumps([0.1, 0.1, 0.8, 0.9]), subject_id))
    whole = _save_recipe(api_client, "whole image", {"slots": {"scene": _slot(whole_image)}})
    subject = _save_recipe(api_client, "subject", {"slots": {"clothing": {
        "ref": {"kind": "image", "image_id": person_image}, "subject_id": subject_id,
        "mode": "similar", "weight": 1.0,
    }}})
    rules["model"] = "model-b"

    whole_restore = api_client.post(f"/api/search-recipes/{whole['id']}/restore")
    assert whole_restore.status_code == 200, whole_restore.text
    assert whole_restore.json()["rules_changed"] is True
    subject_restore = api_client.post(f"/api/search-recipes/{subject['id']}/restore")
    assert subject_restore.status_code == 409, subject_restore.text
    assert "explicitly choose again" in subject_restore.text


def test_migration_36_rerun_preserves_new_save_only_moment_intent(app_db, tmp_path):
    video_id, _source = make_original_video(app_db, tmp_path, duration=30)
    bookmark = video_bookmarks.save(video_id, 5.0)
    assert bookmark["use_for_recommendation"] is False
    # Simulate a library whose existing moments source was explicitly enabled.
    app_db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)", (
        "lucky.taste_sources.v1",
        json.dumps({"collection_ids": [], "tag_ids": [], "ratings_enabled": False,
                    "views_enabled": False, "moments_enabled": True}),
    ))

    app_db._migration_36_replay_clips(app_db.get_conn())
    app_db._migration_36_replay_clips(app_db.get_conn())
    stored = app_db.query(
        "SELECT use_for_recommendation,revision FROM video_bookmarks WHERE id=?",
        (bookmark["id"],),
    )[0]
    assert stored["use_for_recommendation"] == 0
    assert stored["revision"] == 1


@pytest.mark.parametrize("target_axis", ["scene", "overall"])
def test_differ_reverses_known_scores_and_leaves_missing_axis_unknown(
        app_db, monkeypatch, target_axis):
    model_key = _bind_test_vectors(monkeypatch)
    ref_scene = make_image(app_db, "reference-scene.jpg", unit_vec(4, 2), model=model_key)
    ref_overall = make_image(app_db, "reference-overall.jpg", unit_vec(4, 0), model=model_key)
    near = make_image(app_db, "near.jpg", _graded(4, 0, 1, 0.1), model=model_key)
    far = make_image(app_db, "far.jpg", _graded(4, 0, 1, 0.85), model=model_key)
    missing = make_image(app_db, "missing.jpg", _graded(4, 0, 1, 0.45), model=model_key)

    _put_scene(ref_scene, unit_vec(4, 0), model_key)
    _put_scene(ref_overall, unit_vec(4, 2), model_key)
    _put_scene(near, _graded(4, 0, 1, 0.1), model_key)
    _put_scene(far, _graded(4, 0, 1, 0.85), model_key)
    _put_scene(missing, _graded(4, 0, 1, 0.45), model_key)
    if target_axis == "scene":
        # The missing-scene item remains in the pool through its overall score.
        app_db.execute("DELETE FROM region_embeddings WHERE scope=? AND ref_id=? AND space=?",
                       (regions.SCOPE_IMAGE, missing, regions.SCENE_SPACE))
        target_ref, companion_axis, companion_ref = ref_scene, "overall", ref_overall
    else:
        # The missing-overall item remains through its scene score.
        app_db.execute("DELETE FROM embeddings WHERE image_id=? AND model=?",
                       (missing, model_key))
        target_ref, companion_axis, companion_ref = ref_overall, "scene", ref_scene
    _finish_scene_index(app_db, [ref_scene, ref_overall, near, far, missing])
    target_ref_data = {"kind": "image", "image_id": target_ref}
    companion_ref_data = {"kind": "image", "image_id": companion_ref}

    def run(mode):
        return composition.search_composition([
            {"axis": target_axis, "reference": target_ref_data, "mode": mode},
            {"axis": companion_axis, "reference": companion_ref_data},
        ], media="photo")

    similar, differ = run("similar"), run("differ")
    similar_target = {item["id"]: item["axes"][target_axis] for item in similar["items"]}
    differ_target = {item["id"]: item["axes"][target_axis] for item in differ["items"]}
    assert similar_target[near]["percentile"] > similar_target[far]["percentile"]
    assert differ_target[far]["percentile"] > differ_target[near]["percentile"]
    assert differ_target[missing]["state"] == "unknown"
    assert differ_target[missing]["percentile"] == 0.0
    assert differ_target[missing]["mode"] == "differ"


def test_default_similarity_lock_top_twenty_and_invalid_mode_weight(
        app_db, monkeypatch):
    model_key = _bind_test_vectors(monkeypatch)
    reference = make_image(app_db, "scene-ref.jpg", unit_vec(4, 2), model=model_key)
    candidates = [make_image(app_db, f"candidate-{i}.jpg", unit_vec(4, 0), model=model_key)
                  for i in range(5)]
    _put_scene(reference, unit_vec(4, 0), model_key)
    for index, image_id in enumerate(candidates):
        _put_scene(image_id, _graded(4, 0, 1, 0.05 + index * 0.16), model_key)
    _finish_scene_index(app_db, [reference, *candidates])
    ref = {"kind": "image", "image_id": reference}

    default = composition.search_composition([{"axis": "scene", "reference": ref}], media="photo", limit=5)
    explicit = composition.search_composition([
        {"axis": "scene", "reference": ref, "mode": "similar", "weight": 1.0}],
        media="photo", limit=5)
    assert _ids(default) == _ids(explicit)
    assert default["conditions"][0]["mode"] == "similar"
    assert default["conditions"][0]["weight"] == 1.0

    locked = composition.search_composition([
        {"axis": "scene", "reference": ref, "mode": "lock"}], media="photo", limit=5)
    assert locked["total"] == 2
    assert len(locked["items"]) == 2  # the lock pool is not silently refilled to limit
    assert [item["axes"]["scene"]["percentile"] for item in locked["items"]] == [1.0, 0.8]

    with pytest.raises(CompositionError) as invalid_mode:
        composition.search_composition([
            {"axis": "scene", "reference": ref, "mode": "opposite"}], media="photo")
    assert invalid_mode.value.code == "mode_invalid"
    with pytest.raises(CompositionError) as invalid_weight:
        composition.search_composition([
            {"axis": "scene", "reference": ref, "weight": 0}], media="photo")
    assert invalid_weight.value.code == "weight_invalid"


def test_axis_weight_changes_rrf_order_when_weakest_percentiles_tie(app_db, monkeypatch):
    model_key = _bind_test_vectors(monkeypatch)
    scene_ref = make_image(app_db, "weighted-scene-ref.jpg", unit_vec(4, 3), model=model_key)
    overall_ref = make_image(app_db, "weighted-overall-ref.jpg", unit_vec(4, 0), model=model_key)
    scene_first = make_image(app_db, "scene-first.jpg", _graded(4, 0, 1, 0.95), model=model_key)
    overall_first = make_image(app_db, "overall-first.jpg", _graded(4, 0, 1, 0.05), model=model_key)
    middle = make_image(app_db, "middle.jpg", _graded(4, 0, 1, 0.5), model=model_key)

    _put_scene(scene_ref, unit_vec(4, 0), model_key)
    _put_scene(overall_ref, unit_vec(4, 3), model_key)
    _put_scene(scene_first, _graded(4, 0, 1, 0.05), model_key)
    _put_scene(overall_first, _graded(4, 0, 1, 0.95), model_key)
    _put_scene(middle, _graded(4, 0, 1, 0.5), model_key)
    _finish_scene_index(app_db, [scene_ref, overall_ref, scene_first, overall_first, middle])

    def run(scene_weight, overall_weight):
        return composition.search_composition([
            {"axis": "scene", "reference": {"kind": "image", "image_id": scene_ref},
             "weight": scene_weight},
            {"axis": "overall", "reference": {"kind": "image", "image_id": overall_ref},
             "weight": overall_weight},
        ], media="photo")

    scene_heavy = run(4.0, 1.0)
    overall_heavy = run(1.0, 4.0)
    scene_order = _ids(scene_heavy)
    overall_order = _ids(overall_heavy)
    assert scene_order[0] == overall_order[0] == middle
    assert scene_order[1:] == [scene_first, overall_first]
    assert overall_order[1:] == [overall_first, scene_first]
    scene_cards = {item["id"]: item for item in scene_heavy["items"]}
    assert scene_cards[scene_first]["sort"]["min_primary"] == pytest.approx(
        scene_cards[overall_first]["sort"]["min_primary"])
