"""Collection membership summaries and scene-aware recommendation models."""
import json
from types import SimpleNamespace

from app import collection_recommender, collections
from conftest import make_image, make_video, make_video_frame, unit_vec


DIM = 8


def test_mixed_membership_summary_and_idempotent_add_with_video_evidence(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "主題"}).json()["id"]
    image_id = make_image(app_db, "photo.jpg", unit_vec(DIM, 0))
    video_id = make_video(app_db, "clip.mp4")
    make_video_frame(app_db, video_id, 12.0, unit_vec(DIM, 0))

    before = api_client.post("/api/collections/membership", json={
        "image_ids": [image_id], "video_ids": [video_id],
    }).json()
    row = next(c for c in before["collections"] if c["id"] == collection_id)
    assert row["matched_count"] == 0 and not row["all_selected"]

    added = api_client.post(f"/api/collections/{collection_id}/add", json={
        "image_ids": [image_id],
        "videos": [{"video_id": video_id, "evidence_ts": 12.0,
                    "evidence_source": "player"}],
    }).json()
    assert added["added_count"] == 2 and added["already_present_count"] == 0
    evidence = app_db.query(
        "SELECT evidence_ts, evidence_source FROM collection_video_items WHERE collection_id=?",
        (collection_id,))[0]
    assert evidence["evidence_ts"] == 12.0 and evidence["evidence_source"] == "player"

    again = api_client.post(f"/api/collections/{collection_id}/add", json={
        "image_ids": [image_id], "video_ids": [video_id],
    }).json()
    assert again["added_count"] == 0 and again["already_present_count"] == 2
    after = api_client.post("/api/collections/membership", json={
        "image_ids": [image_id], "video_ids": [video_id],
    }).json()
    row = next(c for c in after["collections"] if c["id"] == collection_id)
    assert row["matched_count"] == 2 and row["all_selected"]


def test_threshold_enqueues_once_and_per_collection_disable_stops_model(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "自動"}).json()["id"]
    api_client.patch(f"/api/collections/{collection_id}/recommendation-settings", json={
        "min_items": 2,
    })
    first = make_image(app_db, "first.jpg", unit_vec(DIM, 0))
    second = make_image(app_db, "second.jpg", unit_vec(DIM, 0))
    api_client.post(f"/api/collections/{collection_id}/add", json={"image_ids": [first]})
    assert not app_db.query("SELECT 1 FROM jobs WHERE kind='collection_retrain'")
    api_client.post(f"/api/collections/{collection_id}/add", json={"image_ids": [second]})
    api_client.post(f"/api/collections/{collection_id}/add", json={"image_ids": [second]})
    jobs = app_db.query("SELECT payload FROM jobs WHERE kind='collection_retrain'")
    assert len(jobs) == 1 and json.loads(jobs[0]["payload"])["collection_id"] == collection_id

    api_client.patch(f"/api/collections/{collection_id}/recommendation-settings", json={
        "enabled": False,
    })
    state = api_client.get(f"/api/collections/{collection_id}/recommendations").json()["status"]
    assert state["state"] == "disabled"


def test_video_positive_bag_is_capped_and_single_matching_scene_is_recommended(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "片段主題"}).json()["id"]
    api_client.patch(f"/api/collections/{collection_id}/recommendation-settings", json={
        "min_items": 2,
    })
    positive_image = make_image(app_db, "positive.jpg", unit_vec(DIM, 0))
    positive_video = make_video(app_db, "positive-video.mp4")
    for index in range(60):
        make_video_frame(app_db, positive_video, float(index),
                         unit_vec(DIM, 0 if index == 10 else 3))
    collections.add_to_collection(collection_id, [positive_image])
    collections.add_videos_to_collection(
        collection_id, [positive_video], {positive_video: (10.0, "player")})

    explicit_negative = make_image(app_db, "negative.jpg", unit_vec(DIM, 3))
    app_db.execute(
        """INSERT INTO collection_recommendation_feedback
           (collection_id, media_type, media_id, rep_ts, created_at)
           VALUES (?,?,?,?,?)""", (collection_id, "image", explicit_negative, None, app_db.now()))
    for index in range(45):
        make_image(app_db, f"background-{index}.jpg", unit_vec(DIM, 3 + index % 3))

    target_video = make_video(app_db, "target.mp4")
    make_video_frame(app_db, target_video, 7.0, unit_vec(DIM, 0))
    for ts in (20.0, 40.0, 60.0):
        make_video_frame(app_db, target_video, ts, unit_vec(DIM, 4))
    decoy_video = make_video(app_db, "decoy.mp4")
    for ts in (5.0, 15.0, 25.0):
        make_video_frame(app_db, decoy_video, ts, unit_vec(DIM, 3))

    result = collection_recommender.train_collection(collection_id)
    assert result["ok"] and result["positive_media"] == 2
    model = app_db.query("SELECT n_positive_vectors, detail_json FROM collection_models")[0]
    detail = json.loads(model["detail_json"])
    assert model["n_positive_vectors"] <= 4
    assert len(detail["video_frames"][str(positive_video)]) <= 3
    assert detail["video_total_weights"][str(positive_video)] == 1.0

    recs = api_client.get(f"/api/collections/{collection_id}/recommendations").json()["items"]
    target = next(item for item in recs if item.get("video_id") == target_video)
    assert not any(item.get("video_id") == decoy_video for item in recs)
    assert target["rep_ts"] == 7.0
    assert target["segments"][0]["rep_ts"] == 7.0


def test_reference_only_frames_never_become_recommendations(app_db, api_client):
    """On-demand reference frames captured during composition search (`reference_frames`)
    are not candidates: even if one best matches the album, it must not cause that
    video to be recommended or serve as a recommendation's representative frame."""
    collection_id = api_client.post("/api/collections", json={"name": "參考幀"}).json()["id"]
    api_client.patch(f"/api/collections/{collection_id}/recommendation-settings", json={
        "min_items": 2,
    })
    members = [make_image(app_db, f"member-{i}.jpg", unit_vec(DIM, 0)) for i in range(2)]
    collections.add_to_collection(collection_id, members)
    for index in range(30):
        make_image(app_db, f"background-{index}.jpg", unit_vec(DIM, 3 + index % 3))

    video_id = make_video(app_db, "captured.mp4")
    make_video_frame(app_db, video_id, 5.0, unit_vec(DIM, 4))
    make_video_frame(app_db, video_id, 12.345, unit_vec(DIM, 0))
    app_db.execute("INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
                   (video_id, 12.345, app_db.now()))

    assert collection_recommender.train_collection(collection_id)["ok"]
    recs = api_client.get(f"/api/collections/{collection_id}/recommendations").json()["items"]
    # The sole matching frame is reference-only. The unrelated indexed frame
    # must not generate a low-quality recommendation just to fill the list.
    assert not any(item.get("video_id") == video_id for item in recs)


def test_accept_and_dismiss_persist_scene_feedback(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "覆核"}).json()["id"]
    video_id = make_video(app_db, "candidate.mp4")
    make_video_frame(app_db, video_id, 9.0, unit_vec(DIM, 0))

    dismissed = api_client.post(
        f"/api/collections/{collection_id}/recommendations/dismiss", json={
            "items": [{"type": "video", "video_id": video_id, "rep_ts": 9.0}],
        }).json()
    assert dismissed["count"] == 1
    feedback = app_db.query(
        "SELECT media_type, media_id, rep_ts FROM collection_recommendation_feedback")[0]
    assert dict(feedback) == {"media_type": "video", "media_id": video_id, "rep_ts": 9.0}

    accepted = api_client.post(
        f"/api/collections/{collection_id}/recommendations/accept", json={
            "items": [{"type": "video", "video_id": video_id, "rep_ts": 9.0}],
        }).json()
    assert accepted["added_videos"] == 1
    membership = app_db.query(
        "SELECT evidence_ts, evidence_source FROM collection_video_items")[0]
    assert membership["evidence_ts"] == 9.0
    assert membership["evidence_source"] == "recommendation"
    assert not app_db.query("SELECT 1 FROM collection_recommendation_feedback")



def test_batch_review_reconciles_once_for_accept_and_dismiss(app_db, api_client, monkeypatch):
    collection_id = api_client.post("/api/collections", json={"name": "批次覆核"}).json()["id"]
    image_ids = [make_image(app_db, f"batch-{i}.jpg", unit_vec(DIM, i)) for i in range(4)]
    calls = []
    monkeypatch.setattr(
        collection_recommender, "reconcile",
        lambda cid, force=False: calls.append((cid, force)),
    )

    accepted = api_client.post(
        f"/api/collections/{collection_id}/recommendations/accept", json={
            "items": [{"type": "image", "id": image_ids[0]},
                      {"type": "image", "id": image_ids[1]}],
        })
    assert accepted.status_code == 200
    assert accepted.json()["added_count"] == 2
    assert calls == [(collection_id, True)]

    calls.clear()
    dismissed = api_client.post(
        f"/api/collections/{collection_id}/recommendations/dismiss", json={
            "items": [{"type": "image", "id": image_ids[2]},
                      {"type": "image", "id": image_ids[3]}],
        })
    assert dismissed.status_code == 200
    assert dismissed.json()["count"] == 2
    assert calls == [(collection_id, True)]

def test_default_twenty_item_threshold_ignores_missing_membership(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "二十筆"}).json()["id"]
    valid_ids = [make_image(app_db, f"valid-{i}.jpg", unit_vec(DIM, i % DIM))
                 for i in range(20)]
    missing_id = make_image(app_db, "missing.jpg", unit_vec(DIM, 0))
    app_db.execute("UPDATE images SET missing=1 WHERE id=?", (missing_id,))

    api_client.post(f"/api/collections/{collection_id}/add", json={
        "image_ids": valid_ids[:19] + [missing_id],
    })
    status = api_client.get(
        f"/api/collections/{collection_id}/recommendations").json()["status"]
    assert status["item_count"] == 19
    assert status["state"] == "below_threshold"
    assert not app_db.query("SELECT 1 FROM jobs WHERE kind='collection_retrain'")

    api_client.post(f"/api/collections/{collection_id}/add", json={
        "image_ids": [valid_ids[19]],
    })
    jobs = app_db.query("SELECT payload FROM jobs WHERE kind='collection_retrain'")
    assert len(jobs) == 1
    assert json.loads(jobs[0]["payload"])["collection_id"] == collection_id


def test_primary_model_switch_hides_old_candidates_until_current_vectors_exist(
        app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "模型隔離"}).json()["id"]
    api_client.patch(f"/api/collections/{collection_id}/recommendation-settings", json={
        "min_items": 2,
    })
    positive_ids = [make_image(app_db, f"positive-{i}.jpg", unit_vec(DIM, 0))
                    for i in range(2)]
    collections.add_to_collection(collection_id, positive_ids)
    make_image(app_db, "negative.jpg", unit_vec(DIM, 3))
    make_image(app_db, "candidate.jpg", unit_vec(DIM, 0))
    assert collection_recommender.train_collection(collection_id)["ok"]
    assert api_client.get(
        f"/api/collections/{collection_id}/recommendations").json()["items"]

    app_db.set_setting("primary_model", "ViT-B-32")
    result = api_client.get(f"/api/collections/{collection_id}/recommendations").json()
    assert result["status"]["state"] == "waiting_for_index"
    assert result["items"] == []


def test_video_dismissal_uses_only_nearest_hit_frame_as_explicit_negative(app_db):
    collection_id = collections.create_collection("局部負例")
    video_id = make_video(app_db, "mixed-scenes.mp4")
    make_video_frame(app_db, video_id, 5.0, unit_vec(DIM, 0))
    make_video_frame(app_db, video_id, 50.0, unit_vec(DIM, 4))
    collection_recommender.dismiss(collection_id, [{
        "type": "video", "video_id": video_id, "rep_ts": 49.0,
    }])

    negatives = collection_recommender._explicit_negatives(collection_id, "SigLIP2-B16")
    assert len(negatives) == 1
    assert negatives[0].tolist() == unit_vec(DIM, 4).tolist()


def test_neutral_skip_persists_without_negative_feedback_and_restores(app_db):
    collection_id = collections.create_collection("Neutral review")
    app_db.execute("UPDATE collections SET recommendation_min_items=2 WHERE id=?", (collection_id,))
    positive_ids = [make_image(app_db, f"positive-{i}.jpg", unit_vec(DIM, 0))
                    for i in range(2)]
    collections.add_to_collection(collection_id, positive_ids)
    candidate = make_image(app_db, "neutral-candidate.jpg", unit_vec(DIM, 0))
    for index in range(40):
        make_image(app_db, f"background-{index}.jpg", unit_vec(DIM, 3 + index % 3))

    assert collection_recommender.train_collection(collection_id)["ok"]
    assert candidate in {item["id"] for item in collection_recommender.recommendations(collection_id)["items"]}
    signature = collection_recommender.source_signature(collection_id)
    jobs_before = len(app_db.query("SELECT 1 FROM jobs"))

    assert collection_recommender.skip(collection_id, [{"type": "image", "id": candidate}]) == 1
    assert collection_recommender.source_signature(collection_id) == signature
    assert len(app_db.query("SELECT 1 FROM jobs")) == jobs_before
    assert not app_db.query("SELECT 1 FROM collection_recommendation_feedback")
    assert collection_recommender.list_skips(collection_id)["items"][0]["id"] == candidate
    assert collection_recommender.status(collection_id)["skipped_count"] == 1
    assert candidate not in {item["id"] for item in collection_recommender.recommendations(collection_id)["items"]}

    assert collection_recommender.train_collection(collection_id)["ok"]
    assert candidate not in {item["id"] for item in collection_recommender.recommendations(collection_id)["items"]}
    # A fit started before the skip could still publish a row. Reads must hide it.
    app_db.execute("""INSERT INTO collection_recommendations
        (collection_id, media_type, media_id, score, source_signature, created_at)
        VALUES (?, 'image', ?, 1, ?, ?)""",
                   (collection_id, candidate, signature, app_db.now()))
    result = collection_recommender.recommendations(collection_id)
    assert candidate not in {item["id"] for item in result["items"]}
    assert result["total"] == result["status"]["candidate_count"]

    assert collection_recommender.restore_skips(
        collection_id, [{"type": "image", "id": candidate}]) == 1
    assert collection_recommender.list_skips(collection_id)["total"] == 0
    assert collection_recommender.status(collection_id)["skipped_count"] == 0
    assert app_db.query("SELECT 1 FROM jobs WHERE kind='collection_retrain'")


def test_batch_neutral_skip_api_lists_and_restores_each_media_type(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "Skip review"}).json()["id"]
    image_id = make_image(app_db, "saved-photo.jpg", unit_vec(DIM, 0))
    video_id = make_video(app_db, "saved-video.mp4")
    items = [{"type": "image", "id": image_id},
             {"type": "video", "video_id": video_id}]

    response = api_client.post(
        f"/api/collections/{collection_id}/recommendations/skip", json={"items": items})
    assert response.status_code == 200 and response.json()["count"] == 2
    listed = api_client.get(f"/api/collections/{collection_id}/recommendation-skips")
    assert listed.status_code == 200 and listed.json()["total"] == 2
    assert {item["name"] for item in listed.json()["items"]} == {
        "saved-photo.jpg", "saved-video.mp4"}
    assert not app_db.query("SELECT 1 FROM collection_recommendation_feedback")

    response = api_client.post(
        f"/api/collections/{collection_id}/recommendation-skips/restore",
        json={"items": [{"type": "video", "video_id": video_id}]})
    assert response.status_code == 200 and response.json()["count"] == 1
    assert api_client.get(
        f"/api/collections/{collection_id}/recommendation-skips").json()["total"] == 1
    response = api_client.delete(f"/api/collections/{collection_id}/recommendation-skips")
    assert response.status_code == 200 and response.json()["count"] == 1
    assert api_client.get(
        f"/api/collections/{collection_id}/recommendation-skips").json()["total"] == 0


def test_accepting_previously_skipped_item_clears_neutral_skip(app_db, api_client):
    collection_id = api_client.post("/api/collections", json={"name": "Accept review"}).json()["id"]
    image_id = make_image(app_db, "accepted-photo.jpg", unit_vec(DIM, 0))
    item = {"type": "image", "id": image_id}
    assert api_client.post(
        f"/api/collections/{collection_id}/recommendations/skip",
        json={"items": [item]}).status_code == 200
    assert api_client.get(
        f"/api/collections/{collection_id}/recommendation-skips").json()["total"] == 1

    accepted = api_client.post(
        f"/api/collections/{collection_id}/recommendations/accept",
        json={"items": [item]})
    assert accepted.status_code == 200 and accepted.json()["added_count"] == 1
    assert api_client.get(
        f"/api/collections/{collection_id}/recommendation-skips").json()["total"] == 0


def test_restoring_skip_during_active_fit_queues_fresh_fit(app_db, monkeypatch):
    from app import jobs

    collection_id = collections.create_collection("Restore during fit")
    app_db.execute("UPDATE collections SET recommendation_min_items=2 WHERE id=?", (collection_id,))
    members = [make_image(app_db, f"member-{i}.jpg", unit_vec(DIM, 0)) for i in range(2)]
    collections.add_to_collection(collection_id, members)
    candidate = make_image(app_db, "restored.jpg", unit_vec(DIM, 0))
    for index in range(40):
        make_image(app_db, f"background-{index}.jpg", unit_vec(DIM, 3 + index % 3))
    collection_recommender.skip(collection_id, [{"type": "image", "id": candidate}])
    before = collection_recommender.source_signature(collection_id)

    running_id = jobs.enqueue("collection_retrain", {"collection_id": collection_id})
    app_db.execute("UPDATE jobs SET state='running' WHERE id=?", (running_id,))
    original_candidates = collection_recommender._candidate_rows

    def restore_after_snapshot(*args, **kwargs):
        rows = original_candidates(*args, **kwargs)
        assert candidate not in {row[2] for row in rows if row[1] == "image"}
        assert collection_recommender.restore_skips(
            collection_id, [{"type": "image", "id": candidate}]) == 1
        assert len(app_db.query(
            "SELECT 1 FROM jobs WHERE kind='collection_retrain' AND state='queued'")) == 1
        return rows

    monkeypatch.setattr(collection_recommender, "_candidate_rows", restore_after_snapshot)
    context = SimpleNamespace(
        job_id=running_id,
        payload={"collection_id": collection_id},
        checkpoint=lambda: None,
        report_progress=lambda _progress: None,
    )
    collection_recommender.run_collection_retrain_job(context)
    assert collection_recommender.source_signature(collection_id) != before
    queued = app_db.query("SELECT id FROM jobs WHERE kind='collection_retrain' AND state='queued'")
    assert len(queued) == 1

    monkeypatch.setattr(collection_recommender, "_candidate_rows", original_candidates)
    assert collection_recommender.train_collection(collection_id)["ok"]
    app_db.execute("UPDATE jobs SET state='done' WHERE kind='collection_retrain'")
    assert candidate in {item["id"] for item in
                         collection_recommender.recommendations(collection_id)["items"]}


def test_training_source_change_queues_exactly_one_follow_up(app_db, monkeypatch):
    from app import jobs

    collection_id = collections.create_collection("訓練中更新")
    app_db.execute(
        "UPDATE collections SET recommendation_min_items=2 WHERE id=?", (collection_id,))
    initial = [make_image(app_db, f"initial-{i}.jpg", unit_vec(DIM, 0)) for i in range(2)]
    collections.add_to_collection(collection_id, initial)
    late_image = make_image(app_db, "late.jpg", unit_vec(DIM, 0))
    running_id = jobs.enqueue("collection_retrain", {"collection_id": collection_id})
    app_db.execute("UPDATE jobs SET state='running' WHERE id=?", (running_id,))

    def fake_train(changed_collection_id, progress_cb, context=None):
        collections.add_to_collection(changed_collection_id, [late_image])
        return {"ok": True}

    monkeypatch.setattr(collection_recommender, "train_collection", fake_train)
    context = SimpleNamespace(
        job_id=running_id,
        payload={"collection_id": collection_id},
        checkpoint=lambda: None,
        report_progress=lambda _progress: None,
    )
    collection_recommender.run_collection_retrain_job(context)

    queued = app_db.query(
        "SELECT payload FROM jobs WHERE kind='collection_retrain' AND state='queued'")
    assert len(queued) == 1
    assert json.loads(queued[0]["payload"])["collection_id"] == collection_id


def _neighbor_album(app_db):
    collection_id = collections.create_collection("偏好範例")
    app_db.execute("UPDATE collections SET recommendation_min_items=2 WHERE id=?", (collection_id,))
    members = [make_image(app_db, f"preference-member-{i}.jpg", unit_vec(DIM, 0)) for i in range(2)]
    collections.add_to_collection(collection_id, members)
    return collection_id


def test_unjudged_library_does_not_train_negatives_or_force_bad_recommendations(app_db):
    collection_id = _neighbor_album(app_db)
    match = make_image(app_db, "match.jpg", unit_vec(DIM, 0))
    make_image(app_db, "unrelated.jpg", unit_vec(DIM, 3))
    assert collection_recommender.train_collection(collection_id)["ok"]
    before = dict(app_db.query("SELECT * FROM collection_models")[0])
    first = collection_recommender.recommendations(collection_id)
    assert [item["id"] for item in first["items"]] == [match]
    assert first["status"]["ranking_mode"] == "positive_neighbors"
    for i in range(60):
        make_image(app_db, f"unjudged-{i}.jpg", unit_vec(DIM, 4))
    assert collection_recommender.train_collection(collection_id)["ok"]
    after = dict(app_db.query("SELECT * FROM collection_models")[0])
    assert before["coef"] == after["coef"] and after["n_explicit_negatives"] == 0
    assert json.loads(after["detail_json"])["background_negatives"] == 0
    assert [item["id"] for item in collection_recommender.recommendations(collection_id)["items"]] == [match]


def test_album_keeps_multiple_themes_and_limits_duplicate_candidates(app_db):
    import numpy as np
    collection_id = collections.create_collection("多種喜好")
    app_db.execute("UPDATE collections SET recommendation_min_items=2 WHERE id=?", (collection_id,))
    members = [make_image(app_db, "theme-a.jpg", unit_vec(DIM, 0)),
               make_image(app_db, "theme-b.jpg", unit_vec(DIM, 1))]
    collections.add_to_collection(collection_id, members)
    copies = [make_image(app_db, f"copy-{i}.jpg", unit_vec(DIM, 0)) for i in range(20)]
    second_theme = make_image(app_db, "another-theme.jpg", unit_vec(DIM, 1))
    different = make_image(app_db, "different.jpg", np.asarray([.8, 0, .6, 0, 0, 0, 0, 0], dtype=np.float32))
    assert collection_recommender.train_collection(collection_id)["ok"]
    ids = {item["id"] for item in collection_recommender.recommendations(collection_id)["items"]}
    assert len(ids.intersection(copies)) == 1
    assert second_theme in ids and different in ids


def test_neutral_skip_survives_retrain_without_negative_evidence_and_can_restore(app_db, api_client):
    collection_id = _neighbor_album(app_db)
    candidate = make_image(app_db, "skip-candidate.jpg", unit_vec(DIM, 0))
    assert collection_recommender.train_collection(collection_id)["ok"]
    previous_signature = collection_recommender.source_signature(collection_id)
    jobs_before = len(app_db.query("SELECT 1 FROM jobs"))
    result = api_client.post(f"/api/collections/{collection_id}/recommendations/skip", json={
        "items": [{"type": "image", "id": candidate}]})
    assert result.status_code == 200 and result.json()["count"] == 1
    assert collection_recommender.source_signature(collection_id) == previous_signature
    assert len(app_db.query("SELECT 1 FROM jobs")) == jobs_before
    assert not app_db.query("SELECT 1 FROM collection_recommendation_feedback")
    assert collection_recommender.train_collection(collection_id)["ok"]
    result = collection_recommender.recommendations(collection_id)
    assert result["items"] == [] and result["total"] == 0
    assert result["status"]["skipped_count"] == 1
    # Late publication from a fit begun before skip must remain hidden on read.
    app_db.execute("""INSERT INTO collection_recommendations
        (collection_id,media_type,media_id,score,source_signature,created_at) VALUES (?,'image',?,1,?,?)""",
                   (collection_id, candidate, previous_signature, app_db.now()))
    result = collection_recommender.recommendations(collection_id)
    assert result["items"] == [] and result["total"] == result["status"]["candidate_count"] == 0
    response = api_client.delete(f"/api/collections/{collection_id}/recommendation-skips")
    assert response.status_code == 200 and response.json()["count"] == 1
    assert collection_recommender.train_collection(collection_id)["ok"]
    app_db.execute("UPDATE jobs SET state='done' WHERE kind='collection_retrain'")
    assert collection_recommender.recommendations(collection_id)["items"][0]["id"] == candidate


def test_algorithm_upgrade_hides_old_album_rows(app_db):
    collection_id = _neighbor_album(app_db)
    make_image(app_db, "upgrade-match.jpg", unit_vec(DIM, 0))
    assert collection_recommender.train_collection(collection_id)["ok"]
    app_db.execute("UPDATE collection_models SET source_signature='old-algorithm'")
    app_db.execute("UPDATE collection_recommendations SET source_signature='old-algorithm'")
    result = collection_recommender.recommendations(collection_id)
    assert result["status"]["state"] == "stale" and result["items"] == []


def test_trash_and_restore_refresh_album_recommendations(app_db, api_client, tmp_path):
    collection_id = _neighbor_album(app_db)
    recommendations_path = f"/api/collections/{collection_id}/recommendations"
    photo = tmp_path / "matching-photo.jpg"
    photo.write_bytes(b"fixture")
    candidate = make_image(app_db, str(photo), unit_vec(DIM, 0))
    assert collection_recommender.train_collection(collection_id)["ok"]
    assert [item["id"] for item in api_client.get(recommendations_path).json()["items"]] == [candidate]

    assert api_client.post("/api/trash", json={"image_ids": [candidate]}).json()["trashed"] == [candidate]
    pending = api_client.get(recommendations_path).json()
    assert pending["status"]["state"] == "queued" and pending["items"] == []
    app_db.execute("UPDATE jobs SET state='running' WHERE id=?", (pending["status"]["job"]["id"],))
    result = collection_recommender.train_collection(collection_id)
    assert result["ok"] and result["candidate_count"] == 0

    item = api_client.get("/api/trash").json()["items"][0]
    assert api_client.post("/api/trash/restore", json={"ids": [item["id"]]}).json()["restored"] == [item["id"]]
    queued = app_db.query("SELECT id FROM jobs WHERE kind='collection_retrain' AND state='queued'")
    assert len(queued) == 1
    assert queued[0]["id"] != pending["status"]["job"]["id"]
    assert collection_recommender.train_collection(collection_id)["ok"]
    app_db.execute("UPDATE jobs SET state='done' WHERE kind='collection_retrain'")
    restored = api_client.get(recommendations_path).json()
    assert restored["status"]["state"] == "ready"
    assert [item["id"] for item in restored["items"]] == [candidate]


def test_stale_album_retrain_can_be_retried_without_duplicating_jobs(app_db, api_client):
    collection_id = _neighbor_album(app_db)
    assert collection_recommender.train_collection(collection_id)["ok"]
    make_image(app_db, "new-photo.jpg", unit_vec(DIM, 0))
    path = f"/api/collections/{collection_id}/recommendations"
    assert api_client.get(path).json()["status"]["state"] == "stale"

    first = api_client.post(f"{path}/retrain").json()
    assert first["state"] == "queued"
    assert api_client.post(f"{path}/retrain").json()["job"]["id"] == first["job"]["id"]
    app_db.execute("UPDATE jobs SET state='failed', error='fixture error' WHERE id=?",
                   (first["job"]["id"],))
    failed = api_client.get(path).json()["status"]
    assert failed["state"] == "failed" and failed["job"]["error"] == "fixture error"
    retry = api_client.post(f"{path}/retrain").json()
    assert retry["state"] == "queued" and retry["job"]["id"] != first["job"]["id"]


def test_positive_only_video_uses_matching_scene_when_photos_supply_theme(app_db):
    collection_id = _neighbor_album(app_db)
    video_id = make_video(app_db, "no-timestamp-member.mp4")
    for i in range(50):
        make_video_frame(app_db, video_id, float(i), unit_vec(DIM, 0 if i == 15 else 4))
    collections.add_videos_to_collection(collection_id, [video_id])
    assert collection_recommender.train_collection(collection_id)["ok"]
    detail = json.loads(app_db.query("SELECT detail_json FROM collection_models")[0][0])
    assert detail["video_frames"][str(video_id)] == [15.0]
    assert len(detail["positive_image_ids"]) == 1
