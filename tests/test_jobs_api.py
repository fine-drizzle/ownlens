import json


def test_jobs_api_preserves_progress_and_error_details(app_db, api_client):
    job_id = app_db.execute(
        "INSERT INTO jobs(kind, payload, state, progress, error, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?)",
        ("video_index", json.dumps({"video_id": 9, "model": "SigLIP2-B16"}),
         "failed", json.dumps({
             "phase": "sampling", "step": 2, "steps_total": 3,
             "segments_done": 4, "segments_total": 8,
             "errors": ["120-240s: decoder failed"],
         }), "沒有產生任何可搜尋影格", app_db.now(), app_db.now()))

    response = api_client.get("/api/jobs?limit=30")

    assert response.status_code == 200
    row = next(j for j in response.json() if j["id"] == job_id)
    assert row["progress"]["step"] == 2
    assert row["progress"]["errors"] == ["120-240s: decoder failed"]
    assert row["error"] == "沒有產生任何可搜尋影格"


def test_failed_job_can_be_retried_from_progress_panel(app_db, api_client):
    job_id = app_db.execute(
        "INSERT INTO jobs(kind, payload, state, progress, error, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?)",
        ("video_index", json.dumps({"video_id": 4, "model": "SigLIP2-B16"}),
         "failed", "{}", "old failure", app_db.now(), app_db.now()))

    response = api_client.post(f"/api/jobs/{job_id}/retry")

    assert response.status_code == 200 and response.json() == {"ok": True}
    retry = app_db.query("SELECT state, payload FROM jobs WHERE id>? ORDER BY id", (job_id,))[0]
    assert retry["state"] == "queued"
    assert json.loads(retry["payload"])["video_id"] == 4
