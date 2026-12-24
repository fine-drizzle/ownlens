"""Background job status, lane pause/resume, and nightly schedule routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import i18n, job_schedule, jobs

router = APIRouter()


@router.get("/api/jobs")
def get_jobs(limit: int = 50):
    return jobs.list_jobs(limit=min(limit, 200))


class JobLanesIn(BaseModel):
    lanes: list[str] | None = None


class JobScheduleIn(BaseModel):
    nightly: dict | None = None
    mode: str | None = None


@router.get("/api/jobs/control")
def get_job_control():
    return job_schedule.status()


def _lanes_arg(body: JobLanesIn | None) -> list[str]:
    lanes = body.lanes if body and body.lanes is not None else list(jobs.ALL_LANES)
    unknown = [lane for lane in lanes if lane not in jobs.LANE_LABELS]
    if unknown:
        raise HTTPException(400, i18n.tr("不認得的佇列:{lane}", lane=unknown[0]))
    return lanes


@router.post("/api/jobs/pause")
def pause_jobs(body: JobLanesIn | None = None):
    paused = jobs.set_paused(_lanes_arg(body), True)
    return {"paused_lanes": sorted(paused), "lanes": jobs.lane_summary()}


@router.post("/api/jobs/resume")
def resume_jobs(body: JobLanesIn | None = None):
    paused = jobs.set_paused(_lanes_arg(body), False)
    return {"paused_lanes": sorted(paused), "lanes": jobs.lane_summary()}


@router.put("/api/jobs/schedule")
def put_job_schedule(body: JobScheduleIn):
    try:
        current = job_schedule.load()
        settings = job_schedule.ScheduleSettings.model_validate({
            "nightly": (
                body.nightly
                if body.nightly is not None
                else current.nightly.model_dump()
            ),
            "mode": (
                body.mode
                if body.mode is not None
                else (
                    None
                    if body.nightly and "enabled" in body.nightly
                    else current.mode
                )
            ),
        })
    except Exception as exc:
        line = next((ln for ln in str(exc).splitlines() if "HH:MM" in ln), None)
        raise HTTPException(
            400,
            (line or str(exc)).split("Value error, ", 1)[-1].split(" [type=")[0].strip(),
        )
    job_schedule.save(settings)
    return job_schedule.status()


@router.post("/api/jobs/nightly/run")
def run_nightly_now():
    return job_schedule.run_nightly()


@router.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: int):
    return {"ok": jobs.cancel(job_id)}


@router.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: int):
    return {"ok": jobs.retry(job_id) is not None}
