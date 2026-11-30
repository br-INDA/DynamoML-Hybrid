from datetime import datetime, timezone
from . import config

def _arrival_time(job):
    raw = job.get("submitted_at") or job.get("arrival_time")
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str):
        try:
            return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp())
        except ValueError:
            pass
    return int(datetime.now(timezone.utc).timestamp())

def to_live_scheduler_job(source):
    """Adapt Member 1's message fields to Member 2's live_scheduler contract.

    The supplied Member 1 submission example has job_type/job_name/framework/gpu_required,
    while live_scheduler requires priority, arrival_time and gpu_memory_mb.
    Defaults are explicit and configurable; original source fields are retained.
    """
    job = dict(source)
    job_id = str(job.get("job_id", "")).strip()
    if not job_id:
        raise ValueError("SQS job is missing job_id")
    job_type = str(job.get("job_type", job.get("workload_type", "training"))).lower()
    if job_type not in {"training", "inference", "modeling"}:
        raise ValueError(f"Unsupported job_type for live scheduler: {job_type}")
    if job.get("gpu_required", True) is not True:
        raise ValueError("This worker only accepts jobs with gpu_required=true")
    job["job_id"] = job_id
    job["workload_type"] = job_type
    job["model"] = str(job.get("model") or "CNN")
    job["dataset"] = str(job.get("dataset") or "MNIST")
    job["priority"] = int(job.get("priority", 2))
    job["arrival_time"] = _arrival_time(job)
    job["gpu_memory_mb"] = int(job.get("gpu_memory_mb", config.DEFAULT_TRAINING_MEMORY_MB))
    # Fields below are not read by live_scheduler but are useful for later worker adapters.
    job.setdefault("duration", 20)
    job.setdefault("sla", 60)
    job.setdefault("epochs", 3)
    return job
