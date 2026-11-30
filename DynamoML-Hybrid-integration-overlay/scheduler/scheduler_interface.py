import json
from pathlib import Path

from simulation_engine import simulate, GPU_MEMORY, SAFETY_RESERVE
from job_generator import generate_jobs


ALGORITHMS = (
    "FCFS",
    "Priority",
    "Integrated Fixed",
    "Integrated Elastic"
)

REQUIRED_FIELDS = (
    "job_id",
    "workload_type",
    "model",
    "dataset",
    "gpu_memory_mb",
    "priority",
    "duration",
    "arrival_time",
    "sla",
    "epochs"
)


def validate_jobs(jobs):

    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Jobs must be a non-empty list")

    seen = set()

    for job in jobs:

        if not isinstance(job, dict):
            raise ValueError("Each job must be a dictionary")

        missing = [
            field for field in REQUIRED_FIELDS
            if field not in job
        ]

        if missing:
            raise ValueError(f"Missing fields: {missing}")

        job_id = job["job_id"]

        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("Invalid job ID")

        if job_id in seen:
            raise ValueError(f"Duplicate job ID: {job_id}")

        seen.add(job_id)

        if job["workload_type"] not in (
            "inference", "training", "modeling"
        ):
            raise ValueError(f"Invalid workload type: {job_id}")

        for field in ("model", "dataset"):
            if not isinstance(job[field], str) or not job[field].strip():
                raise ValueError(f"Invalid {field}: {job_id}")

        for field in (
            "gpu_memory_mb",
            "priority",
            "duration",
            "arrival_time",
            "sla",
            "epochs"
        ):

            minimum = 0 if field == "arrival_time" else 1

            if type(job[field]) is not int or job[field] < minimum:
                raise ValueError(f"Invalid {field}: {job_id}")

        if job["priority"] not in (1, 2, 3):
            raise ValueError(f"Invalid priority: {job_id}")

        if job["gpu_memory_mb"] > GPU_MEMORY - SAFETY_RESERVE:
            raise ValueError(f"Job exceeds GPU capacity: {job_id}")


def run_scheduler(jobs, algorithm="Integrated Elastic"):

    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    validate_jobs(jobs)

    metrics, completed = simulate(jobs, algorithm)

    return {
        "status": "SUCCESS",
        "execution_mode": "SIMULATION",
        "algorithm": algorithm,
        "total_jobs": len(jobs),
        "completed_jobs": len(completed),
        "metrics": metrics,
        "job_results": completed
    }


if __name__ == "__main__":

    jobs = generate_jobs(10, seed=42)

    result = run_scheduler(jobs)

    print("SCHEDULER INTERFACE TEST")
    print("=" * 60)

    print(json.dumps(result["metrics"], indent=4))

    print("Completed jobs:", result["completed_jobs"])

    output = (
        Path(__file__).resolve().parent.parent
        / "results"
    )

    output.mkdir(exist_ok=True)

    path = output / "scheduler_response.json"

    path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print("Saved:", path)
    print("INTERFACE TEST COMPLETED")