import torch
import json
from job_generator import generate_jobs

SAFETY_RESERVE_MB = 512


def get_gpu_status():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")

    gpus = []

    for i in range(torch.cuda.device_count()):

        free_memory, total_memory = torch.cuda.mem_get_info(i)

        free_mb = free_memory // (1024 ** 2)
        total_mb = total_memory // (1024 ** 2)

        gpus.append({
            "gpu_id": i,
            "gpu_name": torch.cuda.get_device_name(i),
            "total_memory_mb": total_mb,
            "available_memory_mb": free_mb,
            "used_memory_mb": total_mb - free_mb,
            "memory_utilization": round(
                100 * (total_mb - free_mb) / total_mb, 2
            )
        })

    return gpus


def schedule_live_jobs(jobs):

    gpus = get_gpu_status()

    ordered_jobs = sorted(
        jobs,
        key=lambda job: (
            job["priority"],
            job["arrival_time"]
        )
    )

    selected_jobs = []
    waiting_jobs = []
    reserved_gpus = set()

    for job in ordered_jobs:

        required_memory = job["gpu_memory_mb"]

        candidates = [
            gpu for gpu in gpus
            if gpu["gpu_id"] not in reserved_gpus
            and gpu["available_memory_mb"]
            - SAFETY_RESERVE_MB >= required_memory
        ]

        if not candidates:

            waiting_jobs.append({
                **job,
                "status": "WAITING"
            })

            continue

        selected_gpu = min(
            candidates,
            key=lambda gpu: (
                gpu["available_memory_mb"]
                - required_memory
            )
        )

        selected_jobs.append({
            **job,
            "assigned_gpu": selected_gpu["gpu_id"],
            "gpu_name": selected_gpu["gpu_name"],
            "status": "READY"
        })

        reserved_gpus.add(selected_gpu["gpu_id"])

    return {
        "execution_mode": "LIVE_GPU_PLANNING",
        "gpu_status": gpus,
        "selected_jobs": selected_jobs,
        "waiting_jobs": waiting_jobs,
        "total_selected": len(selected_jobs),
        "total_waiting": len(waiting_jobs)
    }


if __name__ == "__main__":

    print("=" * 65)
    print("DYNAMOML LIVE GPU SCHEDULER")
    print("=" * 65)

    jobs = generate_jobs(10, seed=42)

    result = schedule_live_jobs(jobs)

    print("\nPHYSICAL GPU STATUS")

    for gpu in result["gpu_status"]:
        print(json.dumps(gpu, indent=4))

    print("\nSELECTED JOBS")

    for job in result["selected_jobs"]:

        print(
            job["job_id"],
            "| Type:", job["workload_type"],
            "| GPU:", job["assigned_gpu"],
            "| Memory:", job["gpu_memory_mb"], "MB",
            "| Status:", job["status"]
        )

    print("\nWAITING JOBS")

    for job in result["waiting_jobs"]:

        print(
            job["job_id"],
            "| Type:", job["workload_type"],
            "| Memory:", job["gpu_memory_mb"], "MB"
        )

    print("\nSCHEDULING SUMMARY")
    print("=" * 65)

    print("Physical GPUs:", len(result["gpu_status"]))
    print("Total jobs:", len(jobs))
    print("Selected jobs:", result["total_selected"])
    print("Waiting jobs:", result["total_waiting"])

    print("\nLIVE GPU SCHEDULER TEST COMPLETED")