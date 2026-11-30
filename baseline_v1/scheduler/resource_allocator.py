
from gpu_simulator import GPU
from job_generator import generate_jobs
from priority_scheduler import priority_schedule


def allocate_resources(
    jobs,
    gpus,
    safety_reserve_mb=512,
    max_jobs_per_gpu=3
):

    allocations = []
    waiting_jobs = []

    ordered_jobs = priority_schedule(jobs)

    for job in ordered_jobs:

        required_memory = job["gpu_memory_mb"]

        # Find GPUs with sufficient memory
        # and available execution slots

        suitable_gpus = [
            gpu for gpu in gpus
            if (
                required_memory > 0
                and gpu.available_memory_mb
                - safety_reserve_mb >= required_memory
                and len(gpu.active_jobs) < max_jobs_per_gpu
            )
        ]

        # No suitable GPU available

        if not suitable_gpus:

            waiting_jobs.append(job)
            continue

        # Best-Fit GPU selection

        selected_gpu = min(
            suitable_gpus,
            key=lambda gpu: (
                gpu.available_memory_mb
                - required_memory
            )
        )

        # Allocate GPU memory

        if selected_gpu.allocate(job):

            allocations.append({
                "job_id": job["job_id"],
                "workload_type": job["workload_type"],
                "priority": job["priority"],
                "gpu_id": selected_gpu.gpu_id,
                "allocated_memory_mb": required_memory
            })

        else:

            waiting_jobs.append(job)

    return allocations, waiting_jobs


if __name__ == "__main__":

    # Create three simulated GPUs

    gpus = [
        GPU("GPU-001", 4096),
        GPU("GPU-002", 8192),
        GPU("GPU-003", 8192)
    ]

    # Generate ML workloads

    jobs = generate_jobs(10)

    print("\nDynamic GPU Resource Allocation")
    print("=" * 80)

    print("\nINITIAL GPU STATUS")

    for gpu in gpus:
        print(gpu.get_status())

    # Assume all jobs have arrived

    print("\nALLOCATING JOBS")
    print("-" * 80)

    allocations, waiting = allocate_resources(
        jobs,
        gpus
    )

    print("\nALLOCATION RESULTS")
    print("=" * 80)

    print(
        f"{'Job ID':<10}"
        f"{'Type':<15}"
        f"{'Priority':<12}"
        f"{'GPU ID':<15}"
        f"{'Memory (MB)':<15}"
    )

    for item in allocations:

        print(
            f"{item['job_id']:<10}"
            f"{item['workload_type']:<15}"
            f"{item['priority']:<12}"
            f"{item['gpu_id']:<15}"
            f"{item['allocated_memory_mb']:<15}"
        )

    print("\nWAITING JOBS")
    print("-" * 80)

    for job in waiting:

        print(
            job["job_id"],
            "| Type:", job["workload_type"],
            "| Memory:", job["gpu_memory_mb"], "MB"
        )

    print("\nFINAL GPU STATUS")
    print("=" * 80)

    for gpu in gpus:
        print(gpu.get_status())

    total_memory = sum(
        gpu.total_memory_mb
        for gpu in gpus
    )

    available_memory = sum(
        gpu.available_memory_mb
        for gpu in gpus
    )

    used_memory = total_memory - available_memory

    utilization = (
        used_memory / total_memory
    ) * 100

    print("\nCLUSTER RESOURCE SUMMARY")
    print("=" * 80)

    print("Total GPUs:", len(gpus))
    print("Total jobs:", len(jobs))
    print("Allocated jobs:", len(allocations))
    print("Waiting jobs:", len(waiting))
    print("Total GPU memory:", total_memory, "MB")
    print("Used GPU memory:", used_memory, "MB")
    print("Available GPU memory:", available_memory, "MB")

    print(
        "Cluster memory utilization:",
        round(utilization, 2), "%"
    )
