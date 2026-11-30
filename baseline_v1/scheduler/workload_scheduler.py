
from job_generator import generate_jobs


def workload_schedule(
    pending_jobs,
    available_memory_mb,
    safety_reserve_mb=512,
    max_jobs=3
):

    usable_memory = max(
        0,
        available_memory_mb - safety_reserve_mb
    )

    # Sort according to priority and arrival time
    ordered_jobs = sorted(
        pending_jobs,
        key=lambda job: (
            job["priority"],
            job["arrival_time"]
        )
    )

    selected = []
    waiting = []

    for job in ordered_jobs:

        required = job["gpu_memory_mb"]

        # Check memory and execution slots
        if (
            0 < required <= usable_memory
            and len(selected) < max_jobs
        ):

            selected.append(job)
            usable_memory -= required

        else:

            waiting.append(job)

    allocated_memory = sum(
        job["gpu_memory_mb"]
        for job in selected
    )

    return {
        "selected_jobs": selected,
        "waiting_jobs": waiting,
        "allocated_memory_mb": allocated_memory,
        "remaining_memory_mb":
            available_memory_mb - allocated_memory,
        "usable_memory_mb": usable_memory
    }


if __name__ == "__main__":

    jobs = generate_jobs(10)

    total_memory = 8192

    # Assume all generated jobs have arrived
    current_time = max(
        job["arrival_time"] for job in jobs
    )

    pending_jobs = [
        job for job in jobs
        if job["arrival_time"] <= current_time
    ]

    result = workload_schedule(
        pending_jobs,
        available_memory_mb=total_memory,
        safety_reserve_mb=512,
        max_jobs=3
    )

    print("\nWorkload-Aware Scheduling Results")
    print("=" * 70)

    print("Total GPU memory:", total_memory, "MB")
    print("Safety reserve: 512 MB")
    print("Maximum concurrent jobs: 3")
    print("Current time:", current_time, "seconds")

    print("\nSELECTED JOBS")
    print("-" * 70)

    for job in result["selected_jobs"]:

        print(
            job["job_id"],
            "| Type:", job["workload_type"],
            "| Priority:", job["priority"],
            "| Memory:", job["gpu_memory_mb"], "MB"
        )

    print("\nWAITING JOBS")
    print("-" * 70)

    for job in result["waiting_jobs"]:

        print(
            job["job_id"],
            "| Type:", job["workload_type"],
            "| Priority:", job["priority"],
            "| Memory:", job["gpu_memory_mb"], "MB"
        )

    print("\nRESOURCE SUMMARY")
    print("=" * 70)

    print(
        "Selected jobs:",
        len(result["selected_jobs"])
    )

    print(
        "Waiting jobs:",
        len(result["waiting_jobs"])
    )

    print(
        "Allocated memory:",
        result["allocated_memory_mb"], "MB"
    )

    print(
        "Remaining physical memory:",
        result["remaining_memory_mb"], "MB"
    )

    print(
        "Remaining usable memory:",
        result["usable_memory_mb"], "MB"
    )

    utilization = (
        result["allocated_memory_mb"]
        / total_memory
    ) * 100

    print(
        "Memory utilization:",
        round(utilization, 2), "%"
    )
