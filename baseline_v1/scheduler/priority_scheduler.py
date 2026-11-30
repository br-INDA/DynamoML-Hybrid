
from job_generator import generate_jobs


def priority_schedule(jobs):

    return sorted(
        jobs,
        key=lambda job: (
            job["priority"],
            job["arrival_time"]
        )
    )


def simulate_priority(jobs):

    pending_jobs = jobs.copy()
    completed_jobs = []

    current_time = 0

    while pending_jobs:

        # Find jobs that have already arrived
        available_jobs = [
            job for job in pending_jobs
            if job["arrival_time"] <= current_time
        ]

        # If no job is available, advance time
        if not available_jobs:

            current_time = min(
                job["arrival_time"]
                for job in pending_jobs
            )

            continue

        # Select highest-priority available job
        job = priority_schedule(available_jobs)[0]

        pending_jobs.remove(job)

        arrival = job["arrival_time"]
        duration = job["duration"]

        start_time = current_time
        completion_time = start_time + duration

        waiting_time = start_time - arrival
        jct = completion_time - arrival

        completed_jobs.append({
            **job,
            "start_time": start_time,
            "completion_time": completion_time,
            "waiting_time": waiting_time,
            "jct": jct
        })

        current_time = completion_time

    return completed_jobs


if __name__ == "__main__":

    jobs = generate_jobs(10)

    results = simulate_priority(jobs)

    print("\nPriority Scheduling Results")
    print("=" * 100)

    print(
        f"{'Job ID':<10}"
        f"{'Type':<12}"
        f"{'Priority':<10}"
        f"{'Arrival':<10}"
        f"{'Duration':<10}"
        f"{'Start':<10}"
        f"{'End':<10}"
        f"{'Waiting':<10}"
        f"{'JCT':<10}"
    )

    print("-" * 100)

    for job in results:

        print(
            f"{job['job_id']:<10}"
            f"{job['workload_type']:<12}"
            f"{job['priority']:<10}"
            f"{job['arrival_time']:<10}"
            f"{job['duration']:<10}"
            f"{job['start_time']:<10}"
            f"{job['completion_time']:<10}"
            f"{job['waiting_time']:<10}"
            f"{job['jct']:<10}"
        )

    avg_waiting = sum(
        job["waiting_time"]
        for job in results
    ) / len(results)

    avg_jct = sum(
        job["jct"]
        for job in results
    ) / len(results)

    inference_jobs = [
        job for job in results
        if job["workload_type"] == "inference"
    ]

    avg_inference_jct = sum(
        job["jct"]
        for job in inference_jobs
    ) / len(inference_jobs)

    print("=" * 100)

    print("Total jobs:", len(results))

    print(
        "Average waiting time:",
        round(avg_waiting, 2),
        "seconds"
    )

    print(
        "Average job completion time:",
        round(avg_jct, 2),
        "seconds"
    )

    print(
        "Average inference JCT:",
        round(avg_inference_jct, 2),
        "seconds"
    )

    print(
        "Final completion time:",
        results[-1]["completion_time"],
        "seconds"
    )
