
from job_generator import generate_jobs


def fcfs_schedule(jobs):

    return sorted(
        jobs,
        key=lambda job: job["arrival_time"]
    )


if __name__ == "__main__":

    jobs = generate_jobs(10)

    scheduled_jobs = fcfs_schedule(jobs)

    current_time = 0
    total_waiting_time = 0
    total_jct = 0

    print("\nFCFS Scheduling Results")
    print("=" * 90)

    print(
        f"{'Job ID':<10}"
        f"{'Type':<12}"
        f"{'Arrival':<10}"
        f"{'Duration':<10}"
        f"{'Start':<10}"
        f"{'End':<10}"
        f"{'Waiting':<10}"
        f"{'JCT':<10}"
    )

    print("-" * 90)

    for job in scheduled_jobs:

        arrival = job["arrival_time"]
        duration = job["duration"]

        start_time = max(current_time, arrival)

        completion_time = start_time + duration

        waiting_time = start_time - arrival

        jct = completion_time - arrival

        total_waiting_time += waiting_time
        total_jct += jct

        current_time = completion_time

        print(
            f"{job['job_id']:<10}"
            f"{job['workload_type']:<12}"
            f"{arrival:<10}"
            f"{duration:<10}"
            f"{start_time:<10}"
            f"{completion_time:<10}"
            f"{waiting_time:<10}"
            f"{jct:<10}"
        )

    print("=" * 90)

    print("Total jobs:", len(scheduled_jobs))

    print(
        "Average waiting time:",
        round(total_waiting_time / len(scheduled_jobs), 2),
        "seconds"
    )

    print(
        "Average job completion time:",
        round(total_jct / len(scheduled_jobs), 2),
        "seconds"
    )

    print("Final completion time:", current_time, "seconds")
