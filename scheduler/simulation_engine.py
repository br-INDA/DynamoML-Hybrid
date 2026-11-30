
from job_generator import generate_jobs
from pathlib import Path
import pandas as pd


GPU_MEMORY = 4096
SAFETY_RESERVE = 512
MAX_GPUS = 4


def simulate(jobs, algorithm):

    integrated = algorithm in (
        "Integrated Fixed",
        "Integrated Elastic"
    )

    elastic = algorithm == "Integrated Elastic"

    max_slots = 3 if integrated else 1

    incoming = sorted(
        [job.copy() for job in jobs],
        key=lambda j: j["arrival_time"]
    )

    if not incoming:
        raise ValueError("No jobs supplied")

    for job in incoming:

        if not (
            0 < job["gpu_memory_mb"]
            <= GPU_MEMORY - SAFETY_RESERVE
        ):
            raise ValueError(
                f"Job {job['job_id']} exceeds GPU capacity"
            )

        job["remaining_time"] = job["duration"]
        job["start_time"] = None
        job["waiting_time"] = 0
        job["preemptions"] = 0

    waiting = []
    completed = []
    gpus = []

    current_time = 0
    next_gpu_id = 1

    preemptions = 0
    scale_out_events = 0
    scale_in_events = 0

    allocated_memory_time = 0
    total_capacity_time = 0
    gpu_seconds = 0

    peak_gpus = 0

    def add_gpu():

        nonlocal next_gpu_id

        gpu = {
            "gpu_id": f"GPU-{next_gpu_id:03d}",
            "running": []
        }

        gpus.append(gpu)
        next_gpu_id += 1

        return gpu

    initial_gpus = 1 if elastic else MAX_GPUS

    for _ in range(initial_gpus):
        add_gpu()

    def used_memory(gpu):

        return sum(
            job["gpu_memory_mb"]
            for job in gpu["running"]
        )

    def can_fit(gpu, job):

        return (
            used_memory(gpu)
            + job["gpu_memory_mb"]
            <= GPU_MEMORY - SAFETY_RESERVE
            and len(gpu["running"]) < max_slots
        )

    def select_gpu(job):

        candidates = [
            gpu for gpu in gpus
            if can_fit(gpu, job)
        ]

        if not candidates:
            return None

        if not integrated:
            return candidates[0]

        def score(gpu):

            affinity = sum(
                running["dataset"] == job["dataset"]
                for running in gpu["running"]
            )

            remaining = (
                GPU_MEMORY
                - used_memory(gpu)
                - job["gpu_memory_mb"]
            )

            return (-affinity, remaining)

        return min(candidates, key=score)

    def start_job(gpu, job):

        if job["start_time"] is None:
            job["start_time"] = current_time

        job["status"] = "RUNNING"
        job["gpu_id"] = gpu["gpu_id"]

        gpu["running"].append(job)

    def try_preemption(job):

        nonlocal preemptions

        if not integrated:
            return None

        for gpu in gpus:

            victims = sorted(
                [
                    running
                    for running in gpu["running"]
                    if running["priority"]
                    > job["priority"]
                ],
                key=lambda j: (
                    j["priority"],
                    j["gpu_memory_mb"]
                ),
                reverse=True
            )

            planned = []
            memory = used_memory(gpu)
            slots = len(gpu["running"])

            for victim in victims:

                planned.append(victim)

                memory -= victim["gpu_memory_mb"]
                slots -= 1

                if (
                    memory + job["gpu_memory_mb"]
                    <= GPU_MEMORY - SAFETY_RESERVE
                    and slots < max_slots
                ):

                    for item in planned:

                        gpu["running"].remove(item)

                        item["status"] = "SUSPENDED"
                        item["preemptions"] += 1

                        waiting.append(item)

                        preemptions += 1

                    return gpu

        return None

    # Main simulation loop

    while len(completed) < len(jobs):

        # 1. Receive newly arrived jobs

        while (
            incoming
            and incoming[0]["arrival_time"]
            <= current_time
        ):

            waiting.append(incoming.pop(0))

        # 2. Order waiting jobs

        if algorithm == "FCFS":

            waiting.sort(
                key=lambda j: j["arrival_time"]
            )

        else:

            waiting.sort(
                key=lambda j: (
                    j["priority"],
                    j["arrival_time"]
                )
            )

        # 3. Allocate resources

        for job in waiting.copy():

            gpu = select_gpu(job)

            # Scale out if required

            if (
                gpu is None
                and elastic
                and len(gpus) < MAX_GPUS
            ):

                gpu = add_gpu()
                scale_out_events += 1

            # Try preemption if no GPU is available

            if gpu is None:
                gpu = try_preemption(job)

            if gpu is not None:

                start_job(gpu, job)
                waiting.remove(job)

            elif not integrated:

                # Preserve baseline queue order
                break

        # 4. Scale in idle GPUs

        if elastic:

            for gpu in gpus.copy():

                if len(gpus) <= 1:
                    break

                if not gpu["running"]:

                    gpus.remove(gpu)
                    scale_in_events += 1

        # 5. Record resource metrics

        peak_gpus = max(peak_gpus, len(gpus))

        gpu_seconds += len(gpus)

        allocated_memory_time += sum(
            used_memory(gpu)
            for gpu in gpus
        )

        total_capacity_time += (
            len(gpus) * GPU_MEMORY
        )

        # 6. Accumulate waiting time

        for job in waiting:
            job["waiting_time"] += 1

        # 7. Execute jobs for one simulated second

        for gpu in gpus:

            for job in gpu["running"].copy():

                job["remaining_time"] -= 1

                if job["remaining_time"] <= 0:

                    job["completion_time"] = (
                        current_time + 1
                    )

                    job["jct"] = (
                        job["completion_time"]
                        - job["arrival_time"]
                    )

                    job["status"] = "COMPLETED"

                    completed.append(job)

                    gpu["running"].remove(job)

        current_time += 1

    # Return to minimum capacity after completion

    if elastic:

        while len(gpus) > 1:

            gpus.pop()
            scale_in_events += 1

    # Calculate performance metrics

    total = len(completed)

    avg_waiting = sum(
        j["waiting_time"] for j in completed
    ) / total

    avg_jct = sum(
        j["jct"] for j in completed
    ) / total

    inference_jobs = [
        j for j in completed
        if j["workload_type"] == "inference"
    ]

    avg_inference_jct = (
        sum(j["jct"] for j in inference_jobs)
        / len(inference_jobs)
        if inference_jobs else None
    )

    sla_violations = sum(
        j["jct"] > j["sla"]
        for j in completed
    )

    metrics = {
        "Algorithm": algorithm,
        "Total Jobs": total,
        "Average Waiting Time": round(avg_waiting, 2),
        "Average JCT": round(avg_jct, 2),
        "Average Inference JCT": (
            round(avg_inference_jct, 2)
            if avg_inference_jct is not None
            else None
        ),
        "Makespan": current_time,
        "Throughput Jobs per Minute": round(
            total * 60 / current_time, 2
        ),
        "Memory Utilization Percent": round(
            100 * allocated_memory_time
            / total_capacity_time, 2
        ),
        "SLA Violations": sla_violations,
        "SLA Violation Percent": round(
            100 * sla_violations / total, 2
        ),
        "Preemptions": preemptions,
        "Peak GPUs": peak_gpus,
        "GPU Seconds": gpu_seconds,
        "Scale Out Events": scale_out_events,
        "Scale In Events": scale_in_events
    }

    return metrics, completed


if __name__ == "__main__":

    print("=" * 70)
    print("DYNAMOML INTEGRATED SIMULATION ENGINE")
    print("=" * 70)

    jobs = generate_jobs(10, seed=42)

    algorithms = [
        "FCFS",
        "Priority",
        "Integrated Fixed",
        "Integrated Elastic"
    ]

    all_results = []
    all_job_details = []

    for algorithm in algorithms:

        print(f"\nRunning {algorithm}...")

        metrics, completed = simulate(
            jobs,
            algorithm
        )

        all_results.append(metrics)

        for job in completed:

            all_job_details.append({
                "Algorithm": algorithm,
                **job
            })

        print("Completed jobs:", len(completed))

        print(
            "Average waiting time:",
            metrics["Average Waiting Time"]
        )

        print(
            "Average JCT:",
            metrics["Average JCT"]
        )

        print(
            "Makespan:",
            metrics["Makespan"]
        )

        print(
            "Memory utilization:",
            metrics["Memory Utilization Percent"],
            "%"
        )

        print(
            "Preemptions:",
            metrics["Preemptions"]
        )

    df = pd.DataFrame(all_results)

    results_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
    )

    results_dir.mkdir(exist_ok=True)

    df.to_csv(
        results_dir / "simulation_results.csv",
        index=False
    )

    pd.DataFrame(all_job_details).to_csv(
        results_dir / "job_details.csv",
        index=False
    )

    print("\nFINAL COMPARISON")
    print("=" * 70)

    print(df.to_string(index=False))

    print("\nResults saved successfully:")
    print(results_dir / "simulation_results.csv")
    print(results_dir / "job_details.csv")

    print("\nINTEGRATED SIMULATION COMPLETED")
