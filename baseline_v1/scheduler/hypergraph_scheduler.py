
from gpu_simulator import GPU


def build_hypergraph(jobs):

    groups = {}

    for job in jobs:

        dataset = job["dataset"]

        if dataset not in groups:
            groups[dataset] = set()

        groups[dataset].add(job["job_id"])

    hyperedges = []

    for dataset, members in groups.items():

        if len(members) > 1:

            hyperedges.append({
                "name": dataset,
                "vertices": members,
                "weight": 1
            })

    return hyperedges


def calculate_cut(assignments, hyperedges):

    cut_count = 0
    cut_cost = 0

    for edge in hyperedges:

        partitions = {
            assignments[job_id]
            for job_id in edge["vertices"]
            if job_id in assignments
        }

        if len(partitions) > 1:

            cut_count += 1
            cut_cost += edge["weight"]

    return cut_count, cut_cost


def hypergraph_schedule(
    jobs,
    gpus,
    hyperedges,
    safety_reserve_mb=512,
    max_jobs_per_gpu=3
):

    assignments = {}
    waiting_jobs = []

    ordered_jobs = sorted(
        jobs,
        key=lambda j: (
            j["priority"],
            j["arrival_time"]
        )
    )

    for job in ordered_jobs:

        required = job["gpu_memory_mb"]

        candidates = [
            gpu for gpu in gpus
            if (
                0 < required
                <= gpu.available_memory_mb
                - safety_reserve_mb
                and len(gpu.active_jobs)
                < max_jobs_per_gpu
            )
        ]

        if not candidates:
            waiting_jobs.append(job)
            continue

        def placement_score(gpu):

            temporary = assignments.copy()
            temporary[job["job_id"]] = gpu.gpu_id

            _, cut_cost = calculate_cut(
                temporary,
                hyperedges
            )

            affinity = 0
            unrelated_jobs = 0

            # Identify jobs related to the incoming job

            related_ids = set()

            for edge in hyperedges:

                if job["job_id"] in edge["vertices"]:

                    related_ids.update(
                        edge["vertices"]
                    )

                    affinity += sum(
                        edge["weight"]
                        for other in edge["vertices"]
                        if assignments.get(other)
                        == gpu.gpu_id
                    )

            # Count unrelated jobs on this GPU

            for active_id in gpu.active_jobs:

                if active_id not in related_ids:
                    unrelated_jobs += 1

            # Estimate resources needed by related
            # jobs that have not yet been assigned

            related_pending = [
                other for other in ordered_jobs
                if (
                    other["job_id"] in related_ids
                    and other["job_id"] not in assignments
                    and other["job_id"] != job["job_id"]
                )
            ]

            group_memory = required + sum(
                other["gpu_memory_mb"]
                for other in related_pending
            )

            group_slots = 1 + len(related_pending)

            group_fits = (
                group_memory
                <= gpu.available_memory_mb
                - safety_reserve_mb
                and group_slots
                <= max_jobs_per_gpu
                - len(gpu.active_jobs)
            )

            remaining_memory = (
                gpu.available_memory_mb - required
            )

            return (
                cut_cost,
                -affinity,
                not group_fits,
                unrelated_jobs,
                remaining_memory,
                gpu.gpu_id
            )

        selected_gpu = min(
            candidates,
            key=placement_score
        )

        if selected_gpu.allocate(job):

            assignments[job["job_id"]] = (
                selected_gpu.gpu_id
            )

        else:
            waiting_jobs.append(job)

    return assignments, waiting_jobs


def round_robin_schedule(
    jobs,
    gpus,
    safety_reserve_mb=512,
    max_jobs_per_gpu=3
):

    assignments = {}
    waiting_jobs = []

    next_gpu = 0

    ordered_jobs = sorted(
        jobs,
        key=lambda j: (
            j["priority"],
            j["arrival_time"]
        )
    )

    for job in ordered_jobs:

        allocated = False

        for offset in range(len(gpus)):

            index = (
                next_gpu + offset
            ) % len(gpus)

            gpu = gpus[index]

            if (
                0 < job["gpu_memory_mb"]
                <= gpu.available_memory_mb
                - safety_reserve_mb
                and len(gpu.active_jobs)
                < max_jobs_per_gpu
            ):

                if gpu.allocate(job):

                    assignments[job["job_id"]] = (
                        gpu.gpu_id
                    )

                    next_gpu = (
                        index + 1
                    ) % len(gpus)

                    allocated = True
                    break

        if not allocated:
            waiting_jobs.append(job)

    return assignments, waiting_jobs


def create_test_jobs():

    # Deliberately mixed dataset order

    datasets = [
        "MNIST",
        "CIFAR10",
        "CIFAR10",
        "MNIST",
        "MNIST",
        "CIFAR10"
    ]

    jobs = []

    for i, dataset in enumerate(datasets):

        jobs.append({
            "job_id": f"J{201 + i}",
            "dataset": dataset,
            "workload_type": "training",
            "gpu_memory_mb": 1024,
            "priority": 2,
            "arrival_time": 0,
            "duration": 20,
            "status": "PENDING"
        })

    return jobs


def show_results(
    title,
    jobs,
    assignments,
    waiting,
    hyperedges,
    gpus
):

    print("\n" + title)
    print("=" * 65)

    print(
        f"{'Job ID':<12}"
        f"{'Dataset':<15}"
        f"{'Assigned GPU':<15}"
    )

    for job in jobs:

        job_id = job["job_id"]

        print(
            f"{job_id:<12}"
            f"{job['dataset']:<15}"
            f"{assignments.get(job_id, 'WAITING'):<15}"
        )

    cut_count, cut_cost = calculate_cut(
        assignments,
        hyperedges
    )

    print("\nGPU STATUS")

    for gpu in gpus:
        print(gpu.get_status())

    print("\nAllocated jobs:", len(assignments))
    print("Waiting jobs:", len(waiting))
    print("Total hyperedges:", len(hyperedges))
    print("Cut hyperedges:", cut_count)
    print("Communication cost:", cut_cost)

    return cut_cost


if __name__ == "__main__":

    print("=" * 65)
    print("HYPERGRAPH-AWARE GPU SCHEDULING")
    print("=" * 65)

    jobs = create_test_jobs()

    hyperedges = build_hypergraph(jobs)

    print("\nGENERATED HYPERGRAPH")

    for edge in hyperedges:

        print(
            edge["name"],
            "->",
            sorted(edge["vertices"])
        )

    # Round-robin baseline

    baseline_gpus = [
        GPU("GPU-001", 4096),
        GPU("GPU-002", 4096)
    ]

    baseline, baseline_waiting = (
        round_robin_schedule(
            [job.copy() for job in jobs],
            baseline_gpus
        )
    )

    baseline_cost = show_results(
        "ROUND-ROBIN SCHEDULING",
        jobs,
        baseline,
        baseline_waiting,
        hyperedges,
        baseline_gpus
    )

    # Hypergraph-aware scheduling

    hypergraph_gpus = [
        GPU("GPU-001", 4096),
        GPU("GPU-002", 4096)
    ]

    optimized, optimized_waiting = (
        hypergraph_schedule(
            [job.copy() for job in jobs],
            hypergraph_gpus,
            hyperedges
        )
    )

    optimized_cost = show_results(
        "HYPERGRAPH-AWARE SCHEDULING",
        jobs,
        optimized,
        optimized_waiting,
        hyperedges,
        hypergraph_gpus
    )

    print("\nFINAL COMPARISON")
    print("=" * 65)

    print("Round-robin cut cost:", baseline_cost)

    print(
        "Hypergraph cut cost:",
        optimized_cost
    )

    if baseline_cost > 0:

        reduction = (
            (baseline_cost - optimized_cost)
            / baseline_cost
        ) * 100

        print(
            "Cut cost reduction:",
            round(reduction, 2),
            "%"
        )

    else:

        print("Cut cost reduction: N/A")

    print("\nHYPERGRAPH TEST COMPLETED")
