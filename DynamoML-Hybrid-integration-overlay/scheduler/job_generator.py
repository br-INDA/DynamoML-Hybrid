
import random


def generate_jobs(number_of_jobs=20, seed=42):

    rng = random.Random(seed)

    configurations = [
        {
            "workload_type": "inference",
            "model": "CNN",
            "dataset": "MNIST",
            "gpu_memory_mb": 512,
            "priority": 1,
            "duration": 3,
            "sla": 10,
            "epochs": 1
        },
        {
            "workload_type": "training",
            "model": "CNN",
            "dataset": "MNIST",
            "gpu_memory_mb": 2048,
            "priority": 2,
            "duration": 20,
            "sla": 60,
            "epochs": 2
        },
        {
            "workload_type": "training",
            "model": "ResNet18",
            "dataset": "CIFAR10",
            "gpu_memory_mb": 3072,
            "priority": 2,
            "duration": 35,
            "sla": 90,
            "epochs": 2
        },
        {
            "workload_type": "modeling",
            "model": "CNN",
            "dataset": "FashionMNIST",
            "gpu_memory_mb": 1536,
            "priority": 3,
            "duration": 25,
            "sla": 120,
            "epochs": 1
        }
    ]

    jobs = []
    arrival_time = 0

    for i in range(number_of_jobs):

        job = rng.choice(configurations).copy()

        job["job_id"] = f"J{i + 1:03d}"

        arrival_time += rng.randint(0, 5)

        job["arrival_time"] = arrival_time
        job["status"] = "PENDING"

        jobs.append(job)

    return jobs


if __name__ == "__main__":

    jobs = generate_jobs(10)

    print("Generated ML Jobs")
    print("=" * 70)

    for job in jobs:
        print(job)

    print("=" * 70)
    print("Total jobs generated:", len(jobs))
