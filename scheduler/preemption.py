
from gpu_simulator import GPU


class PreemptionManager:

    def __init__(
        self,
        gpu,
        safety_reserve_mb=512,
        max_jobs=3
    ):
        self.gpu = gpu
        self.safety_reserve_mb = safety_reserve_mb
        self.max_jobs = max_jobs
        self.suspended_jobs = []
        self.preemption_count = 0

    def can_run(self, job):

        return (
            0 < job["gpu_memory_mb"]
            <= self.gpu.available_memory_mb
            - self.safety_reserve_mb
            and len(self.gpu.active_jobs)
            < self.max_jobs
        )

    def submit_job(self, job):

        print(f"\nIncoming job: {job['job_id']}")

        if job["job_id"] in self.gpu.active_jobs:
            return False

        if any(
            j["job_id"] == job["job_id"]
            for j in self.suspended_jobs
        ):
            return False

        # Allocate directly if resources are available

        if self.can_run(job):

            job["status"] = "RUNNING"
            return self.gpu.allocate(job)

        print("Insufficient resources.")
        print("Checking for preemption candidates...")

        # Find running jobs with lower priority

        candidates = [
            running_job
            for running_job
            in self.gpu.active_jobs.values()
            if running_job["priority"] > job["priority"]
        ]

        # Lowest-priority jobs are suspended first

        candidates.sort(
            key=lambda j: (
                j["priority"],
                j["gpu_memory_mb"]
            ),
            reverse=True
        )

        # Plan preemption before releasing resources

        free_memory = self.gpu.available_memory_mb
        active_count = len(self.gpu.active_jobs)

        victims = []

        for candidate in candidates:

            victims.append(candidate)

            free_memory += candidate["gpu_memory_mb"]
            active_count -= 1

            if (
                job["gpu_memory_mb"]
                <= free_memory - self.safety_reserve_mb
                and active_count < self.max_jobs
            ):
                break

        # Verify that preemption can satisfy the request

        if (
            job["gpu_memory_mb"] <= 0
            or job["gpu_memory_mb"]
            > free_memory - self.safety_reserve_mb
            or active_count >= self.max_jobs
        ):

            print("Preemption not possible.")
            print("Job must remain waiting.")
            return False

        # Suspend selected lower-priority jobs

        for victim in victims:

            self.gpu.release(victim["job_id"])

            victim["status"] = "SUSPENDED"

            self.suspended_jobs.append(victim)

            self.preemption_count += 1

            print(
                f"PREEMPTED: {victim['job_id']}"
            )

        # Allocate high-priority job

        job["status"] = "RUNNING"

        return self.gpu.allocate(job)

    def complete_job(self, job_id):

        job = self.gpu.active_jobs.get(job_id)

        if job is None:
            return False

        self.gpu.release(job_id)

        job["status"] = "COMPLETED"

        print(f"COMPLETED: {job_id}")

        self.resume_jobs()

        return True

    def resume_jobs(self):

        print("\nChecking suspended jobs...")

        ordered_jobs = sorted(
            self.suspended_jobs,
            key=lambda j: j["priority"]
        )

        for job in ordered_jobs:

            if self.can_run(job):

                if self.gpu.allocate(job):

                    job["status"] = "RUNNING"

                    self.suspended_jobs.remove(job)

                    print(
                        f"RESUMED: {job['job_id']}"
                    )

    def show_status(self):

        print("\nGPU STATUS")
        print(self.gpu.get_status())

        print(
            "Running jobs:",
            list(self.gpu.active_jobs.keys())
        )

        print(
            "Suspended jobs:",
            [
                job["job_id"]
                for job in self.suspended_jobs
            ]
        )

        print(
            "Total preemptions:",
            self.preemption_count
        )


if __name__ == "__main__":

    gpu = GPU("GPU-001", 4096)

    manager = PreemptionManager(gpu)

    training_job = {
        "job_id": "J101",
        "workload_type": "training",
        "gpu_memory_mb": 2048,
        "priority": 2,
        "duration": 30,
        "status": "PENDING"
    }

    modeling_job = {
        "job_id": "J102",
        "workload_type": "modeling",
        "gpu_memory_mb": 1536,
        "priority": 3,
        "duration": 25,
        "status": "PENDING"
    }

    inference_job = {
        "job_id": "J103",
        "workload_type": "inference",
        "gpu_memory_mb": 512,
        "priority": 1,
        "duration": 3,
        "status": "PENDING"
    }

    print("=" * 60)
    print("DYNAMIC JOB PREEMPTION")
    print("=" * 60)

    print("\nSTAGE 1: Initial allocation")

    manager.submit_job(training_job)
    manager.submit_job(modeling_job)

    manager.show_status()

    print("\nSTAGE 2: High-priority job arrives")

    manager.submit_job(inference_job)

    manager.show_status()

    print("\nSTAGE 3: Inference job completes")

    manager.complete_job("J103")

    manager.show_status()

    print("\nPREEMPTION TEST COMPLETED")
