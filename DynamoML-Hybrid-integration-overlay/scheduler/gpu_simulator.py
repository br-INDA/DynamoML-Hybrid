
class GPU:

    def __init__(self, gpu_id, memory_mb):
        self.gpu_id = gpu_id
        self.total_memory_mb = memory_mb
        self.available_memory_mb = memory_mb
        self.active_jobs = {}

    def can_allocate(self, memory_mb):
        return 0 < memory_mb <= self.available_memory_mb

    def allocate(self, job):
        job_id = job["job_id"]
        memory = job["gpu_memory_mb"]

        if job_id in self.active_jobs:
            return False

        if self.can_allocate(memory):
            self.available_memory_mb -= memory
            self.active_jobs[job_id] = job
            print(f"Job {job_id} allocated successfully")
            return True

        print(f"Insufficient memory for {job_id}")
        return False

    def release(self, job_id):
        if job_id in self.active_jobs:
            job = self.active_jobs.pop(job_id)
            self.available_memory_mb += job["gpu_memory_mb"]
            print(f"Job {job_id} released successfully")

    def get_status(self):
        return {
            "gpu_id": self.gpu_id,
            "total_memory_mb": self.total_memory_mb,
            "available_memory_mb": self.available_memory_mb,
            "active_jobs": len(self.active_jobs),
            "memory_utilization": round(
                100 * (
                    self.total_memory_mb -
                    self.available_memory_mb
                ) / self.total_memory_mb, 2
            )
        }


if __name__ == "__main__":

    gpu = GPU("GPU-001", 8192)

    job = {
        "job_id": "J001",
        "gpu_memory_mb": 2048
    }

    print("\nBefore allocation:")
    print(gpu.get_status())

    gpu.allocate(job)

    print("\nAfter allocation:")
    print(gpu.get_status())

    gpu.release("J001")

    print("\nAfter release:")
    print(gpu.get_status())
