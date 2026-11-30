
from gpu_simulator import GPU
from job_generator import generate_jobs
from resource_allocator import allocate_resources


class AutoScaler:

    def __init__(
        self,
        min_gpus=1,
        max_gpus=4,
        memory_per_gpu=4096
    ):

        self.min_gpus = min_gpus
        self.max_gpus = max_gpus
        self.memory_per_gpu = memory_per_gpu

        self.gpus = []
        self.next_gpu_id = 1

        self.scale_out_count = 0
        self.scale_in_count = 0

        for _ in range(min_gpus):
            self.add_gpu(initial=True)

    def add_gpu(self, initial=False):

        if len(self.gpus) >= self.max_gpus:
            return False

        gpu_id = f"GPU-{self.next_gpu_id:03d}"

        gpu = GPU(
            gpu_id,
            self.memory_per_gpu
        )

        self.gpus.append(gpu)
        self.next_gpu_id += 1

        if not initial:
            self.scale_out_count += 1
            print(f"SCALE OUT: Added {gpu_id}")
        else:
            print(f"INITIALIZED: {gpu_id}")

        return True

    def scale_out(self, waiting_jobs):

        pending = waiting_jobs.copy()
        new_allocations = []

        while pending:

            # Check whether a new GPU can fit any job
            feasible = any(
                0 < job["gpu_memory_mb"]
                <= self.memory_per_gpu - 512
                for job in pending
            )

            if not feasible:
                print("Waiting jobs exceed GPU capacity")
                break

            if not self.add_gpu():
                print("Maximum GPU limit reached")
                break

            allocations, pending = allocate_resources(
                pending,
                self.gpus
            )

            new_allocations.extend(allocations)

        return new_allocations, pending

    def scale_in(self):

        for gpu in self.gpus.copy():

            if len(self.gpus) <= self.min_gpus:
                break

            # Remove only idle GPUs
            if len(gpu.active_jobs) == 0:

                self.gpus.remove(gpu)
                self.scale_in_count += 1

                print(
                    f"SCALE IN: Removed {gpu.gpu_id}"
                )

    def show_status(self):

        total_memory = sum(
            gpu.total_memory_mb
            for gpu in self.gpus
        )

        free_memory = sum(
            gpu.available_memory_mb
            for gpu in self.gpus
        )

        used_memory = total_memory - free_memory

        running_jobs = sum(
            len(gpu.active_jobs)
            for gpu in self.gpus
        )

        print("\nCLUSTER STATUS")
        print("-" * 60)

        for gpu in self.gpus:
            print(gpu.get_status())

        print("Active GPUs:", len(self.gpus))
        print("Running jobs:", running_jobs)
        print("Total memory:", total_memory, "MB")
        print("Used memory:", used_memory, "MB")

        print(
            "Memory utilization:",
            round(100 * used_memory / total_memory, 2),
            "%"
        )

        print("Scale-out events:", self.scale_out_count)
        print("Scale-in events:", self.scale_in_count)


if __name__ == "__main__":

    print("=" * 60)
    print("DYNAMIC GPU AUTO-SCALING")
    print("=" * 60)

    scaler = AutoScaler(
        min_gpus=1,
        max_gpus=4,
        memory_per_gpu=4096
    )

    jobs = generate_jobs(10)

    # Stage 1: Initial cluster

    print("\nSTAGE 1: Initial cluster")

    scaler.show_status()

    # Stage 2: Incoming workloads

    print("\nSTAGE 2: Incoming ML workloads")

    allocations, waiting = allocate_resources(
        jobs,
        scaler.gpus
    )

    print("Initially allocated:", len(allocations))
    print("Initially waiting:", len(waiting))

    # Stage 3: Scale out

    print("\nSTAGE 3: Automatic scale-out")

    extra_allocations, waiting = scaler.scale_out(
        waiting
    )

    allocations.extend(extra_allocations)

    print("Total allocated jobs:", len(allocations))
    print("Remaining waiting jobs:", len(waiting))

    scaler.show_status()

    # Stage 4: Simulate job completion

    print("\nSTAGE 4: Jobs completing")

    for gpu in scaler.gpus:

        for job_id in list(gpu.active_jobs.keys()):

            gpu.release(job_id)

    # Stage 5: Scale in

    print("\nSTAGE 5: Automatic scale-in")

    scaler.scale_in()

    scaler.show_status()

    print("\nAUTO-SCALING TEST COMPLETED")
