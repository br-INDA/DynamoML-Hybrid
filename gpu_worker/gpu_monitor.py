
import csv
import time
from pathlib import Path
from datetime import datetime

import pynvml


class GPUMonitor:
    def __init__(self, gpu_index=0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

        name = pynvml.nvmlDeviceGetName(self.handle)
        self.gpu_name = (
            name.decode() if isinstance(name, bytes) else name
        )

        project_root = Path(__file__).resolve().parents[1]
        results_dir = project_root / "results"
        results_dir.mkdir(exist_ok=True)

        self.csv_path = results_dir / "gpu_metrics.csv"

    def get_metrics(self):
        utilization = pynvml.nvmlDeviceGetUtilizationRates(
            self.handle
        )
        memory = pynvml.nvmlDeviceGetMemoryInfo(self.handle)

        temperature = pynvml.nvmlDeviceGetTemperature(
            self.handle,
            pynvml.NVML_TEMPERATURE_GPU
        )

        return {
            "timestamp": datetime.now().isoformat(),
            "gpu_name": self.gpu_name,
            "gpu_utilization_percent": utilization.gpu,
            "memory_utilization_percent": utilization.memory,
            "memory_used_mb": round(memory.used / 1024**2, 2),
            "memory_total_mb": round(memory.total / 1024**2, 2),
            "temperature_celsius": temperature,
        }

    def close(self):
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    monitor = GPUMonitor()

    try:
        file_exists = monitor.csv_path.exists()

        with open(
            monitor.csv_path,
            "a",
            newline="",
            encoding="utf-8"
        ) as csvfile:

            fieldnames = [
                "timestamp",
                "gpu_name",
                "gpu_utilization_percent",
                "memory_utilization_percent",
                "memory_used_mb",
                "memory_total_mb",
                "temperature_celsius",
            ]

            writer = csv.DictWriter(
                csvfile,
                fieldnames=fieldnames
            )

            if not file_exists or monitor.csv_path.stat().st_size == 0:
                writer.writeheader()

            print("GPU Monitor Started")
            print("GPU:", monitor.gpu_name)
            print("Saving metrics to:", monitor.csv_path)
            print("-" * 55)

            while True:
                metrics = monitor.get_metrics()

                writer.writerow(metrics)
                csvfile.flush()

                print(
                    f"GPU: {metrics['gpu_utilization_percent']}% | "
                    f"Memory: {metrics['memory_used_mb']}/"
                    f"{metrics['memory_total_mb']} MB | "
                    f"Temperature: {metrics['temperature_celsius']}°C"
                )

                time.sleep(2)

    except KeyboardInterrupt:
        print("\nGPU monitoring stopped.")

    finally:
        monitor.close()
