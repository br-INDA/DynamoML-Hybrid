import csv, os, threading, time
from datetime import datetime, timezone
from . import config

class GPUSampler:
    """Separate live execution telemetry; does not touch simulation result files."""
    def __init__(self, job_id, interval=2.0):
        self.job_id, self.interval = job_id, interval
        self.stop_event = threading.Event()
        self.thread = None
        self.rows = []
        self.nvml = None
        self.handle = None
    def _sample(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nvml = None
        while not self.stop_event.is_set():
            row = {"timestamp": datetime.now(timezone.utc).isoformat(), "job_id": self.job_id}
            try:
                if self.nvml:
                    util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)
                    mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
                    temp = self.nvml.nvmlDeviceGetTemperature(self.handle, self.nvml.NVML_TEMPERATURE_GPU)
                    row.update(gpu_utilization_percent=util.gpu,
                               gpu_memory_used_mb=round(mem.used / 1048576, 2),
                               gpu_memory_total_mb=round(mem.total / 1048576, 2),
                               temperature_c=temp)
                else:
                    row.update(gpu_utilization_percent="", gpu_memory_used_mb="",
                               gpu_memory_total_mb="", temperature_c="")
            except Exception as exc:
                row["sampling_error"] = str(exc)
            self.rows.append(row)
            self.stop_event.wait(self.interval)
    def start(self):
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
    def stop_and_save(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=self.interval + 3)
        os.makedirs(os.path.dirname(config.METRICS_CSV), exist_ok=True)
        fields = ["timestamp", "job_id", "gpu_utilization_percent", "gpu_memory_used_mb",
                  "gpu_memory_total_mb", "temperature_c", "sampling_error"]
        exists = os.path.exists(config.METRICS_CSV)
        with open(config.METRICS_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not exists: writer.writeheader()
            for row in self.rows: writer.writerow(row)
        if self.nvml:
            try: self.nvml.nvmlShutdown()
            except Exception: pass
        return self.rows
