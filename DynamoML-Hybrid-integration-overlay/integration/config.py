import os

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_PROFILE = os.getenv("AWS_PROFILE", "member1")
SCHEDULED_QUEUE_URL = os.getenv(
    "SCHEDULED_QUEUE_URL",
    "https://sqs.us-east-1.amazonaws.com/808301646922/ml-scheduled-jobs",
)
JOBS_TABLE = os.getenv("JOBS_TABLE", "MLJobs")
GPU_TABLE = os.getenv("GPU_TABLE", "GPUResources")
WORKER_ID = os.getenv("GPU_WORKER_ID", "gpu-worker-01")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.getenv("TRAIN_SCRIPT", os.path.join(PROJECT_ROOT, "gpu_worker", "train_mnist.py"))
METRICS_CSV = os.getenv("LIVE_METRICS_CSV", os.path.join(PROJECT_ROOT, "results", "live_gpu_execution_metrics.csv"))
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "10"))
MAX_RECEIVE = min(10, max(1, int(os.getenv("MAX_RECEIVE", "10"))))
VISIBILITY_TIMEOUT = int(os.getenv("VISIBILITY_TIMEOUT", "60"))
VISIBILITY_EXTEND_SECONDS = int(os.getenv("VISIBILITY_EXTEND_SECONDS", "30"))
# Keep first live execution conservative; Member 2's scheduler reserves one GPU/job/pass.
DEFAULT_TRAINING_MEMORY_MB = int(os.getenv("DEFAULT_TRAINING_MEMORY_MB", "2048"))
