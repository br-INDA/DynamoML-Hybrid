# DynamoML-Hybrid live integration overlay

This is an additive overlay. Extract it into the existing `DynamoML-Hybrid` folder and choose **Do not replace** for existing files. It contains Member 2's `scheduler/` and `baseline_v1/` source files copied from the supplied ZIP, plus Member 1's supplied AWS Python source files (not the bundled venv or `.env`) and a separate `integration/` package.

## Important source limitations

* Member 2's `scheduler/live_scheduler.py` is kept unchanged. Its live interface requires `priority`, `arrival_time`, and `gpu_memory_mb`; it reads actual CUDA free memory and reserves each physical GPU at most once per scheduling pass.
* Member 1's archive contains AWS plumbing (`aws_config.py`, `sqs_manager.py`, `dynamodb_manager.py`, `gpu_registry.py`, `job_submission.py`) but its `gpu_worker/` directory is empty and contains no separate ML model/workload modules. The worker therefore uses the already-tested local `gpu_worker/train_mnist.py` as the first supported execution adapter. It explicitly marks other model/dataset/workload combinations FAILED until their real modules are supplied.
* The SQS adapter expects a direct JSON object body, matching Member 1's `job_submission.py`. SNS-wrapped messages are not handled in this first version.
* SQS messages are deleted only after a copy is durably written to `MLJobs` as `WAITING`. Waiting jobs are then recovered by scanning `MLJobs` and rescheduled on subsequent passes. The table has only `job_id` as its key; scanning is suitable for this small prototype, not a large queue.
* The supplied scheduler picks at most one job per GPU per pass. This worker executes selected jobs sequentially and re-runs scheduling after each pass; it does not implement concurrent GPU execution, true preemption, or autoscaling.
* The provided scheduled queue visibility timeout is 60 seconds. The worker extends visibility only for messages while they are being handled, but messages are durably persisted and deleted before ML execution, so long training is not tied to SQS visibility.
* Live telemetry is written to `results/live_gpu_execution_metrics.csv`, separate from simulation results. NVML telemetry requires `nvidia-ml-py`; training output/checkpoints remain those of your existing training script.

## Install

Activate your existing venv, then from project root:

```powershell
python -m pip install boto3 nvidia-ml-py psutil pandas matplotlib streamlit simpy networkx
```

Keep your existing PyTorch CUDA build; do not reinstall CPU-only torch. The project should already contain `gpu_worker/train_mnist.py`, `gpu_worker/gpu_monitor.py`, and `gpu_worker/test_checkpoint.py`.

## Configure

```powershell
$env:AWS_PROFILE="member1"
$env:AWS_REGION="us-east-1"
$env:AWS_DEFAULT_REGION="us-east-1"
```

Temporary Learner Lab credentials expire. Refresh the `member1` profile from AWS Details when the lab session expires. Never put credentials in `.env`, source code, or chat.

## Commands (from project root)

```powershell
python -m integration.aws_live_worker --check
```

This is a read-only preflight: it checks AWS identity, queue ARN, table names, and CUDA. It does not receive messages or write DynamoDB items.

Start the worker only after a real job is present in `ml-scheduled-jobs` and the preflight succeeds:

```powershell
python -m integration.aws_live_worker --once
```

Continuous polling:

```powershell
python -m integration.aws_live_worker
```

Stop with Ctrl+C. To run Member 2's live scheduler standalone, from project root:

```powershell
python scheduler\live_scheduler.py
```

## Job mapping defaults

Member 1's example job body has `job_id`, `job_name`, `job_type`, `priority`, `framework`, `status`, `submitted_at`, `gpu_required`. The adapter maps `job_type` to `workload_type`, defaults model/dataset to CNN/MNIST, and defaults requested memory to 2048 MB for training (configurable with `DEFAULT_TRAINING_MEMORY_MB`). Set `gpu_memory_mb`, `model`, and `dataset` explicitly in submitted jobs for other supported workloads. This first executor only runs CNN/MNIST training.

## Preserve existing files

The overlay does not include or overwrite your existing `gpu_worker/`, `dashboard/`, `datasets/`, `checkpoints/`, `baseline_v1/` if already present, or `results/` contents. Extract with merge/skip-existing behavior. The overlay's `baseline_v1/` is Member 2's supplied baseline copy; compare before replacing any local baseline files.
