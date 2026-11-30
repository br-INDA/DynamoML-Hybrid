DynamoML-Hybrid — next integration patch

Files in this patch:
  integration/aws_store.py
  integration/aws_live_worker.py
  gpu_worker/train_mnist.py

What changed:
- Adds an atomic WAITING -> READY DynamoDB claim so only one worker wins a job.
- Duplicate SQS deliveries no longer blindly reset existing job status to WAITING.
- The live worker passes epochs, batch_size and learning_rate to the MNIST script.
- Per-job training CSV/checkpoint names prevent one job overwriting another job's outputs.
- GPU telemetry summary is attached to the DynamoDB job record; detailed samples remain in the separate live metrics CSV.
- Member 2's scheduler is still imported directly; no scheduler or baseline algorithm files are changed.

Important limits:
- This is still a single-local-GPU worker and currently executes MNIST CNN training only.
- It does not implement inference/modeling adapters, automatic preemption, or automatic recovery of stale RUNNING jobs.
- SQS messages are deleted only after durable DynamoDB persistence/duplicate recognition. DynamoDB is the job-state source after that point.
- Before applying, back up the three existing files. Apply this patch only in the project root, preserving all other files.
- Run import/compile checks and --check first. Do not run --once until a test job is deliberately submitted and verified.
