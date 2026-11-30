import argparse, json, os, subprocess, sys, threading, time, traceback
from pathlib import Path
from . import config
from .aws_clients import sqs
from .aws_store import (get_waiting_jobs, persist_received_job, set_job_status,
                        register_worker, set_worker_status)
from .job_adapter import to_live_scheduler_job
from .scheduler_bridge import plan
from .gpu_metrics import GPUSampler

def receive_and_persist():
    response = sqs.receive_message(QueueUrl=config.SCHEDULED_QUEUE_URL,
        MaxNumberOfMessages=config.MAX_RECEIVE, WaitTimeSeconds=10,
        VisibilityTimeout=config.VISIBILITY_TIMEOUT,
        MessageAttributeNames=["All"])
    messages = response.get("Messages", [])
    for message in messages:
        try:
            body = json.loads(message["Body"])
            # This prototype expects direct JSON messages, matching Member 1's job_submission.py.
            if not isinstance(body, dict): raise ValueError("SQS body must be a JSON object")
            adapted = to_live_scheduler_job(body)
            persist_received_job(adapted)  # durable state first
            sqs.delete_message(QueueUrl=config.SCHEDULED_QUEUE_URL,
                               ReceiptHandle=message["ReceiptHandle"])
            print(f"Persisted {adapted['job_id']} as WAITING")
        except Exception as exc:
            print(f"Could not persist SQS message; leaving it for retry: {exc}")
    return len(messages)

def _visibility_heartbeat(receipt_handle, done):
    while not done.wait(config.VISIBILITY_EXTEND_SECONDS):
        try:
            sqs.change_message_visibility(QueueUrl=config.SCHEDULED_QUEUE_URL,
                ReceiptHandle=receipt_handle, VisibilityTimeout=config.VISIBILITY_TIMEOUT)
        except Exception as exc:
            print(f"Visibility extension warning: {exc}")

def execute_job(job):
    job_id = job["job_id"]
    # Actual supplied local workload in the user's project is MNIST CNN training.
    # Do not silently pretend unsupported datasets/models are implemented.
    workload = str(job.get("workload_type", "training")).lower()
    dataset = str(job.get("dataset", "MNIST")).upper()
    model = str(job.get("model", "CNN")).upper()
    if workload != "training" or dataset != "MNIST" or model not in {"CNN", "CONVNET"}:
        set_job_status(job_id, "FAILED", error_message=
            f"No local execution adapter yet for workload={workload}, model={model}, dataset={dataset}")
        return False
    if not os.path.isfile(config.TRAIN_SCRIPT):
        set_job_status(job_id, "FAILED", error_message=f"Training script not found: {config.TRAIN_SCRIPT}")
        return False
    sampler = GPUSampler(job_id)
    started = time.time()
    set_job_status(job_id, "RUNNING", started_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
                   worker_id=config.WORKER_ID)
    set_worker_status("BUSY", current_job_id=job_id)
    sampler.start()
    try:
        completed = subprocess.run([sys.executable, config.TRAIN_SCRIPT],
            cwd=str(Path(config.TRAIN_SCRIPT).resolve().parent.parent),
            capture_output=True, text=True, check=False)
        elapsed = round(time.time() - started, 3)
        if completed.returncode == 0:
            set_job_status(job_id, "COMPLETED", completed_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
                           execution_seconds=elapsed, execution_device="local_cuda")
            print(completed.stdout[-3000:])
            return True
        set_job_status(job_id, "FAILED", error_message=completed.stderr[-3000:], execution_seconds=elapsed)
        print(completed.stdout[-1000:]); print(completed.stderr[-3000:])
        return False
    except Exception as exc:
        set_job_status(job_id, "FAILED", error_message=str(exc))
        traceback.print_exc()
        return False
    finally:
        sampler.stop_and_save()
        set_worker_status("AVAILABLE", current_job_id="")

def run_once():
    receive_and_persist()
    pending = get_waiting_jobs()
    if not pending:
        print("No WAITING jobs in DynamoDB.")
        return
    jobs = [to_live_scheduler_job(item) for item in pending]
    result = plan(jobs)
    print(f"Scheduler: selected={result['total_selected']} waiting={result['total_waiting']}")
    for waiting in result["waiting_jobs"]:
        set_job_status(waiting["job_id"], "WAITING")
    # Member 2 reserves each physical GPU once per pass. This worker executes sequentially,
    # then loops and re-evaluates remaining WAITING jobs with fresh CUDA free-memory data.
    for selected in result["selected_jobs"]:
        set_job_status(selected["job_id"], "READY", assigned_gpu=int(selected["assigned_gpu"]),
                       gpu_name=str(selected["gpu_name"]))
        execute_job(selected)

def main():
    parser = argparse.ArgumentParser(description="DynamoML hybrid local GPU worker")
    parser.add_argument("--once", action="store_true", help="receive, schedule and execute one pass")
    parser.add_argument("--check", action="store_true", help="verify AWS identity/resources and CUDA without consuming messages")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; refusing to start GPU worker")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU worker: {gpu_name}")
    if args.check:
        sts = __import__('integration.aws_clients', fromlist=['_session'])._session.client('sts')
        print("AWS identity:", sts.get_caller_identity())
        print("SQS:", sqs.get_queue_attributes(QueueUrl=config.SCHEDULED_QUEUE_URL,
              AttributeNames=["QueueArn"])['Attributes']['QueueArn'])
        from .aws_clients import jobs_table, gpu_table
        print("DynamoDB tables:", jobs_table.table_name, gpu_table.table_name)
        print("CUDA:", torch.cuda.get_device_name(0))
        return
    register_worker(gpu_name)
    if args.once:
        run_once(); return
    print("Worker polling. Ctrl+C to stop.")
    while True:
        run_once()
        time.sleep(config.POLL_SECONDS)

if __name__ == "__main__":
    main()
