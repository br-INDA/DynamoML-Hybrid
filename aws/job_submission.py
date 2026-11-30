import uuid
from datetime import datetime, timezone

from sqs_manager import send_job
from dynamodb_manager import save_job


def submit_job():

    job = {
        "job_id": str(uuid.uuid4()),
        "job_name": "image_classification",
        "job_type": "training",
        "priority": 1,
        "framework": "pytorch",
        "status": "QUEUED",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "gpu_required": True
    }

    print("Submitting ML Job...")

    save_job(job)

    message_id = send_job(job)

    print("\nJOB SUBMISSION COMPLETED!")
    print("Job ID:", job["job_id"])
    print("SQS Message ID:", message_id)


if __name__ == "__main__":
    submit_job()
