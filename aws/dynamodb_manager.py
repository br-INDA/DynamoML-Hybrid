from datetime import datetime, timezone
from aws_config import dynamodb, JOBS_TABLE

jobs_table = dynamodb.Table(JOBS_TABLE)


def save_job(job):

    job["created_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    jobs_table.put_item(Item=job)

    print("JOB SAVED IN DYNAMODB!")


def get_job(job_id):

    response = jobs_table.get_item(
        Key={"job_id": job_id}
    )

    return response.get("Item")


def update_job_status(job_id, status):

    jobs_table.update_item(
        Key={"job_id": job_id},
        UpdateExpression="SET #s = :status",
        ExpressionAttributeNames={
            "#s": "status"
        },
        ExpressionAttributeValues={
            ":status": status
        }
    )

    print("JOB STATUS UPDATED:", status)
