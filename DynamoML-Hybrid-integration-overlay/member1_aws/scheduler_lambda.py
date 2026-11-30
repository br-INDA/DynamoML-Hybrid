
import json
import os
import time
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

AWS_REGION = "us-east-1"
LEASE_SECONDS = 120

sqs = boto3.client("sqs", region_name=AWS_REGION)
dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)

SCHEDULED_QUEUE = os.environ["SCHEDULED_QUEUE_URL"]
JOBS_TABLE = os.environ["JOBS_TABLE"]

table = dynamodb.Table(JOBS_TABLE)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def claim_job(job_id):
    now = int(time.time())

    try:
        table.update_item(
            Key={"job_id": job_id},
            UpdateExpression=(
                "SET #s = :scheduling, "
                "scheduling_started_at = :started, "
                "lease_expires_at = :lease "
                "ADD scheduling_attempts :one"
            ),
            ConditionExpression=(
                "attribute_exists(job_id) AND "
                "(#s = :queued OR "
                "(#s = :scheduling AND lease_expires_at < :now))"
            ),
            ExpressionAttributeNames={
                "#s": "status"
            },
            ExpressionAttributeValues={
                ":queued": "QUEUED",
                ":scheduling": "SCHEDULING",
                ":started": utc_now(),
                ":lease": now + LEASE_SECONDS,
                ":now": now,
                ":one": 1
            }
        )
        return True

    except ClientError as error:
        if error.response["Error"]["Code"] == "ConditionalCheckFailedException":
            return False
        raise


def mark_scheduled(job_id):
    table.update_item(
        Key={"job_id": job_id},
        UpdateExpression=(
            "SET #s = :scheduled "
            "REMOVE lease_expires_at"
        ),
        ConditionExpression="#s = :scheduling",
        ExpressionAttributeNames={
            "#s": "status"
        },
        ExpressionAttributeValues={
            ":scheduled": "SCHEDULED",
            ":scheduling": "SCHEDULING"
        }
    )


def lambda_handler(event, context):
    batch_item_failures = []

    for record in event.get("Records", []):
        message_id = record["messageId"]

        try:
            job = json.loads(record["body"])
            job_id = job["job_id"]

            print("Processing job:", job_id)

            claimed = claim_job(job_id)

            if not claimed:
                response = table.get_item(
                    Key={"job_id": job_id},
                    ConsistentRead=True
                )
                existing_job = response.get("Item")

                if not existing_job:
                    raise ValueError(
                        f"Job not found in DynamoDB: {job_id}"
                    )

                status = existing_job.get("status")

                if status == "SCHEDULED":
                    print("Already scheduled:", job_id)
                    continue

                if status == "SCHEDULING":
                    print("Scheduling lease still active:", job_id)
                    raise RuntimeError(
                        f"Job currently being scheduled: {job_id}"
                    )

                print("Job not eligible for scheduling:", job_id, status)
                continue

            # Forward the job. Include its stable ID for worker deduplication.
            sqs.send_message(
                QueueUrl=SCHEDULED_QUEUE,
                MessageBody=json.dumps(job)
            )

            mark_scheduled(job_id)

            print("Successfully scheduled job:", job_id)

        except Exception as error:
            print("Failed message:", message_id)
            print("Error:", str(error))

            batch_item_failures.append({
                "itemIdentifier": message_id
            })

    return {
        "batchItemFailures": batch_item_failures
    }

