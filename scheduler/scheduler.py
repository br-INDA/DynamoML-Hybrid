import json

from aws_config import (
    sqs,
    INCOMING_QUEUE,
    SCHEDULED_QUEUE
)


def get_queue_url(queue_name):
    response = sqs.get_queue_url(
        QueueName=queue_name
    )
    return response["QueueUrl"]


def schedule_jobs():

    incoming_url = get_queue_url(INCOMING_QUEUE)
    scheduled_url = get_queue_url(SCHEDULED_QUEUE)

    response = sqs.receive_message(
        QueueUrl=incoming_url,
        MaxNumberOfMessages=5,
        WaitTimeSeconds=10
    )

    messages = response.get("Messages", [])

    if not messages:
        print("No jobs waiting in the queue.")
        return

    for message in messages:

        job = json.loads(message["Body"])

        print("Scheduling job:", job["job_id"])

        sqs.send_message(
            QueueUrl=scheduled_url,
            MessageBody=json.dumps(job)
        )

        sqs.delete_message(
            QueueUrl=incoming_url,
            ReceiptHandle=message["ReceiptHandle"]
        )

        print("Job moved to scheduled queue!")


if __name__ == "__main__":
    schedule_jobs()
