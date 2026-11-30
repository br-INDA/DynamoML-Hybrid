import json
from aws_config import sqs, INCOMING_QUEUE


def get_queue_url(queue_name):
    response = sqs.get_queue_url(
        QueueName=queue_name
    )
    return response["QueueUrl"]


def send_job(job_data):
    queue_url = get_queue_url(INCOMING_QUEUE)

    response = sqs.send_message(
        QueueUrl=queue_url,
        MessageBody=json.dumps(job_data)
    )

    print("JOB SUCCESSFULLY SENT TO SQS!")
    print("Message ID:", response["MessageId"])

    return response["MessageId"]


def receive_jobs():
    queue_url = get_queue_url(INCOMING_QUEUE)

    response = sqs.receive_message(
        QueueUrl=queue_url,
        MaxNumberOfMessages=5,
        WaitTimeSeconds=10
    )

    return response.get("Messages", [])
