from aws_config import session

def test_connection():
    sts = session.client("sts")

    identity = sts.get_caller_identity()

    print("AWS CONNECTION SUCCESSFUL!")
    print("AWS Account:", identity["Account"])

    sqs = session.client("sqs")
    queues = sqs.list_queues()

    print("\nAVAILABLE SQS QUEUES:")

    for queue in queues.get("QueueUrls", []):
        print(queue.split("/")[-1])

    dynamodb = session.client("dynamodb")
    tables = dynamodb.list_tables()

    print("\nAVAILABLE DYNAMODB TABLES:")

    for table in tables["TableNames"]:
        print(table)


if __name__ == "__main__":
    test_connection()
