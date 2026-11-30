from datetime import datetime, timezone

from aws_config import dynamodb, GPU_TABLE

gpu_table = dynamodb.Table(GPU_TABLE)


def register_gpu_worker(worker_id, gpu_name):

    worker = {
        "worker_id": worker_id,
        "gpu_name": gpu_name,
        "status": "AVAILABLE",
        "registered_at": datetime.now(timezone.utc).isoformat()
    }

    gpu_table.put_item(Item=worker)

    print("GPU WORKER REGISTERED SUCCESSFULLY!")
    print("Worker ID:", worker_id)
    print("GPU:", gpu_name)


def get_gpu_workers():

    response = gpu_table.scan()

    return response.get("Items", [])


if __name__ == "__main__":
    register_gpu_worker(
        worker_id="gpu-worker-01",
        gpu_name="NVIDIA GPU"
    )

    print("\nREGISTERED GPU WORKERS:")
    for worker in get_gpu_workers():
        print(worker)
def update_worker_status(worker_id, status):

    gpu_table.update_item(
        Key={"worker_id": worker_id},
        UpdateExpression="SET #s = :status",
        ExpressionAttributeNames={
            "#s": "status"
        },
        ExpressionAttributeValues={
            ":status": status
        }
    )

    print("WORKER STATUS UPDATED:", status)
