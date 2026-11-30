from datetime import datetime, timezone
from boto3.dynamodb.conditions import Attr
from .aws_clients import jobs_table, gpu_table
from . import config

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def get_waiting_jobs():
    # MLJobs has only the job_id partition key. Scan is acceptable for this small prototype;
    # use a GSI for larger deployments rather than adding an unapproved schema change.
    items = []
    kwargs = {"FilterExpression": Attr("status").eq("WAITING")}
    while True:
        page = jobs_table.scan(**kwargs)
        items.extend(page.get("Items", []))
        if "LastEvaluatedKey" not in page:
            break
        kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    return items

def persist_received_job(job):
    job_id = job["job_id"]
    existing = jobs_table.get_item(Key={"job_id": job_id}).get("Item", {})
    merged = dict(existing)
    merged.update(job)
    merged["status"] = "WAITING"
    merged["worker_id"] = config.WORKER_ID
    merged["updated_at"] = utc_now()
    # Preserve existing item attributes while persisting a durable copy before deleting SQS.
    jobs_table.put_item(Item=merged)

def set_job_status(job_id, status, **fields):
    names = {"#status": "status"}
    values = {":status": status, ":updated": utc_now()}
    expr = "SET #status = :status, updated_at = :updated"
    for i, (key, value) in enumerate(fields.items()):
        nk, vk = f"#k{i}", f":v{i}"
        names[nk] = key
        values[vk] = value
        expr += f", {nk} = {vk}"
    jobs_table.update_item(Key={"job_id": job_id}, UpdateExpression=expr,
                           ExpressionAttributeNames=names, ExpressionAttributeValues=values)

def register_worker(gpu_name, status="AVAILABLE"):
    gpu_table.put_item(Item={"worker_id": config.WORKER_ID, "gpu_name": gpu_name,
                             "status": status, "updated_at": utc_now()})

def set_worker_status(status, **fields):
    names = {"#status": "status"}
    values = {":status": status, ":updated": utc_now()}
    expr = "SET #status = :status, updated_at = :updated"
    for i, (key, value) in enumerate(fields.items()):
        names[f"#k{i}"] = key
        values[f":v{i}"] = value
        expr += f", #k{i} = :v{i}"
    gpu_table.update_item(Key={"worker_id": config.WORKER_ID}, UpdateExpression=expr,
                          ExpressionAttributeNames=names, ExpressionAttributeValues=values)
