import boto3
from . import config

def session():
    kwargs = {"region_name": config.AWS_REGION}
    if config.AWS_PROFILE:
        kwargs["profile_name"] = config.AWS_PROFILE
    return boto3.Session(**kwargs)

_session = session()
sqs = _session.client("sqs")
dynamodb = _session.resource("dynamodb")
jobs_table = dynamodb.Table(config.JOBS_TABLE)
gpu_table = dynamodb.Table(config.GPU_TABLE)
