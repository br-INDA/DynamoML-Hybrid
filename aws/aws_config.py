import boto3

AWS_PROFILE = "academy"
AWS_REGION = "us-east-1"

session = boto3.Session(
    profile_name=AWS_PROFILE,
    region_name=AWS_REGION
)

sqs = session.client("sqs")
dynamodb = session.resource("dynamodb")

INCOMING_QUEUE = "ml-incoming-jobs"
SCHEDULED_QUEUE = "ml-scheduled-jobs"

JOBS_TABLE = "MLJobs"
GPU_TABLE = "GPUResources"
