from __future__ import annotations

import sys

from botocore.exceptions import ClientError

from backend.app import aws
from backend.app.config import TABLES, Settings, get_settings


def create_bucket(s3, settings: Settings, log=print) -> None:
    bucket = settings.require_bucket()
    try:
        s3.head_bucket(Bucket=bucket)
        log(f"bucket {bucket}: exists")
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        if code in ("403", "AccessDenied"):
            raise RuntimeError(f"bucket {bucket} belongs to another account; pick another TEACHLENS_BUCKET") from exc
        kwargs = {"Bucket": bucket}
        if settings.region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": settings.region}
        s3.create_bucket(**kwargs)
        log(f"bucket {bucket}: created in {settings.region}")
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
    origins = settings.cors_origins + ["*"] if "*" not in settings.cors_origins else settings.cors_origins
    s3.put_bucket_cors(Bucket=bucket, CORSConfiguration={"CORSRules": [{
        "AllowedOrigins": origins, "AllowedMethods": ["GET", "PUT", "HEAD"], "AllowedHeaders": ["*"],
        "ExposeHeaders": ["ETag"], "MaxAgeSeconds": 3000}]})
    log(f"bucket {bucket}: private, encrypted, CORS for presigned uploads")


def create_tables(dynamodb_client, settings: Settings, log=print, wait: bool = True) -> list[str]:
    names = []
    for logical, (pk, sk) in TABLES.items():
        name = settings.table(logical)
        names.append(name)
        keys = [{"AttributeName": pk, "KeyType": "HASH"}]
        attrs = [{"AttributeName": pk, "AttributeType": "S"}]
        if sk:
            keys.append({"AttributeName": sk, "KeyType": "RANGE"})
            attrs.append({"AttributeName": sk, "AttributeType": "S"})
        try:
            dynamodb_client.create_table(TableName=name, KeySchema=keys, AttributeDefinitions=attrs,
                                         BillingMode="PAY_PER_REQUEST",
                                         Tags=[{"Key": "project", "Value": "teachlens"}])
            log(f"table {name}: created")
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ResourceInUseException":
                raise
            log(f"table {name}: exists")
    if wait:
        waiter = dynamodb_client.get_waiter("table_exists")
        for name in names:
            waiter.wait(TableName=name, WaiterConfig={"Delay": 2, "MaxAttempts": 60})
    return names


def create_log_group(logs, settings: Settings, log=print) -> None:
    from backend.app.cloudwatch import console_url, ensure_group
    if not settings.log_group:
        log("CloudWatch Logs: off (TEACHLENS_LOG_GROUP is empty)")
        return
    ensure_group(logs, settings.log_group)
    log(f"log group {settings.log_group}: ready, kept 14 days\n  {console_url(settings.region, settings.log_group)}")


def main() -> int:
    settings = get_settings()
    failed = False
    steps = [("CloudWatch Logs", lambda: create_log_group(aws.client("logs"), settings))]
    if settings.storage != "local":
        steps.append(("S3", lambda: create_bucket(aws.client("s3"), settings)))
    if settings.db != "local":
        steps.append(("DynamoDB", lambda: create_tables(aws.client("dynamodb"), settings)))
    for name, step in steps:
        try:
            step()
        except (RuntimeError, ClientError) as exc:
            print(f"error ({name}): {exc}", file=sys.stderr)
            failed = True
    if failed:
        return 1
    print("\nDone. Next: python -m aws.check")
    return 0


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        _s.reconfigure(errors="replace")
    sys.exit(main())
