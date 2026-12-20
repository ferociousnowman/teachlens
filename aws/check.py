from __future__ import annotations

import sys

from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from backend.app import aws
from backend.app.config import TABLES, get_settings

HINTS = {
    "NoCredentials": "no AWS session found: run aws login for the configured AWS_PROFILE",
    "AccessDenied": "check this action's IAM permissions and any project service control policy",
    "AccessDeniedException": "no permission for this call (see the message: an IAM policy or an organization SCP)",
    "ResourceNotFoundException": "resource missing in this account or Region: confirm before creating it",
    "NoSuchBucket": "bucket missing in this account: confirm its name before creating it",
}


def _err(exc: Exception) -> str:
    if isinstance(exc, NoCredentialsError):
        return HINTS["NoCredentials"]
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        msg = exc.response.get("Error", {}).get("Message", "")
        return f"{code}: {msg} -> {HINTS.get(code, 'see the message')}"
    return f"{type(exc).__name__}: {exc}"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    s = get_settings()
    checks = []
    def check(name, fn):
        try:
            detail = fn()
            checks.append(True)
            print(f"OK    {name}: {detail}")
        except (ClientError, BotoCoreError, RuntimeError) as exc:
            checks.append(False)
            print(f"FAIL  {name}: {_err(exc)}")

    def identity():
        who = aws.client("sts").get_caller_identity()
        return f"account {who['Account']}, {who['Arn'].split(':')[-1]}, region {s.region}"

    def bucket():
        b = s.require_bucket()
        s3 = aws.client("s3")
        key = "healthcheck/teachlens-check.txt"
        s3.put_object(Bucket=b, Key=key, Body=b"ok")
        s3.get_object(Bucket=b, Key=key)["Body"].read()
        s3.delete_object(Bucket=b, Key=key)
        return f"write, read and delete in s3://{b}"

    def tables():
        ddb = aws.client("dynamodb")
        names = [s.table(t) for t in TABLES]
        for n in names:
            ddb.describe_table(TableName=n)
        return ", ".join(names)

    def transcribe():
        aws.client("transcribe").list_transcription_jobs(MaxResults=1)
        return f"API reachable (language {s.language})"

    def cloudwatch_logs():
        if not s.log_group:
            return "off (TEACHLENS_LOG_GROUP is empty)"
        groups = aws.client("logs").describe_log_groups(logGroupNamePrefix=s.log_group)["logGroups"]
        found = any(g["logGroupName"] == s.log_group for g in groups)
        return f"{s.log_group} {'exists' if found else 'is made on the first run (or by python -m aws.create)'}"

    check("identity", identity)
    check("CloudWatch Logs", cloudwatch_logs)
    if s.storage != "local":
        check("S3 bucket", bucket)
    if s.db != "local":
        check("DynamoDB tables", tables)
    if s.transcriber == "aws":
        check("Transcribe", transcribe)
    ok = all(checks)
    if not ok:
        print("\nFix the FAIL lines above, then run this again.")
    else:
        print("\nAWS infrastructure checks passed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
