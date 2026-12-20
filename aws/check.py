from __future__ import annotations

import json
import sys

from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from backend.app import aws
from backend.app.config import TABLES, get_settings

HINTS = {
    "NoCredentials": "no AWS keys found: put AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env",
    "AccessDenied": "your IAM user lacks this permission: attach aws/iam-policy.json",
    "AccessDeniedException": "no permission for this call (see the message: an IAM policy or an organization SCP)",
    "ValidationException": "model ID not offered here: check the Bedrock model catalog, then set it in .env",
    "ResourceNotFoundException": "not created yet: run python -m aws.create",
    "NoSuchBucket": "bucket missing: run python -m aws.create",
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

    def check(name, fn, fallback=""):
        try:
            detail = fn()
            checks.append(True)
            print(f"OK    {name}: {detail}")
        except (ClientError, BotoCoreError, RuntimeError) as exc:
            checks.append(bool(fallback))
            print(f"{'WARN' if fallback else 'FAIL'}  {name}: {_err(exc)}")
            if fallback:
                print(f"      the pipeline still runs; {fallback}")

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

    def nova():
        resp = aws.client("bedrock-runtime").converse(
            modelId=s.text_model, messages=[{"role": "user", "content": [{"text": "Reply with the word ready."}]}],
            inferenceConfig={"maxTokens": 10, "temperature": 0})
        text = "".join(c.get("text", "") for c in resp["output"]["message"]["content"]).strip()
        return f"{s.text_model} replied {text[:30]!r}"

    def embeddings():
        resp = aws.client("bedrock-runtime").invoke_model(
            modelId=s.embed_model, body=json.dumps({"inputText": "heat flows from hot to cold"}))
        vec = json.loads(resp["body"].read())["embedding"]
        return f"{s.embed_model} gave a {len(vec)}-number vector"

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
    check("Bedrock Nova", nova, "quizzes and Member 3's tutor need it")
    check("Bedrock embeddings", embeddings, "Member 3's Knowledge Base needs it")
    ok = all(checks)
    print("\nAll AWS access works." if ok else "\nFix the FAIL lines above, then run this again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
