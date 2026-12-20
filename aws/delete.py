from __future__ import annotations

import argparse
import sys

from botocore.exceptions import ClientError

from backend.app import aws
from backend.app.config import TABLES, get_settings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m aws.delete")
    ap.add_argument("--yes", action="store_true", help="really delete")
    a = ap.parse_args(argv)
    s = get_settings()
    s3, ddb, tr = aws.client("s3"), aws.client("dynamodb"), aws.client("transcribe")
    bucket = s.require_bucket()

    tables = []
    for t in TABLES:
        try:
            ddb.describe_table(TableName=s.table(t))
            tables.append(s.table(t))
        except ClientError:
            pass
    try:
        jobs = [j["TranscriptionJobName"] for page in tr.get_paginator("list_transcription_jobs").paginate(JobNameContains="teachlens-")
                for j in page.get("TranscriptionJobSummaries", [])]
        vocabs = [v["VocabularyName"] for v in tr.list_vocabularies(NameContains="teachlens-", MaxResults=100).get("Vocabularies", [])]
    except ClientError:
        jobs, vocabs = [], []
    try:
        s3.head_bucket(Bucket=bucket)
        has_bucket = True
    except ClientError:
        has_bucket = False

    print(f"bucket: {bucket if has_bucket else '(none)'}")
    print(f"tables: {', '.join(tables) or '(none)'}")
    print(f"Transcribe jobs: {len(jobs)}, vocabularies: {len(vocabs)}")
    logs = aws.client("logs")
    log_groups = []
    if s.log_group:
        try:
            log_groups = [g["logGroupName"] for g in logs.describe_log_groups(logGroupNamePrefix=s.log_group)["logGroups"]
                          if g["logGroupName"] == s.log_group]
        except ClientError:
            pass
    print(f"CloudWatch log groups: {', '.join(log_groups) or '(none)'}")
    try:
        kbs = aws.client("bedrock-agent").list_knowledge_bases(maxResults=50).get("knowledgeBaseSummaries", [])
        for kb in kbs:
            print(f"Knowledge Base (delete in the Bedrock console): {kb['name']} {kb['knowledgeBaseId']}")
    except ClientError:
        pass
    if not a.yes:
        print("\nNothing deleted. Run again with --yes to delete the above.")
        return 0

    if has_bucket:
        for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket):
            objs = [{"Key": o["Key"], "VersionId": o["VersionId"]} for o in page.get("Versions", []) + page.get("DeleteMarkers", [])]
            for i in range(0, len(objs), 1000):
                s3.delete_objects(Bucket=bucket, Delete={"Objects": objs[i:i + 1000], "Quiet": True})
        s3.delete_bucket(Bucket=bucket)
        print(f"deleted bucket {bucket}")
    for t in tables:
        ddb.delete_table(TableName=t)
        print(f"deleted table {t}")
    for j in jobs:
        tr.delete_transcription_job(TranscriptionJobName=j)
    for v in vocabs:
        tr.delete_vocabulary(VocabularyName=v)
    print(f"deleted {len(jobs)} Transcribe jobs and {len(vocabs)} vocabularies")
    for g in log_groups:
        logs.delete_log_group(logGroupName=g)
        print(f"deleted log group {g}")
    return 0


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        _s.reconfigure(errors="replace")
    sys.exit(main())
