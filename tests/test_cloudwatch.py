from __future__ import annotations

import json

from botocore.exceptions import ClientError
from moto import mock_aws

from backend.app import aws
from backend.app.cloudwatch import CloudWatchLog, console_url
from backend.app.storage import lecture_key
from backend.pipeline.media import make_test_video
from tests.test_backend_api import _new_lecture, api


def _events(group: str) -> list[str]:
    logs = aws.client("logs")
    out = []
    for stream in logs.describe_log_streams(logGroupName=group)["logStreams"]:
        out += [e["message"] for e in logs.get_log_events(logGroupName=group, logStreamName=stream["logStreamName"],
                                                            startFromHead=True)["events"]]
    return out


def test_console_url():
    url = console_url("us-east-1", "/teachlens/pipeline", "lec_1/2026-12-20T10-00-00Z")
    assert url == ("https://us-east-1.console.aws.amazon.com/cloudwatch/home?region=us-east-1#logsV2:log-groups/"
                   "log-group/$252Fteachlens$252Fpipeline/log-events/lec_1$252F2026-12-20T10-00-00Z")


def test_events_reach_cloudwatch(monkeypatch):
    for k, v in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_REGION": "us-east-1"}.items():
        monkeypatch.setenv(k, v)
    aws.reset()
    with mock_aws():
        log, note = CloudWatchLog.open(aws.client("logs"), "/teachlens/test", "lec_1", "us-east-1")
        assert note == "" and log.stream.startswith("lec_1/")
        log.write("ingest: running")
        log.event(event="stage", stage="ingest", state="done", seconds=1.5)
        log.flush()
        msgs = _events("/teachlens/test")
        assert msgs[0] == "ingest: running" and json.loads(msgs[1])["state"] == "done"
        again, _ = CloudWatchLog.open(aws.client("logs"), "/teachlens/test", "lec_2", "us-east-1")
        assert again is not None, "an existing log group is reused"
    aws.reset()


def test_a_cloudwatch_outage_never_stops_the_pipeline():
    class Broken:
        def create_log_group(self, **kw):
            pass

        def put_retention_policy(self, **kw):
            pass

        def create_log_stream(self, **kw):
            pass

        def put_log_events(self, **kw):
            raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "PutLogEvents")

    log = CloudWatchLog(Broken(), "/g", "s", "us-east-1")
    log.write("a")
    log.flush()
    assert "slow down" in log.error
    log.write("b")
    log.flush()

    class Denied(Broken):
        def create_log_group(self, **kw):
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "CreateLogGroup")

    off, note = CloudWatchLog.open(Denied(), "/g", "lec", "us-east-1")
    assert off is None and "CloudWatch Logs off" in note


def test_pipeline_stages_are_logged_to_cloudwatch(api, tmp_path):
    client, svc = api
    svc.settings.log_group = "/teachlens/pipeline"
    lid = _new_lecture(client)
    svc.storage.put_file(make_test_video(tmp_path / "v.mov", seconds=15), lecture_key(lid, "raw/original.mov"))
    assert client.post(f"/lectures/{lid}/process").status_code == 200
    lec = client.get(f"/lectures/{lid}").json()
    assert lec["status"] == "ready" and "logsV2:log-groups/log-group/$252Fteachlens$252Fpipeline" in lec["log_url"]
    events = [json.loads(m) for m in _events("/teachlens/pipeline") if m.startswith("{")]
    stages = {e["stage"]: e["state"] for e in events if e["event"] == "stage"}
    assert stages["ingest"] == "done" and stages["transcribe"] == "done" and stages["fusion"] == "done"
    assert len(stages) == 11
    assert events[0]["event"] == "pipeline_started" and events[-1] == {
        "event": "pipeline_finished", "lecture_id": lid, "status": "ready", "seconds": events[-1]["seconds"], "failed": []}
