from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from backend.app import main
from backend.app.config import get_settings
from backend.app.services import get_services, reset_services
from backend.app.storage import lecture_key
from backend.pipeline.media import make_test_video
from tests.fakes import FakeGemini, FakeTranscribe
from tests.test_pipeline import LECTURE, QUIZ_REPLY


class SyncJobs:
    def submit(self, fn, *args):
        fn(*args)


@pytest.fixture
def api(monkeypatch, tmp_path):
    for k, v in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_SESSION_TOKEN": "testing",
                 "AWS_REGION": "us-east-1", "AWS_DEFAULT_REGION": "us-east-1", "TEACHLENS_BUCKET": "teachlens-test",
                 "TEACHLENS_DATA_DIR": str(tmp_path / "lectures"), "TEACHLENS_GESTURE_FPS": "10",
                 "GEMINI_API_KEY": "testing"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    reset_services()
    with mock_aws():
        from aws.create import create_bucket, create_tables
        from backend.app import aws
        create_bucket(aws.client("s3"), get_settings(), log=lambda *a: None)
        create_tables(aws.client("dynamodb"), get_settings(), log=lambda *a: None)
        svc = get_services()
        svc.transcribe = FakeTranscribe(svc.storage.s3, LECTURE)
        monkeypatch.setattr(main, "make_gemini_client", lambda _: FakeGemini(QUIZ_REPLY))
        monkeypatch.setattr(main, "_jobs", SyncJobs())
        yield TestClient(main.app), svc
    reset_services()


def _new_lecture(client, **extra) -> str:
    r = client.post("/lectures/upload-url", json={"title": "Heat loss in winter", "filename": "phone.MOV",
                                                 "content_type": "video/quicktime", **extra})
    assert r.status_code == 200, r.text
    return r.json()["lecture_id"]


def test_upload_url_creates_a_lecture(api):
    client, svc = api
    r = client.post("/lectures/upload-url", json={"title": "Heat loss", "filename": "a.mp4",
                                                 "slides_filename": "s.pdf", "terms": ["conduction"]})
    body = r.json()
    lid = body["lecture_id"]
    assert body["video"]["key"] == f"lectures/{lid}/raw/original.mp4"
    assert "X-Amz-Signature" in body["video"]["url"] and body["video"]["headers"] == {"Content-Type": "video/mp4"}
    assert body["slides"]["key"] == f"lectures/{lid}/raw/slides.pdf"
    lec = client.get(f"/lectures/{lid}").json()
    assert lec["status"] == "uploading" and lec["terms"] == ["conduction"]
    assert list(lec["stages"]) == ["ingest", "transcribe", "keyframes", "landmarks", "gestures", "signs",
                                   "gesture_frames", "visuals", "fusion", "knowledge", "index"]
    assert [x["lecture_id"] for x in client.get("/lectures").json()] == [lid]
    assert client.post("/lectures/upload-url", json={"title": "x", "filename": "a.exe"}).status_code == 400


def test_process_needs_the_upload_first(api):
    client, _ = api
    lid = _new_lecture(client)
    r = client.post(f"/lectures/{lid}/process")
    assert r.status_code == 409 and "upload" in r.json()["detail"]
    assert client.post("/lectures/nope/process").status_code == 404


def test_end_to_end_upload_process_and_read_back(api, tmp_path, monkeypatch):
    client, svc = api
    from backend.pipeline import runner
    monkeypatch.setattr(runner.STAGE_BY_NAME["visuals"], "fn", lambda ctx: (_ for _ in ()).throw(runner.SkipStage("Nova vision not part of this test")))
    lid = _new_lecture(client, terms=["conduction", "thermal resistance"])
    video = make_test_video(tmp_path / "phone.mov", seconds=15, size="640x360", rate=24)
    svc.storage.put_file(video, lecture_key(lid, "raw/original.mov"))

    r = client.post(f"/lectures/{lid}/process", json={"fresh": True})
    assert r.status_code == 200, r.text
    lec = client.get(f"/lectures/{lid}").json()
    states = {k: v["state"] for k, v in lec["stages"].items()}
    assert lec["status"] == "ready", lec["stages"]
    for stage in ("ingest", "transcribe", "keyframes", "landmarks", "gestures", "fusion"):
        assert states[stage] == "done", (stage, lec["stages"][stage])
    assert states["visuals"] == "skipped" and states["knowledge"] == "done" and states["index"] == "done"
    assert lec["duration"] == pytest.approx(15, abs=0.2)
    assert {"video.mp4", "transcript.json", "frames.json", "landmarks.json.gz", "gestures.json",
            "events.json"} <= set(lec["artifacts"])

    job = next(iter(svc.transcribe.jobs.values()))
    assert job["Media"]["MediaFileUri"] == f"s3://teachlens-test/lectures/{lid}/video.mp4"
    assert job["LanguageCode"] == "en-IN" and job["Settings"]["VocabularyName"] == f"teachlens-{lid}"
    assert svc.transcribe.vocabularies[f"teachlens-{lid}"] == ["conduction", "thermal-resistance"]

    transcript = client.get(f"/lectures/{lid}/artifacts/transcript.json").json()
    assert transcript["segments"][0]["text"] == "Today we look at heat loss in winter."
    frames = client.get(f"/lectures/{lid}/artifacts/frames.json").json()["frames"]
    assert frames and frames[0]["s3_key"] == f"lectures/{lid}/frames/{frames[0]['frame_id']}.jpg"
    assert svc.storage.exists(frames[0]["s3_key"])
    lm = client.get(f"/lectures/{lid}/artifacts/landmarks.json.gz")
    assert lm.headers["content-encoding"] == "gzip" and lm.json()["sample_fps"] == 10
    assert "events" in client.get(f"/lectures/{lid}/artifacts/events.json").json()

    url = client.get(f"/lectures/{lid}/video-url").json()["url"]
    assert f"lectures/{lid}/video.mp4" in url and "X-Amz-Signature" in url
    redirect = client.get(f"/lectures/{lid}/frames/{frames[0]['frame_id']}", follow_redirects=False)
    assert redirect.status_code == 307 and "X-Amz-Signature" in redirect.headers["location"]


def test_failed_transcribe_marks_the_lecture_failed(api, tmp_path):
    client, svc = api
    svc.transcribe = FakeTranscribe(svc.storage.s3, LECTURE, fail=True)
    lid = _new_lecture(client)
    svc.storage.put_file(make_test_video(tmp_path / "v.mov", seconds=2), lecture_key(lid, "raw/original.mov"))
    client.post(f"/lectures/{lid}/process")
    lec = client.get(f"/lectures/{lid}").json()
    assert lec["status"] == "failed" and lec["failed_stage"] == "transcribe"
    assert "fake failure" in lec["stages"]["transcribe"]["message"]
    assert lec["stages"]["fusion"]["state"] == "skipped"
    assert lec["stages"]["gestures"]["state"] == "done", "the vision branch still finished"


def test_artifacts_only_from_the_contract_list(api):
    client, svc = api
    lid = _new_lecture(client)
    assert client.get(f"/lectures/{lid}/artifacts/events.json").status_code == 404
    assert client.get(f"/lectures/{lid}/artifacts/raw%2Foriginal.mov").status_code == 404
    assert client.get(f"/lectures/{lid}/artifacts/..%2F..%2Fsecrets.json").status_code == 404
    assert client.get(f"/lectures/{lid}/frames/..%2Fx").status_code == 404


def test_quiz_create_take_and_score(api):
    client, svc = api
    lid = _new_lecture(client)
    assert client.post(f"/lectures/{lid}/quiz").status_code == 409
    from backend.pipeline.transcribe import to_transcript
    from tests.fakes import transcribe_raw
    svc.storage.put_json(lecture_key(lid, "transcript.json"), to_transcript(transcribe_raw(LECTURE), duration=20))

    quiz = client.post(f"/lectures/{lid}/quiz", json={"n": 3, "level": "beginner"}).json()
    assert len(quiz["questions"]) == 3 and quiz["level"] == "beginner"
    assert all("answer" not in q and "explanation" not in q for q in quiz["questions"]), "students must not see answers"
    assert svc.storage.exists(lecture_key(lid, "quiz.json"))
    assert client.get(f"/quizzes/{quiz['quiz_id']}").json() == quiz

    assert client.post(f"/quizzes/{quiz['quiz_id']}/submit", json={"answers": [0]}).status_code == 400
    res = client.post(f"/quizzes/{quiz['quiz_id']}/submit", json={"user": "asha", "answers": [0, 1, None]}).json()
    assert (res["score"], res["total"]) == (2, 3)
    assert res["results"][2]["source_time"] == 7.0
    assert [a["score"] for a in client.get("/users/asha/progress").json()] == [2]


def test_corrections_are_stored_and_applied_on_request(api):
    client, svc = api
    lid = _new_lecture(client)
    gestures = {"events": [{"id": "g0001", "label": "fist", "start": 1, "end": 2}]}
    svc.storage.put_json(lecture_key(lid, "gestures.json"), gestures)
    r = client.post(f"/lectures/{lid}/corrections",
                    json={"file": "gestures", "item_id": "g0001", "new_value": "open_palm", "old_value": "fist"})
    assert r.status_code == 200 and r.json()["author"] == "demo-instructor"
    assert len(client.get(f"/lectures/{lid}/corrections").json()) == 1
    assert client.get(f"/lectures/{lid}/artifacts/gestures.json").json() == gestures
    fixed = client.get(f"/lectures/{lid}/artifacts/gestures.json?with_corrections=true").json()["events"][0]
    assert fixed["label"] == "open_palm" and fixed["corrected_from"] == {"label": "fist"}


def test_chat_needs_knowledge_then_logs_questions(api, monkeypatch):
    client, svc = api
    lid = _new_lecture(client)
    body = {"lecture_id": lid, "question": "Why do windows lose heat?", "at_time": 12.5}
    r = client.post("/chat", json=body)
    assert r.status_code == 409 and "knowledge" in r.json()["detail"]

    def tutor(req):
        return {"answer": "Through conduction.", "answerable": True,
                "citations": [{"start": 6.0, "end": 8.0, "excerpt": "First, conduction.", "frame_id": "f0006000"}]}

    monkeypatch.setattr(main, "_tutor", lambda: tutor)
    out = client.post("/chat", json=body).json()
    assert out["citations"][0]["frame_url"] == f"/lectures/{lid}/frames/f0006000"
    logged = client.get(f"/lectures/{lid}/questions").json()
    assert logged[0]["question"] == "Why do windows lose heat?" and logged[0]["at_time"] == 12.5


def test_command_line_run_and_status(api, tmp_path, capsys):
    from backend.pipeline.__main__ import main as cli
    client, svc = api
    video = make_test_video(tmp_path / "Heat Loss.mp4", seconds=15)
    out = tmp_path / "sample"
    assert cli(["run", str(video), "--title", "Heat loss", "--terms", "conduction", "--copy-to", str(out)]) == 0
    lec = client.get("/lectures/heat-loss").json()
    assert lec["status"] == "ready" and lec["title"] == "Heat loss"
    assert svc.storage.exists("lectures/heat-loss/raw/original.mp4")
    assert (out / "transcript.json").exists() and (out / "events.json").exists()
    assert cli(["status", "heat-loss"]) == 0
    assert "transcribe      done" in capsys.readouterr().out
    from tools.validate import validate_dir
    assert validate_dir(out)[1] == []


def test_health(api):
    client, _ = api
    assert client.get("/health").json()["bucket_set"] is True

