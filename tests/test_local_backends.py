from __future__ import annotations

from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.local import LocalDB, LocalStorage, safe_key
from backend.app.services import get_services, reset_services
from backend.app.storage import lecture_key
from backend.pipeline import whisper
from backend.pipeline.media import make_test_video
from backend.pipeline.transcribe import to_transcript
from tests.fakes import FakeGemini, transcribe_raw
from tests.test_pipeline import LECTURE, QUIZ_REPLY


class SyncJobs:
    def submit(self, fn, *args):
        fn(*args)


@pytest.fixture
def local_api(monkeypatch, tmp_path):
    for k, v in {"TEACHLENS_STORAGE": "local", "TEACHLENS_DB": "local", "TEACHLENS_TRANSCRIBER": "whisper",
                 "TEACHLENS_STORE_DIR": str(tmp_path / "store"), "TEACHLENS_DATA_DIR": str(tmp_path / "lectures"),
                 "TEACHLENS_PUBLIC_URL": "http://testserver", "TEACHLENS_GESTURE_FPS": "10",
                 "GEMINI_API_KEY": "testing"}.items():
        monkeypatch.setenv(k, v)
    calls = []

    def fake_whisper(video, model_name, language, terms, duration):
        calls.append({"model": model_name, "language": language, "terms": terms})
        return to_transcript(transcribe_raw(LECTURE), duration=duration), "fake whisper"

    monkeypatch.setattr(whisper, "run_whisper", fake_whisper)
    monkeypatch.setattr(main, "_jobs", SyncJobs())
    reset_services()
    svc = get_services()
    monkeypatch.setattr(main, "make_gemini_client", lambda _: FakeGemini(QUIZ_REPLY))
    yield TestClient(main.app), svc, calls
    reset_services()


def _path(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.path}?{parts.query}"


def test_safe_keys_only():
    assert safe_key("lectures/a/video.mp4") == "lectures/a/video.mp4"
    for bad in ("../x", "lectures/../../x", "/etc/passwd", "a//b", "a\\b", ""):
        with pytest.raises(ValueError):
            safe_key(bad)


def test_whisper_words_become_a_transcript():
    w = lambda word, s, e: SimpleNamespace(word=word, start=s, end=e, probability=0.9)
    segs = [SimpleNamespace(words=[w(" Today", 0.0, 0.3), w(" we", 0.3, 0.5), w(" begin.", 0.5, 0.9)]),
            SimpleNamespace(words=[w(" First,", 3.0, 3.4), w(" conduction.", 3.5, 4.2)])]
    doc = to_transcript(whisper.to_transcribe_format(segs))
    assert [s["text"] for s in doc["segments"]] == ["Today we begin.", "First, conduction."]
    assert [x["word"] for x in doc["segments"][1]["words"]] == ["First", "conduction"]
    assert whisper.whisper_language("en-IN") == "en"


def test_local_db_matches_dynamodb_behaviour(tmp_path):
    db = LocalDB(tmp_path / "t.sqlite3")
    db.put_lecture({"lecture_id": "a", "title": "A", "created_at": "1", "stages": {"ingest": {"state": "pending"}}})
    db.put_lecture({"lecture_id": "b", "title": "B", "created_at": "2", "stages": {}})
    db.update_lecture("a", status="ready", duration=12.5)
    db.set_stage("a", "ingest", {"state": "done"})
    a = db.get_lecture("a")
    assert a["status"] == "ready" and a["duration"] == 12.5 and a["stages"]["ingest"]["state"] == "done"
    assert [x["lecture_id"] for x in db.list_lectures()] == ["b", "a"]
    assert db.get_lecture("zzz") is None
    db.log_question("a", "why?", True, 3.0, "standard")
    assert db.list_questions("a")[0]["question"] == "why?"


def test_signed_local_urls(tmp_path):
    st = LocalStorage(tmp_path, "http://x")
    url = st.presign_get("lectures/a/video.mp4", 60)
    q = dict(p.split("=") for p in urlsplit(url).query.split("&"))
    assert st.verify("GET", "lectures/a/video.mp4", int(q["expires"]), q["sig"])
    assert not st.verify("PUT", "lectures/a/video.mp4", int(q["expires"]), q["sig"])
    assert not st.verify("GET", "lectures/a/other.mp4", int(q["expires"]), q["sig"])
    assert not st.verify("GET", "lectures/a/video.mp4", 1, q["sig"])


def test_end_to_end_without_aws(local_api, tmp_path):
    client, svc, calls = local_api
    assert client.get("/health").json()["storage"] == "local"
    r = client.post("/lectures/upload-url", json={"title": "Heat loss", "filename": "phone.mov",
                                                 "content_type": "video/quicktime", "terms": ["conduction"]})
    body = r.json()
    lid, up = body["lecture_id"], body["video"]
    assert up["url"].startswith(f"http://testserver/files/lectures/{lid}/raw/original.mov?")

    video = make_test_video(tmp_path / "phone.mov", seconds=15, size="640x360")
    bad = up["url"].replace("sig=", "sig=0")
    assert client.put(_path(bad), content=b"x").status_code == 403
    put = client.put(_path(up["url"]), content=video.read_bytes(), headers=up["headers"])
    assert put.status_code == 200 and put.json()["bytes"] == video.stat().st_size

    assert client.post(f"/lectures/{lid}/process", json={"fresh": True}).status_code == 200
    lec = client.get(f"/lectures/{lid}").json()
    assert lec["status"] == "ready", lec["stages"]
    assert lec["stages"]["transcribe"]["message"] == "fake whisper"
    assert calls == [{"model": "small", "language": "en-IN", "terms": ["conduction"]}]
    for stage in ("ingest", "keyframes", "landmarks", "gestures", "fusion"):
        assert lec["stages"][stage]["state"] == "done", (stage, lec["stages"][stage])

    transcript = client.get(f"/lectures/{lid}/artifacts/transcript.json").json()
    assert transcript["segments"][0]["text"] == "Today we look at heat loss in winter."
    assert client.get(f"/lectures/{lid}/artifacts/landmarks.json.gz").json()["sample_fps"] == 10

    vurl = client.get(f"/lectures/{lid}/video-url").json()["url"]
    v = client.get(_path(vurl), headers={"Range": "bytes=0-99"})
    assert v.status_code == 206 and len(v.content) == 100, "the player needs byte ranges to seek"

    frames = client.get(f"/lectures/{lid}/artifacts/frames.json").json()["frames"]
    loc = client.get(f"/lectures/{lid}/frames/{frames[0]['frame_id']}", follow_redirects=False).headers["location"]
    img = client.get(_path(loc))
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"

    quiz = client.post(f"/lectures/{lid}/quiz", json={"n": 2}).json()
    res = client.post(f"/quizzes/{quiz['quiz_id']}/submit", json={"user": "asha", "answers": [0, 1]}).json()
    assert (res["score"], res["total"]) == (2, 2)
    assert svc.storage.exists(lecture_key(lid, "quiz.json"))
    client.post(f"/lectures/{lid}/corrections", json={"file": "gestures", "item_id": "g0001", "new_value": "fist"})
    assert len(client.get(f"/lectures/{lid}/corrections").json()) == 1


def test_files_route_is_off_with_s3(local_api, monkeypatch):
    client, svc, _ = local_api
    monkeypatch.setattr(svc, "storage", object())
    assert client.get("/files/lectures/a/video.mp4?expires=9999999999&sig=x").status_code == 404
