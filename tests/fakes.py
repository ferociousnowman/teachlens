from __future__ import annotations

import json


def transcribe_raw(sentences: list[tuple[float, str]], word_s: float = 0.3, job: str = "job") -> dict:
    items, i = [], 0
    for start, text in sentences:
        t = start
        for token in text.split():
            word = token.rstrip(".,?!")
            punct = token[len(word):]
            items.append({"id": i, "type": "pronunciation", "start_time": f"{t:.3f}", "end_time": f"{t + word_s - 0.05:.3f}",
                          "alternatives": [{"confidence": "0.97", "content": word}]})
            i += 1
            t += word_s
            for p in punct:
                items.append({"id": i, "type": "punctuation", "alternatives": [{"confidence": "0.0", "content": p}]})
                i += 1
    return {"jobName": job, "accountId": "000000000000", "status": "COMPLETED",
            "results": {"language_code": "en-IN", "transcripts": [{"transcript": " ".join(s for _, s in sentences)}],
                        "items": items}}


class FakeTranscribe:
    def __init__(self, s3, sentences: list[tuple[float, str]], fail: bool = False):
        self.s3, self.sentences, self.fail = s3, sentences, fail
        self.jobs: dict[str, dict] = {}
        self.vocabularies: dict[str, list[str]] = {}

    def start_transcription_job(self, **kw):
        self.jobs[kw["TranscriptionJobName"]] = kw
        assert kw["Media"]["MediaFileUri"].startswith("s3://")
        if not self.fail:
            raw = transcribe_raw(self.sentences, job=kw["TranscriptionJobName"])
            self.s3.put_object(Bucket=kw["OutputBucketName"], Key=kw["OutputKey"], Body=json.dumps(raw).encode())
        return {"TranscriptionJob": {"TranscriptionJobName": kw["TranscriptionJobName"], "TranscriptionJobStatus": "IN_PROGRESS"}}

    def get_transcription_job(self, TranscriptionJobName):
        status = "FAILED" if self.fail else "COMPLETED"
        return {"TranscriptionJob": {"TranscriptionJobName": TranscriptionJobName, "TranscriptionJobStatus": status,
                                     "FailureReason": "fake failure" if self.fail else None}}

    def create_vocabulary(self, VocabularyName, LanguageCode, Phrases):
        self.vocabularies[VocabularyName] = Phrases

    update_vocabulary = create_vocabulary

    def get_vocabulary(self, VocabularyName):
        return {"VocabularyName": VocabularyName, "VocabularyState": "READY"}


class FakeBedrock:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[dict] = []

    def converse(self, **kw):
        self.calls.append(kw)
        return {"output": {"message": {"role": "assistant", "content": [{"text": self.reply}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}
