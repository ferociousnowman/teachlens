# Member 2: AWS, backend and pipeline

> Migration note: this document records the original Bedrock plan. The current runtime uses Gemini for quizzes, Tesseract for frame OCR, and local lexical search. Follow README.md and docs/member3.md for current setup; the Bedrock steps below are obsolete.

This part takes an uploaded lecture video and runs every stage of the pipeline, keeping a status for each. It stores the results in S3 and DynamoDB and serves them to the frontend through a FastAPI API.

| Path | What |
| --- | --- |
| `backend/app/contracts.py` | Every file format and API body, shared by all four members |
| `backend/app/main.py` | The API (`/docs` lists every endpoint) |
| `backend/app/storage.py`, `db.py` | S3 files and presigned URLs; the DynamoDB tables |
| `backend/app/quiz.py` | Quiz questions from Amazon Nova, and scoring |
| `backend/pipeline/media.py` | FFmpeg clean-up: constant 30 fps, H.264, AAC, `+faststart` |
| `backend/pipeline/transcribe.py` | Amazon Transcribe (en-IN, custom vocabulary) → `transcript.json` |
| `backend/pipeline/keyframes.py` | Keyframes every 5 s, at scene changes and when the instructor points → `frames.json` |
| `backend/pipeline/runner.py` | The job runner: stage order, status per stage, reuse, S3 upload |
| `aws/` | `create.py`, `check.py`, `delete.py`, `iam-policy.json` |
| `tools/validate.py` | Checks a lecture folder against the contracts |

## 1. Set up AWS (once, by whoever owns the account)

1. Create a new AWS account so it gets the free-tier credits. Turn on MFA for the root user and don't use root day to day. Don't create an AWS Organization: joining one ends free-tier credits.
2. Switch the console to **ap-south-1 (Mumbai)**. Our account was made with AWS's new experience, which locks it to one Region: anything in another Region is denied with "explicit deny in a service control policy". Check the Region at settings.aws.com → your project → Additional Info. In Bedrock, open the model catalog and confirm that Amazon Nova (Lite or Pro) and Titan Text Embeddings V2 are listed. If your console has a Model access page, enable both there.
3. Set alerts at $10, $25 and $50 in **Billing → Budgets**. Check **Billing → Credits** for the amount and expiry.
4. In IAM, create one user per member. Attach an inline policy made from [`aws/iam-policy.json`](../aws/iam-policy.json), with `REPLACE_WITH_BUCKET` changed to your bucket name. Give each person their own access key in private, never in the group chat or the repo.

## 2. Set up your machine

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt -r requirements-backend.txt
copy .env.example .env        # then fill in your keys and a unique bucket name
python -m aws.create          # bucket + 5 tables; safe to run again
python -m aws.check           # OK/FAIL for S3, DynamoDB, Transcribe, Nova, embeddings
```

FFmpeg comes with the `imageio-ffmpeg` package, so there's nothing else to install. `.env` is in `.gitignore`: never commit it.

## 2b. Running without AWS

If AWS is blocked or not set up yet, three lines in `.env` switch the blocked parts to this machine. The rest of the code and the API stay the same.

| `.env` line | AWS | Without AWS |
| --- | --- | --- |
| `TEACHLENS_STORAGE` | `s3`: files in the S3 bucket | `local`: files in `data/store/`, uploaded and served by the API through signed `/files/...` links |
| `TEACHLENS_DB` | `dynamodb` | `local`: a SQLite file, `data/store/teachlens.sqlite3` |
| `TEACHLENS_TRANSCRIBER` | `aws`: Amazon Transcribe | `whisper`: faster-whisper on this machine (the model downloads once, about 0.5 GB for `small`) |

- The frontend doesn't change: upload URLs, the video URL and frame links simply point at the API instead of S3.
- Bedrock (Nova, embeddings) has no local substitute here; that is Member 3's choice.
- To go back to AWS, set the three lines to `s3`, `dynamodb` and `aws`, run `python -m aws.create`, and process the lecture again.
- The judges require AWS in the demo, so use this as a safety net, not the final setup.

## 2c. CloudWatch Logs

With `TEACHLENS_LOG_GROUP=/teachlens/pipeline` in `.env`, every pipeline run writes a log stream named `<lecture_id>/<time>` to Amazon CloudWatch Logs.
- Each stage's result goes in as JSON: `event`, `lecture_id`, `stage`, `owner`, `state`, `seconds`, `message`.
- Each run is bracketed by `pipeline_started` and `pipeline_finished` events.
- The lecture record gets `log_url`, a direct console link the status page can show as "View logs in CloudWatch".
- The command line prints the same link at the end of a run.
- If CloudWatch is unreachable, the pipeline carries on without it.

`python -m aws.create` makes the log group and keeps logs for 14 days; `python -m aws.delete --yes` removes it.

For the demo video, open CloudWatch → Logs Insights, pick `/teachlens/pipeline` and run:

```
fields @timestamp, stage, state, seconds, message
| filter event = "stage" and lecture_id = "hero"
| sort @timestamp asc
```

For a chart of where processing time goes, run `filter event = "stage" | stats avg(seconds) by stage` and open the Visualization tab.

## 3. Process a lecture

```powershell
# With AWS: uploads to S3, runs Transcribe, records status in DynamoDB
python -m backend.pipeline run lecture.mp4 --lecture-id hero --title "Heat loss in winter" `
    --terms "conduction,convection,radiation,thermal resistance,U-value" --slides slides.pdf

python -m backend.pipeline status hero                     # stage table from DynamoDB
python -m backend.pipeline run lecture.mp4 --lecture-id hero --copy-to sample_data/hero   # share JSON outputs
python -m tools.validate sample_data/hero

# Without AWS (no transcript unless you give one)
python -m backend.pipeline run lecture.mp4 --local
python -m backend.pipeline run lecture.mp4 --local --transcript transcript.json
```

Files go to `data/lectures/<id>/` and, with AWS, to `s3://<bucket>/lectures/<id>/`.
- Running again reuses every stage whose outputs are newer than its inputs.
- `--only gestures,fusion` redoes just those stages; `--fresh` redoes everything.
- `pipeline.log` in the lecture folder has each stage's timings and errors.

**Stages.** Transcribe runs in AWS while MediaPipe runs locally, so they run side by side:

```
ingest ─┬─ transcribe ─────────────────────────────────────────────────────┬─ fusion ─ knowledge ─ index
        └─ keyframes ─ landmarks ─ gestures ─ signs ─ gesture_frames ─ visuals ─┘
```

| Stage | Owner | Makes | If it fails |
| --- | --- | --- | --- |
| ingest | M2 | `video.mp4` (30 fps CFR, H.264, AAC, ≤1920 wide) | lecture failed |
| transcribe | M2 | `transcript.json` | lecture failed; vision still finishes |
| keyframes | M2 | `frames.json`, `frames/*.jpg` | lecture failed |
| landmarks, gestures | M1 | `landmarks.json.gz`, `gestures.json` | lecture failed |
| signs | M1 | `signs.json` (needs `models/signs.joblib`) | skipped |
| gesture_frames | M2 | more frames at pointing moments | skipped |
| visuals | M3 | `visuals.json` | skipped |
| fusion | M1 | `events.json` | lecture failed |
| knowledge, index | M3 | `chunks.json` (+ `notes.json`); Knowledge Base sync | skipped |

## 4. Run the API

```powershell
uvicorn backend.app.main:app --reload --port 8000
```

Open http://localhost:8000/docs to try every endpoint in the browser. The API runs one pipeline job at a time.

## For Member 4: the frontend

**Upload a lecture**

```ts
const r = await fetch(`${API}/lectures/upload-url`, { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ title, filename: file.name, content_type: file.type || "video/mp4", terms: [] }) });
const { lecture_id, video } = await r.json();
await fetch(video.url, { method: "PUT", headers: video.headers, body: file });   // straight to S3
await fetch(`${API}/lectures/${lecture_id}/process`, { method: "POST" });
```

Ask for `slides_filename` too to get `slides.url` for a PDF.

**Status page:** poll `GET /lectures/{id}` every 3 s. `status` is one of `uploading`, `processing`, `ready` or `failed`. `stages.<name>` has a `state` (`pending`, `running`, `done`, `failed` or `skipped`), a `message` and `seconds`.

**Lecture page:**
- `GET /lectures/{id}/video-url` gives `{url}` for `<video src>`. It lasts 1 hour; fetch it again after that.
- `GET /lectures/{id}/artifacts/{name}` returns any JSON file: `transcript.json`, `gestures.json`, `events.json`, `frames.json`, `visuals.json`, `signs.json`, `landmarks.json.gz` and so on. The browser unzips `landmarks.json.gz` by itself.
- Add `?with_corrections=true` to `gestures.json`, `signs.json` or `events.json` to apply the instructor's fixes. Each fixed item keeps `corrected_from`.
- `GET /lectures/{id}/frames/{frame_id}` works directly as an `<img src>`.

**Tutor:** `POST /chat` with `{lecture_id, question, at_time?, level, history}` returns `{answer, answerable, citations[{start, end, excerpt, frame_id, frame_url}]}`. It returns 501 until Member 3's tutor exists.

**Quiz:**
- `POST /lectures/{id}/quiz` with `{n, level}` returns questions without answers.
- `POST /quizzes/{quiz_id}/submit` with `{user, answers: [index or null, ...]}` returns the score, plus the answer, explanation and `source_time` for each question, for a "jump to where this was taught" link.
- `GET /users/{user}/progress` lists past attempts.

**Instructor review:**
- `POST /lectures/{id}/corrections` with `{file: "gestures", item_id, new_value, old_value, note}` saves a fix.
- `GET /lectures/{id}/corrections` lists the fixes.
- `GET /lectures/{id}/questions` lists student questions.

Types for every body come from the contracts: `python -m tools.validate --schemas frontend/src/schemas` writes JSON Schemas.

## For Member 3: plugging in

The runner calls your code as soon as these modules exist. Until then the stage shows `skipped: not built yet`.

| Module | Function | Reads from `work_dir` | Writes to `work_dir` |
| --- | --- | --- | --- |
| `ai/visual_analysis/stage.py` | `run(work_dir: Path, lecture_id: str) -> str` | `frames.json`, `frames/*.jpg`, `slides.pdf` (if uploaded) | `visuals.json` |
| `ai/knowledge/stage.py` | same | `transcript.json`, `events.json`, `visuals.json` | `chunks.json`, optional `notes.json` |
| `ai/rag/stage.py` | same | `chunks.json` | nothing (sync the Knowledge Base) |
| `ai/agent/service.py` | `chat(req: ChatRequest) -> ChatResponse or dict` | S3 / the index | nothing |

- Return a one-line message for the status page. Raise an exception to mark the stage failed.
- Use `backend.app.config.get_settings()` for the bucket, region and model IDs (`text_model`, `embed_model`), and `backend.app.aws.client("bedrock-runtime")` for clients.
- To work on real data before the pipeline runs end to end, copy `sample_data/hero/*.json` into a folder and call your `run()` on it.

## Cost and cleanup

Under $25 is expected for the event. The costs are Transcribe per audio minute, and Nova per token for frames, quizzes and chat. S3 and DynamoDB (on-demand) cost pennies. After judging:

```powershell
python -m aws.delete          # lists what would go
python -m aws.delete --yes    # deletes the bucket, tables, Transcribe jobs and vocabularies
```

Delete the Knowledge Base and its vector index in the Bedrock console.

## Tests

```powershell
python -m pytest tests -q
```

S3 and DynamoDB are simulated with `moto`, and Transcribe and Bedrock with small fakes (`tests/fakes.py`), so the tests need no AWS account. One test uploads a 15 s video and runs every real stage through the API (FFmpeg, keyframes, MediaPipe, gestures, fusion), then reads everything back.

## Limits (say these honestly in the writeup)

- **Bedrock is not available to our project yet.** Every Bedrock call returns `ValidationException: Operation not allowed` in ap-south-1, so quiz generation fails for now and Member 3's parts need another route. S3, Transcribe, DynamoDB and CloudWatch Logs have run end to end on a real lecture.
- **Transcribe mishears some words** in fast speech ("He escapes" for "Heat escapes"). The custom vocabulary helps with technical terms only.
- **No login.** The demo uses fixed users ("demo-student", "demo-instructor"), as the plan says. Presigned URLs carry the access control for S3 files.
- **Bucket CORS allows any origin.** That's fine because every URL is signed and short-lived. Tighten it to the Amplify domain after deploy.
- **Custom vocabulary.** Transcribe can take a few minutes to make it ready. After 6 minutes the job runs without it and says so on the status page.
- **Keyframes.** The duplicate check compares thumbnails, so a tiny change (one word on a big board) may wait for the next scene change or pointing moment.
- **Not done yet:** Amplify deploy (P1).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `TEACHLENS_BUCKET is not set` (503) | Create `.env` from `.env.example` |
| `aws.check`: `NoCredentials` | Keys missing from `.env` |
| `aws.check`: Nova `ValidationException` | Model ID not offered: copy the ID from the Bedrock model catalog into `TEACHLENS_TEXT_MODEL`. "Operation not allowed" means the project has no Bedrock access yet |
| `aws.check`: `AccessDenied` | Attach `aws/iam-policy.json` to your IAM user (with the bucket name filled in) |
| `aws.create`: bucket belongs to another account | Bucket names are global: choose a more unique `TEACHLENS_BUCKET` |
| transcribe failed: no audio track | The recording has no sound; check the phone's mic setting |
| Browser upload blocked by CORS | Run `python -m aws.create` again (it sets the bucket CORS) |
