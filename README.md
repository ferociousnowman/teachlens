# TeachLens

Recorded lectures you can ask questions of. TeachLens puts speech, board content and the
instructor's gestures on one timeline, and a tutor answers with timestamps you can jump to.
Built on AWS for WeMakeDevs AWS Winter Hacks 2026.

> Work in progress. The full README (demo video, architecture, measured results) comes before submission.

## Layout

| Folder | What | Owner |
| --- | --- | --- |
| `ai/gestures`, `ai/signs`, `ai/fusion` | Pose and hand landmarks, gestures, signs, fused timeline | Member 1 |
| `backend/`, `aws/` | FastAPI, S3, Transcribe, DynamoDB, job runner | Member 2 |
| `ai/visual_analysis`, `ai/knowledge`, `ai/rag`, `ai/agent` | Bedrock Nova, Knowledge Bases, tutor agent | Member 3 |
| `frontend/`, `docs/` | React app, demo, submission | Member 4 |

The team plan is in [PLAN.md](PLAN.md). Working rules: `main` always runs; work on short branches
(`m1/...`, `m2/...`) and merge by pull request. Never commit `.env`, AWS keys or videos.

## Gestures, signs and fusion (Member 1)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt
python -m ai.gestures download-models
python -m pytest tests -q
```

Commands, output formats and limitations: [docs/member1.md](docs/member1.md).

## Backend, AWS and pipeline (Member 2)

```powershell
python -m pip install -r requirements-backend.txt
copy .env.example .env                 # your own keys; never commit .env
python -m aws.create                   # S3 bucket and DynamoDB tables
python -m aws.check                    # S3, DynamoDB, Transcribe, Nova, embeddings
python -m backend.pipeline run lecture.mp4 --title "Heat loss in winter"
uvicorn backend.app.main:app --reload  # API docs at http://localhost:8000/docs
```

AWS setup, the API for the frontend, hooks for Member 3, costs and cleanup: [docs/member2.md](docs/member2.md).
