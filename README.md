# TeachLens

TeachLens turns a recorded lecture into a video timeline with transcript, gesture moments, frame text, source-linked chat answers, and practice quizzes. Built for WeMakeDevs AWS Winter Hacks 2026.

## What runs where

| Part | Implementation |
| --- | --- |
| Frontend | React and Vite in frontend/ |
| API and jobs | FastAPI in backend/ |
| Video, metadata, transcript | Amazon S3, DynamoDB, and Transcribe in the shared AWS project; local files, SQLite, and faster-whisper are also supported |
| Gestures | MediaPipe and local fusion code |
| Frame text and boxes | Tesseract OCR on extracted JPEG keyframes |
| Search and chat | Local lexical retrieval finds the lecture moments; Gemini explains them in plain words with timestamp citations, and the chat falls back to quoting those moments if Gemini is unavailable |
| Quizzes | Gemini Developer API, called only by the backend |

Bedrock is not used. Tesseract reads visible text; it cannot reliably understand handwriting, drawings, or the meaning of a whole frame. Gemini free-tier access and AWS free usage have limits and do not guarantee a zero bill. The Gemini Developer API terms prohibit API clients directed toward or likely to be accessed by under-18 users. This setup is for the adult-operated hackathon demo; choose an appropriate service and safeguards before student use.

## Setup on Windows

Use Python 3.11, Node.js, and Tesseract OCR. Install Tesseract with:

~~~powershell
winget install --id UB-Mannheim.TesseractOCR --exact
~~~

From the repository root:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt -r requirements-backend.txt
python -m ai.gestures download-models
Copy-Item .env.example .env
~~~

Edit the ignored .env file. Set GEMINI_API_KEY to a valid key from your own Google AI Studio project. Never put a key in a tracked file, screenshot, issue, or commit. Set TEACHLENS_TESSERACT_CMD to the executable path if tesseract is not on PATH; the usual Windows path is C:\Program Files\Tesseract-OCR\tesseract.exe.

For the shared AWS setup, set AWS_PROFILE, AWS_REGION, TEACHLENS_BUCKET, and TEACHLENS_TABLE_PREFIX in .env. Sign in and verify the resources:

~~~powershell
aws login --profile teachlens
python -m aws.check
~~~

Start the API and frontend in separate terminals:

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
~~~

~~~powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1
~~~

Open http://127.0.0.1:5173. The API documentation is at http://127.0.0.1:8000/docs. Upload a lecture in the frontend; processing starts after upload. Quiz generation and the explained chat answers need GEMINI_API_KEY. Upload, transcription, gestures, OCR, and quoted chat answers work without it.

For a local run without AWS, set TEACHLENS_STORAGE=local, TEACHLENS_DB=local, TEACHLENS_TRANSCRIBER=whisper, and TEACHLENS_LOG_GROUP= in .env. The upload and API flow remains the same.

## Repository safety and tests

.env, recordings, model weights, and generated data are ignored by Git. Run python -m pytest tests -q and, in frontend/, npm run build. See docs/member1.md, docs/member2.md, and docs/member3.md for the component details. The original team plan is in PLAN.md.
