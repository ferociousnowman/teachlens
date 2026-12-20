# TeachLens frontend

React and TypeScript lecture workspace connected to the backend API. The video, timeline, transcript, frames, notes, chat, upload status, and quiz screens use API data. A missing artifact shows an empty state; the app has no scripted lecture data.

## Run locally

Start the API from the repository root in one PowerShell terminal:

```powershell
$env:TEACHLENS_STORAGE='local'
$env:TEACHLENS_DB='local'
$env:TEACHLENS_TRANSCRIBER='whisper'
$env:TEACHLENS_WHISPER_MODEL='base'
$env:HF_HOME=(Resolve-Path 'data').Path + '\hf-cache'
$env:AWS_EC2_METADATA_DISABLED='true'
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in another terminal:

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`. The frontend defaults to `http://localhost:8000` for the API and selects `linear-equations-test` when present. Copy `.env.example` to `.env` to change either value.

The existing linear equations recording is in local storage. Its transcript and frames are available, while its visual and gesture stages have not run, so those timeline lanes and study notes are empty. Quiz generation and visual analysis need a working Bedrock model. Processing a new upload also needs the Member 1 gesture dependencies and models installed.

Use `npm run build` and `npm run lint` to check frontend changes.
