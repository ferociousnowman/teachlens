# Member 3: lecture intelligence

This module uses Tesseract for frame OCR, local lexical retrieval for search, extractive chat for cited answers, and Gemini for quiz generation. Bedrock is no longer part of the runtime.

## Frame OCR

The pipeline reads frames.json and each referenced JPEG. Tesseract produces word-level TSV, which is grouped into lines and normalized boxes in visuals.json. Clear formula-like lines are copied as OCR text; the stage does not invent LaTeX or infer semantic topics. Results are cached by frame hash. If Tesseract is missing, the optional visual stage fails with an installation hint while the rest of the pipeline can continue.

Set TEACHLENS_TESSERACT_CMD in .env to the executable path when it is not on PATH. On Windows, a common location is C:\Program Files\Tesseract-OCR\tesseract.exe. Handwriting, small writing, occlusion, and equations are known weak points; inspect visuals.json before using extracted formulas in a demo.

## Knowledge, search, and chat

ai/knowledge/stage.py reads the transcript and available gesture and visual events to produce chunks.json and notes.json. ai/rag/stage.py writes a local lexical index. The API chat route retrieves source chunks and returns extractive answers with timestamps. No model API or embedding service is needed for chat.

## Quizzes

The API sends a lecture digest to the Gemini model configured by TEACHLENS_QUIZ_MODEL. The default is gemini-3.5-flash-lite. It requests JSON, validates each question against the shared contract, stores the private answers in quiz.json, and returns questions without answers to the frontend. GEMINI_API_KEY is read only on the backend from the ignored .env file. A missing key returns a clear 503 error. The current test suite uses a fake Gemini client; a live API request must be checked with the account's own key and quota.

Gemini Developer API terms currently prohibit apps directed toward or likely accessed by users under 18. Keep this integration within the adult-operated hackathon demo and review the terms before a school-facing release.

## Verify

Run python -m pytest tests/test_member3.py tests/test_pipeline.py tests/test_backend_api.py tests/test_local_backends.py -q. For a real lecture, review visuals.json, quiz question quality, and cited timestamps manually. Tesseract OCR is not equivalent to a vision language model.
