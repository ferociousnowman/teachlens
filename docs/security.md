# Security review

Reviewed on 20 Dec 2026, covering the API, the processing pipeline, the AI modules, the website, the AWS setup, the dependencies and the full git history.

TeachLens is a hackathon prototype that runs on one laptop: the API listens on `127.0.0.1` only and the website on `localhost`. The findings below say what is already protected and what must change before it is put on the internet.

## What was checked

| Check | Result |
|---|---|
| Secrets in the repo and in every past commit (AWS keys, Gemini keys, private keys, `.env` files) | None found |
| Known vulnerabilities in Python packages (`pip-audit`) | None |
| Known vulnerabilities in website packages (`npm audit`) | None |
| Risky code patterns (`shell=True`, `eval`, `pickle`, unsafe HTML in React) | None |
| S3 bucket | All four "block public access" settings on, encryption on (SSE-S3), no bucket policy, owner-only access, ACLs disabled |
| API CORS | Only the local website origins are allowed; a request from another site gets no CORS permission |
| Path traversal (`../` in file, artifact and frame paths) | Rejected with 404 |
| Upload file types | Only video extensions accepted; `.exe` is rejected with 400 |
| Input limits | Questions over 2000 characters are rejected with 422; quiz size and levels are fixed lists |
| Tutor answering outside the lecture | Refuses: "The lecture does not provide enough evidence to answer that question." |

## Protections in place

- **No keys in the browser.** AWS and Gemini keys live only in the server's `.env`, which Git ignores. The website only knows the API address.
- **Private storage.** Videos and results stay in a private, encrypted S3 bucket. The browser gets short-lived presigned links (1 hour for uploads and video, 15 minutes for frames), never bucket access.
- **Signed local links.** Without AWS, file links are signed with HMAC-SHA256, expire, and are checked in constant time.
- **Allowlists.** Only named result files can be downloaded, frame IDs must match `f0000000`, and file keys with `..`, backslashes or absolute paths are refused.
- **No shell injection.** Tesseract is called with an argument list, never through a shell, and only on frame images inside the lecture's own folder.
- **Grounded answers.** The tutor only answers from the lecture's transcript, board text and events, and cites the timestamps it used.

## Known limitations (fix before any public deployment)

| Risk | Why it matters | Fix |
|---|---|---|
| No login on the API | Anyone who can reach the API could upload videos, start processing (which costs Transcribe minutes) and read every lecture. Safe today only because the API listens on this computer alone. | Add sign-in (Amazon Cognito) and check the user on every route. |
| No upload size limit | A presigned PUT accepts any size, so a large upload costs storage and processing. | Switch to a presigned POST with a `content-length-range`, and refuse videos over a set length at ingest. |
| AWS key broader than needed | The demo's AWS key has more permissions than the app uses. | Use the least-privilege policy in `aws/iam-policy.json` (S3 bucket, Transcribe, DynamoDB `teachlens-*` tables, CloudWatch Logs only), prefer `aws login` or roles over long-lived keys, and rotate the demo key after judging. |
| S3 CORS allows any origin | Presigned links still need a valid signature, so the risk is low, but the rule is wider than needed. | Limit the bucket's CORS origins to the website's real address. |
| Free Gemini tier | Google may use free-tier prompts to improve its products. Chat questions, recent chat turns and matching lecture excerpts are sent to Gemini, as is the lecture digest for quizzes. | Use only demo lectures on the free tier; use a paid tier or Amazon Bedrock for real student data. |
| No rate limits | Repeated chat or quiz calls can use up the Gemini quota. | Add per-user rate limits at the API or an API gateway. |
| AWS error text passed to clients | Some error responses include AWS's error message. | Return a generic message and log the details. |
