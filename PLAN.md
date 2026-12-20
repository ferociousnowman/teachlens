# TeachLens team plan: AWS Winter Hacks 2026

As of 18 Dec 2026.

## At a glance

TeachLens turns a recorded lecture into a timestamped knowledge base. It combines what the instructor says, writes and gestures, and a tutor answers students with links to the exact moment. Four members build it on AWS and submit on **Sun 20 Dec 2026 by 22:00 IST**; the form closes at midnight IST.

- **Pitch:** "An AI that doesn't just hear the lecture. It understands how it is taught."
- **Signature feature:** speech, board content and gestures fused on one timeline. A student asks "Explain the equation the instructor pointed to" and lands on the exact second.
- **What judges see:** a public repo, a YouTube video of 3 minutes or less, and a short writeup. There is no live demo and no deployment link is required, so the video and a working repo are the product.
- **Rules we keep:** no invented confidence numbers, no claim of full ISL translation, and demo data is always real pipeline output.

## Hackathon rules that shape this plan

The rules reward a working product shown clearly in a video, with AWS visible on screen. Taken from the [Winter Hacks page](https://www.wemakedevs.org/aws/winter) and [its rules](https://www.wemakedevs.org/aws/winter/rules), read on 18 Dec 2026.

| Rule | What it means for us |
| --- | --- |
| Clock started 08:00 IST Thu 17 Dec; form closes midnight IST Sun 20 Dec | Internal deadline 22:00 IST Sun. Code freeze 15:00 IST Sun |
| Theme: help people through winter, or make a seasonal celebration more fun | Winter framing in the first 15 seconds of the video and in the writeup |
| Must use AWS, and the video must show it. Naming AWS in the writeup is not enough | Video includes console shots: S3 objects, Transcribe job, Knowledge Base, DynamoDB items |
| Judged on idea and impact, built on AWS, design and usability, execution ("Does it work?"), demo video. No weights given | Treat all five as equal. A working core beats a long feature list |
| Judges score submitted material only | No live demo. Deployment is optional. The video carries the design score |
| Submit a public repo, a video of 3 minutes or less on YouTube (public or unlisted, opens signed-out), and a writeup listing AI coding tools used | Member 4 owns the submission. See the checklist below |
| 1 to 4 members; each registers with their own account | Every member registers tonight |
| University students in India, 18+, verified on AWS Builder Center | Every member verifies. It also unlocks $30 of AWS credits |
| Only work done after the clock counts; libraries and templates are allowed | Commit often. The git history is our evidence |
| Third-party material needs a credit and a licence | Prefer self-recorded data. Credit every dataset, model and icon |
| One submission per team | Member 4 submits, the others check it |

## Winter theme framing

We pitch TeachLens as keeping learning going when winter disrupts classes, and the demo lecture is winter science.

- **Problem:** in North India, cold waves, dense fog and winter smog regularly close schools and colleges or move them online. Recorded lectures become the main way students learn, and they are hard to learn from. Member 4 finds one news report to cite in the writeup and video.
- **Second angle:** winter break and end-semester revision, when students study from recordings.
- **Demo lecture:** "Why your room gets cold: heat loss through walls and windows". Thermal resistance in series and parallel uses the same formulas as resistors, so the equation features from the original spec still apply.
- **Closing line:** "The same pipeline works for any university lecture: circuits, calculus, chemistry."
- **Risk:** judges may see an edtech app with a winter coat. We counter it by making the winter problem concrete in the first 15 seconds and keeping all demo content wintry.

## Scope

P0 is the full lecture-to-tutor pipeline on one real lecture, done by Sat 21:00 IST. P1 items are dropped from the bottom of the list whenever a gate in the schedule is missed.

**P0: must appear in the video**

1. Upload a lecture video (and optionally a slide PDF) to S3. A status page shows each stage.
2. Pipeline: clean up the video → Transcribe → keyframes → Nova frame analysis → pose and hand landmarks → gesture events → fused timeline → chunks → index.
3. Lecture page: video, timeline lanes (topics, board and equations, gestures, signs), transcript, notes, chat.
4. The tutor answers only from the lecture, cites timestamps that move the video there, and says when the lecture doesn't cover a question.

**P1: in order of value, cut from the bottom**

5. Hand landmarks drawn over the video as it plays, as proof that real inference ran.
6. "Ask about this moment": the question is sent with the current playback time.
7. The pointed-at equation shown with a box on the frame.
8. A quiz generated from the lecture, with a score and source timestamps.
9. Sign recognition: 5 signs plus "unknown", tested on a signer the model never saw.
10. Instructor review: correct a gesture label, saved to DynamoDB.
11. Comparison numbers: fused retrieval vs transcript-only retrieval.
12. Instructor view of student questions grouped by topic.
13. Frontend hosted on Amplify.

**Cut, listed as future work in the README:** Cognito login, Lambda, API Gateway, Step Functions, SNS, PPTX input (export to PDF instead), knowledge tracing, flashcards, managing multiple courses, live lectures, continuous ISL translation, adaptive teaching beyond a level dropdown.

**Pages (5):** landing with a role switch, instructor home (lectures, upload, status), lecture page (three panels, timeline, review tab), student home, quiz. Login is a role switcher with seeded demo users, labelled as demo-only in the README.

## AWS services and cost

The organisers give no AWS account or credits. A new AWS account comes with up to $200 in free-tier credits ([AWS announcement](https://aws.amazon.com/blogs/aws/aws-free-tier-update-new-customers-can-get-started-and-explore-aws-with-up-to-200-in-credits)), and the organisers accept requests for more through a form on the Winter Hacks page. Our approximate estimate is under $25 for the whole event, as long as we avoid OpenSearch Serverless and servers left running.

| Service | What it does in TeachLens | Cost note | Shown in video |
| --- | --- | --- | --- |
| Amazon S3 | Videos, frames, per-lecture JSON, Knowledge Base source files | Pennies | Bucket with a lecture folder |
| Amazon Transcribe | Speech to words with timestamps; Indian English (en-IN); custom vocabulary from slide terms | Billed per audio minute; a few dollars for all testing | Completed job |
| Amazon Bedrock: Nova models | Reads frames (equations, slides), extracts knowledge, writes quizzes, runs the tutor | Billed per token; frames cost cents | Model calls in the app log |
| Amazon Bedrock: embeddings | Chunk vectors (Titan Text Embeddings V2, or Nova multimodal embeddings if offered in our region) | Negligible | No |
| Bedrock Knowledge Bases on S3 Vectors | Managed retrieval, filtered by lecture and time | Low | Knowledge Base with synced data |
| Amazon DynamoDB | Lectures, jobs, quizzes, progress, corrections, question log | Within free tier | Items in a table |
| Strands Agents (AWS open source) | Tutor agent and its tools | Free, runs in our backend | Agent trace in the app |
| AWS Amplify Hosting (P1) | Frontend hosting | Within free tier | Live URL |
| Amazon Textract (optional) | Text line boxes on the board, to find the pointed-at equation | Cents | No |

**Not used:** Lambda and Step Functions, because FFmpeg and MediaPipe don't fit Lambda's size and 15-minute limits and one FastAPI worker is simpler. API Gateway, Cognito, SNS and SageMaker add setup without changing the demo. OpenSearch Serverless bills every hour even when idle.

**Account setup (Member 2, tonight)**

- [ ] One team AWS account, newly created so it gets the credits. Root user has MFA and is not used day to day.
- [ ] Do not create an AWS Organization or Control Tower. Joining one ends free-tier credits immediately ([AWS Free Tier docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier.html)).
- [ ] Region us-east-1, which has the widest Bedrock coverage. Confirm Nova, embeddings and S3 Vectors are offered there before building on them.
- [ ] One IAM user per member, limited to the project bucket, Transcribe, Bedrock and `teachlens-*` DynamoDB tables. Keys live only in each person's `.env`.
- [ ] AWS Budgets alerts at $10, $25 and $50.
- [ ] Invoke a Nova model and an embedding model from code to prove access works.
- [ ] Check Billing → Credits for the exact amount and expiry.
- [ ] After judging, delete the Knowledge Base, vector index and bucket.

## Architecture

Every signal lands on one timeline before the tutor answers. The fusion step is our main technical claim.

```mermaid
flowchart TD
    FE["React frontend<br/>Upload, status, lecture page, tutor chat, quiz<br/>Video seeks to every cited timestamp"]
    BE["FastAPI backend<br/>REST API and presigned S3 URLs<br/>Job runner calls each stage in order"]
    FE <-->|REST| BE
    BE -->|starts a job| ING

    subgraph PIPE["Processing pipeline: local Python plus AWS calls"]
        ING["1. Ingest (FFmpeg)<br/>Constant frame rate and H.264, so every timestamp shares one clock"]
        SP["2a. Speech<br/>Amazon Transcribe, en-IN<br/>Words with timestamps"]
        BD["2b. Board and slides<br/>Keyframes, then Bedrock Nova<br/>Equations as LaTeX, topics"]
        GS["2c. Gestures and signs<br/>MediaPipe pose + hands, local<br/>Pointing, counting, emphasis"]
        FU["3. Fusion: one timeline (events.json)<br/>Joins speech, board and gestures by time window<br/>'Look at this equation' + pointing = a pointing reference<br/>Ordinal words + finger counts = an enumeration"]
        KN["4. Knowledge (Bedrock Nova)<br/>Notes, formulas, definitions<br/>Chunks keep start and end times"]
        IX["5. Index<br/>Bedrock Knowledge Bases on S3 Vectors<br/>Filtered by lecture and time"]
        ING --> SP
        ING --> BD
        ING --> GS
        SP --> FU
        BD --> FU
        GS --> FU
        FU --> KN
        KN --> IX
    end

    TU["Tutor agent (Strands Agents + Bedrock Nova)<br/>Tools: search_lecture, get_moment, find_events, make_quiz<br/>Cites timestamps; says when the lecture lacks an answer"]
    ST[("Storage<br/>Amazon S3: video, frames, JSON<br/>Amazon DynamoDB: lectures, jobs, quizzes, progress, corrections")]
    IX -->|retrieves chunks| TU
    BE -->|"POST /chat"| TU
    PIPE <-->|every stage reads and writes| ST

    style FU stroke-width:3px
```

Stages 2a to 2c run side by side on the same clock. Fusion joins them into `events.json`, which feeds both the knowledge chunks and the tutor's `find_events` tool.

## Data contracts

Members hand work to each other only through these files and the API. All times are seconds (float) on the cleaned-up video's clock.

- Pydantic models in `backend/app/contracts.py` are the source of truth. JSON Schemas and TypeScript types are generated from them.
- Every file lives at `s3://<bucket>/lectures/<lecture_id>/<file>`. For the demo lecture, a copy is also committed in `sample_data/hero/`.
- To change a contract, open a PR, tag Member 2 and every consumer, and post in the team chat. Adding a field is fine; renaming one needs agreement.
- Every result says where it came from: `source` is `detected` (a model or rule) or `inferred` (the LLM). Its `score` has a documented meaning.
- Lecture outputs are JSON in S3, not DynamoDB rows. A DynamoDB item is capped at 400 KB, and a transcript with word timings exceeds that.

| File | Made by | Used by | Key fields |
| --- | --- | --- | --- |
| `video.mp4` (cleaned up) | Member 2 | Everyone | H.264, constant 30 fps, AAC audio, `+faststart` |
| `transcript.json` | Member 2 | Members 1, 3 | segments: id, start, end, text, speaker, words (word, start, end, confidence) |
| `frames.json` + `frames/*.jpg` | Member 2 | Members 1, 3 | frame_id, t, s3_key, reason (interval, scene change, gesture) |
| `visuals.json` | Member 3 | Members 1, 4 | frame_id, t, content types, description, equations (LaTeX, box), topics |
| `landmarks.json.gz` | Member 1 | Member 4 | fps; per frame: t, pose points, hands (side, 21 points) |
| `gestures.json` | Member 1 | Members 1, 4 | id, start, end, label, score, hand, target |
| `signs.json` | Member 1 | Member 4 | id, start, end, label or `unknown`, score |
| `events.json` (timeline) | Member 1 | Members 3, 4 | id, start, end, type (emphasis, pointing reference, enumeration, sign), summary, evidence (kind, source, ref, score), segment ids, frame ids |
| `chunks.json` | Member 3 | Member 3 (index) | chunk_id, lecture_id, topic, text, start, end, frame ids, equations, gesture summaries |
| `quiz.json` | Member 2 | Member 4 | type, question, options, answer, explanation, topic, source time |

**API** (FastAPI, documented at `/docs`)

| Endpoint | Purpose |
| --- | --- |
| `POST /lectures/upload-url` | Presigned S3 upload; returns `lecture_id` |
| `POST /lectures/{id}/process` | Starts the pipeline |
| `GET /lectures`, `GET /lectures/{id}` | List; metadata and status per stage |
| `GET /lectures/{id}/artifacts/{name}` | Any JSON file above |
| `GET /lectures/{id}/video-url` | Presigned playback URL |
| `POST /chat` | In: lecture_id, question, at_time (optional), level, history. Out: answer, answerable, citations (start, end, excerpt, frame URL) |
| `POST /lectures/{id}/quiz`, `POST /quizzes/{id}/submit` | Create a quiz; score answers |
| `POST /lectures/{id}/corrections` | Instructor corrects a label |

## Roles

Each member owns one stage of the pipeline and its folders. Nobody edits another member's folder without asking. Write names next to each role at tonight's call.

### Member 1: Vision and gestures (name: ______)

Owns `ai/gestures`, `ai/signs`, `ai/fusion`. Best fit: whoever is most comfortable with Python and OpenCV.

- [ ] Tonight: run MediaPipe on a phone clip shot from real lecture distance. Send framing advice to whoever records.
- [ ] Pose and hand landmarks at 10–15 fps. Find hands from the pose wrists, crop and enlarge, then detect → `landmarks.json.gz`
- [ ] Gesture rules (pointing, open palm, fist, thumbs up and down, counting 1–5, raised hand), smoothed over time → `gestures.json` as time segments
- [ ] Emphasis from wrist speed (beat gestures), taken from pose
- [ ] Fusion: join speech, board and gestures by time window. Words like "this", "here" or "look" plus pointing make a pointing reference. Ordinals plus counting make an enumeration → `events.json`
- [ ] Signs: 5 signs plus unknown, a small classifier on normalised landmarks, trained on 3 signers and tested on the 4th → `signs.json` and a confusion matrix
- [ ] Pointed-at target: fingertip to the nearest board text box
- [ ] Hand-label gesture intervals in the demo lecture for evaluation

### Member 2: AWS, backend and pipeline, integration lead (name: ______)

Owns `backend/`, `aws/`, `contracts.py`, deployment and end-to-end runs.

- [ ] Tonight: AWS account setup, repo skeleton, `contracts.py` v0 after the contracts call, `.env.example`, `.gitignore`
- [ ] Ingest: presigned upload → FFmpeg cleanup (constant frame rate, H.264) → S3
- [ ] Transcribe job with en-IN and a custom vocabulary built from slide PDF terms → `transcript.json`
- [ ] Keyframes every 5 s, plus scene changes and gesture moments, deduplicated by image hash → `frames.json`
- [ ] FastAPI endpoints, DynamoDB tables, a job runner with a status per stage
- [ ] Run the whole pipeline on the demo lecture at every gate
- [ ] Quiz generation with Nova, plus the submit and scoring endpoint
- [ ] Amplify deploy (P1) and a script that deletes AWS resources afterwards

### Member 3: Bedrock intelligence (name: ______)

Owns `ai/visual_analysis`, `ai/knowledge`, `ai/rag`, `ai/agent`.

- [ ] Tonight: send 10 board and slide frames to two Nova models and pick by equation accuracy. Confirm Knowledge Bases on S3 Vectors works in our region; if not, use FAISS
- [ ] Frame analysis → `visuals.json` (LaTeX equations, content type, topics). Match frames to slide PDF pages and reuse the clean slide text
- [ ] Knowledge extraction: label segments as definition, formula, example, warning or summary → notes
- [ ] Chunks from `events.json` and the transcript, keeping start and end times. Load them into the Knowledge Base as one file per chunk with a `.metadata.json` file each, chunking turned off, filtered by lecture_id
- [ ] `/chat`: retrieve, build a grounded prompt, answer with citations. Drop any citation not in the retrieved chunks. Refuse when the lecture doesn't support an answer
- [ ] Strands agent with tools `search_lecture`, `get_moment(t)`, `find_events(type, target)` and `make_quiz`, plus a level dropdown
- [ ] Write 15–20 test questions with known answer times (4 the lecture can't answer) and run the comparison

### Member 4: Frontend, demo and submission (name: ______)

Owns `frontend/`, the lecture script, the video, the writeup and the README.

- [ ] Tonight: write the lecture script (below), arrange the recording, set up Vite, React, TypeScript, Tailwind and shadcn/ui
- [ ] Lecture page against labelled mock data: video, timeline lanes, transcript, chat with links that move the video
- [ ] Switch to the real API at Gate 2
- [ ] Upload and status page, student home, quiz page, landmark overlay drawn on a canvas over the video
- [ ] Demo video, writeup, README with the architecture diagram and setup steps
- [ ] Submit the form

## Schedule

P0 works end to end by Sat 21:00; Sunday is polish and the video. Times in IST. Rows are work phases, not to scale.

| When | Member 1: Vision, gestures | Member 2: AWS, backend | Member 3: Bedrock, RAG, agent | Member 4: Frontend, demo |
| --- | --- | --- | --- | --- |
| **Fri 18 Dec, 20:00–23:30** (setup, spikes) | MediaPipe test at lecture distance; framing advice | AWS account, IAM, budgets; repo; contracts v0 | Nova test on 10 frames; check KB vs FAISS | Lecture script; plan recording; app skeleton |
| **Gate 0, Fri 23:30** | Contracts agreed, AWS access works, lecture script ready | | | |
| **Sat 19 Dec, 08:00–14:00** (real data) | Landmarks at 10–15 fps; gesture rules v1 | Upload, FFmpeg, Transcribe, keyframes | `visuals.json`: equations, slides, topics | Lecture recorded by 09:00; lecture page on mock data |
| **Gate 1, Sat 14:00** | Every stage writes real JSON for the demo lecture | | | |
| **Sat 19 Dec, 14:00–21:00** (P0 end to end) | Fusion to `events.json`; sign data, model v1 | API, DynamoDB, job runner with stage status | Chunks, index, `/chat` with citations, refusal | Real API; citations seek the video; timeline lanes |
| **Gate 2, Sat 21:00 (the one that matters)** | Question in, cited answer out, video jumps there (P0 done) | | | |
| **Sun 20 Dec, 08:00–15:00** (P1, numbers) | Pointed target; gesture and sign numbers | Quiz endpoints; full rerun; Amplify deploy | Agent tools; fused vs transcript comparison | Landmark overlay, upload and quiz pages |
| **Gate 3, Sun 15:00** | Code freeze; unfinished P1 items are cut | | | |
| **Sun 20 Dec, 15:00–22:00** (video, submit) | Bug fixes; README evaluation section | Bug fixes; AWS console shots | Bug fixes; writeup AI tools section | Video by 19:00; writeup; submit by 22:00 |
| **Gate 4, Sun 22:00** | Submitted; the form closes at midnight IST | | | |

Gate 2 is the one that matters: if it slips, P1 freezes and Sunday morning goes to finishing P0. The nights after the gates are for sleep or catching up, not new features.

## How we work together

One repo, folder ownership, contracts as the only interface, three short syncs a day, and real sample outputs committed so nobody waits on anyone.

**Repo and git**

- Member 2 creates one GitHub repo tonight and adds everyone. It goes public before submission.
- `main` always runs. Work on short branches such as `m1/gestures-v1` and merge by PR at least three times a day.
- Keep PRs small. One other member skims each within an hour; review never blocks a merge for long.
- Folders: Member 1 `ai/gestures`, `ai/signs`, `ai/fusion`. Member 2 `backend/`, `aws/`. Member 3 `ai/visual_analysis`, `ai/knowledge`, `ai/rag`, `ai/agent`. Member 4 `frontend/`, `docs/`. Shared: `contracts.py`, `sample_data/`.
- Never commit `.env`, AWS keys or videos. Videos live in S3, and `*.mp4` is in `.gitignore`.

**Handoffs without waiting**

- Every stage is a command with explicit input and output, for example `python -m ai.gestures sample_data/hero/video.mp4 -o sample_data/hero/gestures.json`.
- Once a stage works on the demo lecture, its owner commits the real output to `sample_data/hero/`. Downstream members build on that file.
- Frontend mocks live in `frontend/src/mocks/` as `*.mock.json` and are deleted before submission.
- `python -m tools.validate sample_data/hero` checks every file against the contracts. Run it before any PR that changes outputs.

**Syncs (IST)**

- 10:00, 15:00 and 21:00, 15 minutes each: done, next, blocked, contract changes. Cut decisions are made here.
- Blocked for more than 30 minutes? Post in the team chat right away.
- Record decisions in `docs/DECISIONS.md`, one line each: date, decision, reason. It becomes the writeup's "how we built it".

**A task is done when**

1. It runs on the demo lecture from a clean checkout with the command in the README.
2. Its output passes the validator.
3. It is merged to `main`, with its sample output committed.
4. A failure marks the job `failed: <stage>` and the rest of the app keeps working.

**AI coding tools**

- A shared `AGENTS.md` at the repo root holds the rules, versions and commands. Each member gives their agent only their own role brief and the contracts.
- Agents edit only their owner's folders. Contract changes go through a person.
- Note which AI tools each member uses; the writeup must list them.

**Environment**

- Python 3.11 for everyone, because MediaPipe lags new Python releases. Use `uv` for virtual environments.
- Node 20 or newer. Install FFmpeg and AWS CLI v2.
- `.env.example` lists every variable: region, bucket, table prefix, model IDs, Knowledge Base ID.

**Cut rule:** a P1 item that isn't working by its gate is dropped, not extended.

## Demo lecture script and recording guide

Record a 3–4 minute winter lecture tonight, or by 09:00 IST Sat at the latest. Every stage is tested on it, and the script doubles as our known-correct answers for evaluation. Topic: "Why your room gets cold: heat loss through walls and windows".

| Time | Instructor says | Board or slide | Planned gesture or sign |
| --- | --- | --- | --- |
| 0:00–0:20 | Intro: winter, a cold room, why heat escapes | Title slide | Open palm |
| 0:20–0:50 | "Heat escapes in three ways: first conduction, second convection, third radiation." | Writes the three words | Counts 1, 2, 3 on fingers |
| 0:50–1:30 | Heat flow equals temperature difference over thermal resistance; definition of R | Writes Q = ΔT / R | Points at it: "Look at this equation." |
| 1:30–2:15 | Wall layers in series add up | Draws two layers, writes R = R1 + R2 | Two-finger gesture for "two layers" |
| 2:15–3:00 | Wall and window side by side are in parallel. "This is extremely important: the window dominates." | Writes 1/R = 1/R1 + 1/R2 | Points at it with emphasis, then thumbs up |
| 3:00–3:30 | Recap using the chosen signs | None | 3–5 signs from our vocabulary |
| 3:30–3:45 | "Insulate the window first." | None | Thumbs up |

**Recording**

- 1080p landscape phone on a tripod or a stack of books, 2–3 m away, framed waist-up with the board. Hands never leave the frame.
- Bright, even light, with no window behind the instructor. Phone or lapel mic close to the speaker, in a quiet room.
- Dark marker, letters at least 5 cm tall. Chart paper taped to a wall works if there's no whiteboard.
- Face the camera when gesturing and hold each gesture about 1 second.
- Record two takes: the better one is the demo lecture, the other is a second test lecture.
- Upload originals to S3 or a shared drive, never to git.

**Sign data (all four members, about 20 minutes each, works remotely)**

- Choose 5 signs tonight from the ISLRTC (Indian Sign Language Research and Training Centre) dictionary. Pick classroom words that hands alone can tell apart. Candidate words: question, important, repeat, understand, stop. Check each against the dictionary before recording.
- Each member records 20 webcam repetitions per sign, plus 20 clips of random hand movement for the unknown class. Name files `signer<id>_<sign>_<n>.mp4`.
- Our claim is "recognises a 5-sign vocabulary, tested on a signer it never saw", never "translates ISL".

## Demo video storyboard

The video is judged directly and carries the design score, so each shot proves one judging criterion. Total 3:00 or less, recorded by 19:00 IST Sun.

| Time | Shot | Proves |
| --- | --- | --- |
| 0:00–0:15 | Winter problem: a news headline about cold-wave or smog closures; a student scrolling a 1-hour recording | Idea and impact, theme |
| 0:15–0:30 | Instructor uploads the winter lecture and slides; status moves through the stages | Execution |
| 0:30–0:55 | AWS console: S3 lecture folder, Transcribe job, Knowledge Base, DynamoDB items, with a voice-over on each | Built on AWS |
| 0:55–1:35 | Lecture page: timeline lanes. Click the counting gesture to see "enumeration: conduction, convection, radiation". Landmark overlay on the video. Pointed-at equation boxed, read as LaTeX | Signature fusion |
| 1:35–2:15 | Student asks "Explain the equation the instructor pointed to". The answer cites 2:20 and a click jumps there. Then "Ask about this moment". Then an off-topic question gets "the lecture doesn't cover this" | Grounded answers |
| 2:15–2:35 | Quiz generated from the lecture; answer one question; its source timestamp | Usefulness |
| 2:35–2:50 | Measured numbers: gesture precision and recall, sign accuracy on an unseen signer, fused vs transcript-only retrieval | Credibility |
| 2:50–3:00 | "Works for any lecture", architecture diagram, repo link | Close |

- Screen-record at 1080p with OBS. Record the voice-over separately in a quiet room and add captions.
- No music under speech. Upload unlisted to YouTube and test the link in a signed-out browser.
- Backup plan: if editing runs late, one continuous screen recording with voice-over is acceptable.

## Evaluation plan

We report numbers measured on our own labelled demo data, state the sample size next to each, and publish them as measured. The scripted lecture gives us the correct answers for free.

| What | Correct answers come from (owner) | Metric |
| --- | --- | --- |
| Transcript | A 60-second slice corrected by hand (Member 2) | Word error rate; technical terms kept |
| Equations | Every equation written in the demo lecture (Member 3) | Exact LaTeX match after normalising spacing |
| Gestures | Hand-labelled intervals in both takes (Member 1) | Precision and recall, counting a match at 50% time overlap |
| Signs | Four rounds, each testing on one signer left out of training (Member 1) | Accuracy, confusion matrix, rate of correctly rejecting unknowns |
| Retrieval | 15–20 questions with known answer times ±15 s; 4–5 need board or gesture context (Member 3) | Correct time in top 3: fused vs transcript-only |
| Refusal | 4 questions the lecture doesn't cover (Member 3) | Share correctly refused |
| Processing time | The 3-minute demo lecture (Member 2) | Minutes per stage |

The fused vs transcript-only comparison is the evidence for our signature claim, so it goes in both the README and the video.

## Risks and fallbacks

The two biggest unknowns are whether hands are detectable at lecture distance and how well Nova reads handwriting. Both are tested tonight, before anyone builds on them.

| Risk | Early warning | Fallback |
| --- | --- | --- |
| Hands too small for MediaPipe at lecture distance | Tonight's test misses hands in many frames where they are visible | Closer framing; find hands from pose and crop; gestures from pose alone (arm pointing, raised hand, emphasis) |
| Nova misreads handwritten equations | Tonight's 10-frame test | Larger writing; printed equations from the slide PDF; instructor review fixes errors |
| Knowledge Bases on S3 Vectors unavailable or slow | Not working by 12:00 Sat | FAISS locally with Bedrock embeddings, behind the same `/chat` |
| Bedrock model access blocked on the new account | Tonight's test call fails | Request access; use another member's account; organiser credits form |
| Credits run low | $25 budget alert | Stop idle resources; organiser credits; $30 from Builder Center verification |
| Times drift between video, transcript and frames | Citations land a few seconds off | Constant frame rate at upload; every time taken from the cleaned-up file |
| Too little sign data | Accuracy near chance on the unseen signer | Cut to 3 signs; present as a documented prototype |
| Integration slips | Gate 2 missed | Freeze P1; demo from saved real outputs |
| Video not ready | No cut by 19:00 Sun | One continuous screen recording with voice-over |
| A member drops out | Misses a sync | Their P1 items are cut first; the remaining P0 owners pair up |

## Submission checklist

Member 4 runs this list from 19:00 IST Sun and submits by 22:00 IST.

- [ ] Every member registered on WeMakeDevs with their own account
- [ ] Every member's student verification done on AWS Builder Center
- [ ] README: problem, architecture diagram, setup, how to run the pipeline, AWS services, measured numbers, limitations, future work, credits and licences
- [ ] Git history scanned for secrets before the repo goes public
- [ ] `.env.example` present; repo is public
- [ ] Video is 3:00 or less, on YouTube (public or unlisted), opens signed-out and shows the AWS console
- [ ] Writeup covers the problem, what we built, where AWS fits, and the AI coding tools used
- [ ] Form submitted; confirmation screenshot posted in the team chat
- [ ] After judging: AWS resources deleted

## Open decisions for tonight's call

- [ ] Names for Members 1–4: the most CV experience takes Member 1, the most AWS experience takes Member 2
- [ ] Who appears as the instructor, and who has a whiteboard or wall space
- [ ] Whose AWS account becomes the team account (it must be new to get credits)
- [ ] Does anyone know ISL, or know someone who can check our 5 signs?
- [ ] Are we together or remote? This changes how the lecture and sign data are recorded

## Sources

- [WeMakeDevs Winter Hacks page](https://www.wemakedevs.org/aws/winter)
- [Winter Hacks rules](https://www.wemakedevs.org/aws/winter/rules)
- [AWS Free Tier credits announcement](https://aws.amazon.com/blogs/aws/aws-free-tier-update-new-customers-can-get-started-and-explore-aws-with-up-to-200-in-credits)
- [AWS Free Tier docs](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier.html)
