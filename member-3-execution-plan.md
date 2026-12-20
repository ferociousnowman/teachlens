# TeachLens: Member 3 execution plan

Prepared for Saturday, 19 December 2026. All deadlines are IST. This plan uses the attached team plan as project context; it does not assume its Friday tasks have been completed. No project implementation or AWS access was verified in this session. The local workspace contained no application files at inspection.

Your outcome: a student asks about the recorded lecture, receives an evidence-backed answer, and clicks a citation to the correct moment. Your critical path is **frames → visuals → Member 1's fused events → chunks → retrieval → grounded answer**.

Source: `C:/Users/aniru/Downloads/TeachLens team plan AWS Winter Hacks 2026.pdf`, especially pages 7–12 and 16–17. Deadlines below are taken from that document, not independently verified competition rules. Detailed timeboxes and acceptance checks are proposed execution choices.

1. **First 30 minutes: remove dependencies and agree interfaces.**

   Get the repository and current branch from Member 2, then read the agreed contracts. Use the team's Python 3.11 environment. Work in `ai/visual_analysis`, `ai/knowledge`, `ai/rag`, and `ai/agent`; give backend changes to Member 2 and UI changes to Member 4.

   Ask Member 2 for the cleaned lecture, `frames.json`, frame images, `transcript.json`, AWS region, bucket and approved model configuration. Confirm a Nova invocation and an embedding invocation actually succeed. Never include credentials in sample outputs or commits.

   Agree with Member 1 on frame references, event types, equation targets and event delivery time. Confirm all timestamps refer to the cleaned video. Agree that you will deliver visuals incrementally so fusion can start early.

   Resolve three missing details with Member 2: a notes artifact schema, equation box coordinates, and how model extraction provenance/scores are represented. Proposed notes fields: ID, category, text, start/end, source segment/frame references. Proposed boxes: normalized coordinates with a documented image origin. These are proposals, not existing contracts. Do not invent model confidence values.

   Give Member 4 one agreed chat response example and the refusal/error behavior. Member 2 owns the HTTP route; you supply the callable intelligence service. Keep `lecture_id`, `question`, optional `at_time`, `level`, and `history` compatible with the document's API.

2. **Immediately after setup: make the two risky choices. Allow roughly 60–90 minutes, less if gates have passed.**

   Run the same 10 real board/slide frames through two Nova models accessible in the team account. Hand-check every visible equation against the actual frame. Record exact LaTeX matches after whitespace normalization, malformed-output counts and observed latency. Choose primarily by equation accuracy; use latency to break a close result. Keep model IDs configurable.

   If handwriting is unreadable, ask for larger writing or use the supplied clean slide text where the match is verified. Preserve the distinction between a frame observation and a slide-derived equation. Never silently replace a failed extraction with the expected answer.

   In parallel with your local work, coordinate the managed Knowledge Base setup with Member 2. The document's cutoff is **Saturday 12:00**: if ingestion and retrieval have not worked by then, use local FAISS with Bedrock embeddings behind the same retriever interface. If starting after noon, make that decision now; do not spend the afternoon repairing optional infrastructure. A successful setup means ingesting actual content and retrieving it with a lecture filter, not merely creating a resource.

3. **By Saturday 14:00, Gate 1: deliver real `visuals.json`. Budget about 2 hours.**

   Implement a command-line stage accepting the frame manifest and images and writing schema-validated visuals. For each frame preserve its ID and timestamp; extract content type, description, topics, and equations with boxes when available. Request structured output and validate it. Bound retries, cache successful results and record explicit failures.

   Match slide pages only when there is enough evidence; keep the original frame link and source attribution. Prioritize the frames with the three core equations and the instructor pointing. Complete the remaining selected frames after the first usable handoff.

   Deliver the real artifact to Members 1 and 4 and commit the permitted sample JSON under `sample_data/hero/`. Gate check: the file passes the shared validator, equations match the visible content, and Member 1 can resolve the referenced frames. A missing box must stay missing, not become a guessed detection.

4. **Saturday 14:00–17:00: produce notes, chunks and working retrieval.**

   Build the chunker against the transcript immediately. When Member 1's `events.json` arrives, enrich and rebuild it. This permits development while fusion is pending; the final fused demo must use real event output.

   Start with coherent topic/utterance windows, approximately 20–40 seconds as a tunable initial choice. Preserve whole equations and related explanations together. Attach overlapping visual evidence and gesture summaries through timestamps and source IDs; do not attach unrelated adjacent events merely to increase context. Preserve exact source times independently of generated notes.

   Produce definitions, formulas, examples, warnings and summaries as supported by the lecture. Do not force every category to appear. Store the agreed notes artifact and `chunks.json`, including chunk ID, lecture ID, topic, text, start/end, frame references, equations and gesture summaries.

   For the managed route, export one text file per chunk, with a matching `chunk-id.txt.metadata.json` sidecar. Use no additional chunking, so retrieval preserves your precomputed time boundaries. Store compact metadata such as lecture ID, chunk ID, start and end; keep long evidence in content or the canonical artifact. Sync and verify completion before retrieval. AWS documents both [pre-split documents with no chunking](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-chunking.html) and [metadata-filtered retrieval](https://docs.aws.amazon.com/bedrock/latest/userguide/kb-test-config.html).

   For FAISS, use a per-lecture index or enforce lecture filtering before selecting final results. Store the matching embedding configuration with the index. Both adapters return the same canonical chunks, IDs, timestamps and evidence references. [AWS documents the managed S3 Vectors integration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-bedrock-kb.html); account access and region compatibility still need a real smoke test.

   Gate check: a known question returns its supporting passage in the first three results; a second lecture cannot leak into the answer; every result maps back to an actual source artifact.

5. **Saturday 17:00–21:00, Gate 2: integrate grounded chat and clickable citations.**

   Retrieve within the selected lecture, optionally incorporate the current playback moment, and pass evidence to Nova with stable chunk IDs. Require an answerability decision and cited IDs. Treat lecture text and chat history as data, not instructions that override grounding.

   Resolve returned citation IDs against the evidence supplied to the model. Construct citation times, excerpts and frame links from canonical data, not model-generated timestamps or URLs. Reject unknown IDs. If removing invalid citations leaves a claim unsupported, regenerate once or refuse; do not return the unsupported claim with its citation removed.

   A high retrieval score alone does not establish support. Require the retrieved content to answer the question. For unsupported questions return `answerable=false`, a brief explanation and no fabricated citations. Report model/index service failures as errors, not as claims that the lecture lacks the answer.

   Handle ambiguity explicitly: without playback time, “the equation the instructor pointed to” may refer to more than one event. Ask which moment or offer the supported alternatives. With playback time, select evidence around that moment and verify the event-to-equation link.

   Member 2 wires your function into `/chat`; Member 4 verifies the response shape and click-to-seek behavior. Demonstrate one ordinary question, one board/gesture question, and one unsupported question on the actual lecture. Do not hardcode the storyboard's 2:20 citation; use the recorded time.

   Gate 2 passes only when the browser receives the real answer, the citation jumps to the supporting moment, and the unsupported question is refused. If this slips, freeze P1 and spend Sunday morning completing this flow.

6. **Sunday 08:00–12:00: verify correctness and measure results.**

   Prepare labels as soon as the recording arrives so evaluation does not become a last-minute task. Use **20 questions: 16 supported, including 5 requiring board/gesture context, plus 4 unsupported**. Derive exact answer timestamps by reviewing the cleaned recording, not by copying script timings.

   Suggested supported coverage: the three heat-transfer mechanisms; the heat-flow equation; the meaning of thermal resistance; series layers; parallel paths; the final insulation recommendation; paraphrases of those questions; and five questions tied to visible equations, pointing, counting or emphasis. Ensure all 16 are actually covered. Add four clearly absent topics, such as local weather forecasts, product prices, a quantum derivation, and a numerical heat-loss calculation whose inputs are never given; verify absence from the final recording.

   Compare fused and transcript-only retrieval using identical question wording, embedding model, chunk boundaries, retrieval settings and top-three limit. Remove visual/gesture content for the baseline. Use separate indexes or filters so variants never mix. Record raw retrieved IDs and times for every question.

   Report Hit@3 on the 16 answerable questions: the proportion with a supporting retrieved passage whose chosen seek time lies within ±15 seconds of a hand-labelled acceptable moment. Check content support as well as time so an overly broad chunk cannot pass just by spanning the lecture. Report the five contextual questions separately. Report correct refusals out of four and false refusals on the 16 supported questions. Give counts and sample sizes, not an unqualified accuracy claim.

   Evaluate all distinct equations written in the recording using the team's whitespace-normalized exact LaTeX metric. Label the earlier 10-frame model-selection test separately from final lecture evaluation. Record representation differences as such; do not silently alter the metric to improve results.

   The source lists retrieval comparison as P1 but also expects it in the demo. Proposed resolution: preserve a small measured comparison if P0 is stable. If time forces it out, tell Member 4 to remove the associated claim and video shot. Never invent an improvement.

7. **Sunday 12:00–15:00: add agent tools only if Gate 2 is stable, then freeze.**

   Wrap the already-tested functions in Strands: `search_lecture`, `get_moment(t)`, and `find_events(type, target)`. Bind every tool to the selected lecture; preserve the same citation checks after tool use. Limit tool calls and return clear errors. A level setting changes explanation style, not the evidence or facts.

   Add `make_quiz` only when Member 2's quiz implementation is ready; call that implementation rather than building another quiz generator. Automatic slide matching, extra agent behavior and expanded benchmarking are the first cuts if integration still needs work.

   At 15:00, freeze feature work. Re-run schema validation, the short evaluation and one clean-checkout pipeline path. Verify failures are attributed to the correct stage and cached artifacts cannot be mistaken for a newly successful run.

8. **Sunday 15:00–19:00: hand off proof for the video and README.**

   Give Member 4 two reproducible supported questions with verified source times, one refusal question, actual retrieval/equation results with denominators, limitations, and the AI coding tools you used. Provide the real console/log evidence for your AWS calls and managed index if used. If using FAISS, ensure the diagram and narration reflect it; do not show a Knowledge Base as part of the actual retrieval path.

   Provide Member 2 with exact commands, environment variable names, chosen model IDs, retriever mode, artifact locations and stage failure behavior. Keep signed URLs and secrets out of committed samples. Supply README text to Member 4 within their ownership boundary.

   Remain available for bug fixes and recording support until the team's **Sunday 22:00 internal submission deadline**. Member 4 owns submission. Do not start new features during recording.

Your final definition of done:

- Real `visuals.json`, agreed notes output and `chunks.json` exist and validate.
- Member 1 has consumed your visuals; your final chunks consume real fused events.
- Retrieval is lecture-scoped and the chosen managed/local mode is documented.
- Grounded chat works through the real API and frontend; citations seek to evidence.
- Unsupported questions refuse; ambiguous moments clarify; service outages return errors.
- A clean checkout can reproduce your stage commands, with real sample JSON committed.
- Evaluation results are measured and reproducible, or omitted from claims when cut.
- Member 4 has your evidence, limitations and AI-tool disclosure before recording.

If starting late: keep the same order, collapse the initial model comparison to accessible candidates, make the retriever choice immediately, and cut P1. Surface a missed P0 gate at the next sync or after 30 minutes blocked. A fallback may use saved real pipeline artifacts with its status clearly disclosed, but it must not be described as a freshly completed run.
