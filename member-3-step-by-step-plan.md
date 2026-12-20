# TeachLens: Member 3 step-by-step plan

Your responsibility is to turn lecture frames, speech and fused events into searchable knowledge and a tutor that answers with reliable citations. This plan is ordered by dependencies, with no calendar deadlines or effort estimates. Video timestamps remain part of the implementation because they connect answers to lecture evidence.

You own `ai/visual_analysis`, `ai/knowledge`, `ai/rag` and `ai/agent`. Member 1 owns gestures and fusion, Member 2 owns backend integration and AWS infrastructure, and Member 4 owns the frontend and demo.

1. **Collect the project inputs and agree on contracts.**

   Get the repository, setup instructions and `backend/app/contracts.py` from Member 2. Obtain the cleaned lecture video, `transcript.json`, `frames.json`, frame images and optional slide PDF.

   Confirm that the transcript, frames and events all use the cleaned video's clock. Agree with Member 1 on frame IDs, event types and equation references. Agree with Member 2 on the notes schema, equation box format and provenance fields; these details need an explicit contract rather than separate assumptions in each module.

   **Complete when:** you can read the real input artifacts and explain the fields your modules consume and produce.

2. **Set up your development environment and verify AWS access.**

   Use the team's Python 3.11 environment and dependency management. Keep model IDs, region, bucket and retrieval configuration outside the code. Keep credentials out of version control.

   Run one Nova request with a real frame and one embedding request with lecture text. Coordinate access or permission fixes with Member 2. Record the working model configuration so the team can reproduce it.

   **Complete when:** both requests return usable results from the team account.

3. **Choose the frame-analysis model using real examples.**

   Select 10 representative frames containing handwriting, slides and equations. Run the same frames through two accessible Nova models. Compare extracted equations with manually checked references, using exact LaTeX match after whitespace normalization. Record malformed responses and observed latency as supporting information.

   Choose the model that best preserves the equations. If handwriting is unreadable, improve the recording or use verified matching slide text. Label slide-derived content explicitly; do not substitute expected answers for failed observations.

   **Complete when:** the chosen model and its known failure cases are documented.

4. **Implement frame analysis and deliver `visuals.json`.**

   In `ai/visual_analysis`, create a command that reads the frame manifest and images and writes validated JSON. Preserve frame IDs and timestamps. Extract content types, descriptions, topics and LaTeX equations, including bounding boxes only when supported.

   Validate model output against the shared contract. Add bounded retries, caching and explicit failure reporting. Keep source provenance and avoid invented confidence values.

   Give Members 1 and 4 a real sample output. This handoff is essential: Member 1 needs your visuals to build the fused `events.json` that you will later consume.

   **Complete when:** the artifact validates and Member 1 can resolve its frames and equation references.

5. **Build structured lecture notes.**

   In `ai/knowledge`, combine transcript passages with relevant visual evidence. Extract definitions, formulas, examples, warnings and summaries only where the lecture supports them.

   Preserve source segment IDs, frame IDs and video intervals for each note. Use the notes schema agreed with Member 2. Keep generated summaries distinguishable from original lecture text.

   **Complete when:** each note can be traced to supporting lecture material and the notes artifact validates.

6. **Create timestamp-preserving knowledge chunks.**

   Start the chunker with the transcript so work can continue while Member 1 builds fusion. Once `events.json` is available, enrich the chunks with real visual and gesture context and rebuild the output.

   Group coherent explanations together. Keep an equation with the passage explaining it. Join evidence through timestamps and source references; avoid attaching unrelated nearby events.

   Write `chunks.json` with chunk ID, lecture ID, topic, text, start/end, frame references, equations and gesture summaries. Preserve source times independently of generated text.

   **Complete when:** chunks validate, references resolve, and a pointing-related chunk contains the actual linked equation and event evidence.

7. **Choose and implement the retrieval backend.**

   Coordinate a Bedrock Knowledge Base backed by S3 Vectors with Member 2. Prove that a real chunk can be ingested and retrieved with a lecture filter. If access, compatibility or ingestion remains blocked, select the team's FAISS fallback with Bedrock embeddings and document the blocker.

   For the managed path, export each chunk as a text file with a matching metadata sidecar, such as `chunk-001.txt.metadata.json`. Configure no additional chunking so your source boundaries survive indexing. Keep metadata compact: lecture ID, chunk ID, start and end.

   For FAISS, isolate lectures with separate indexes or enforce filtering before selecting final results. Save the embedding configuration alongside the index. Expose a common retrieval interface so chat does not depend on storage-specific details.

   **Complete when:** a known question retrieves supporting evidence among the first three results, and another lecture's content is excluded.

8. **Implement grounded answer generation.**

   In `ai/rag`, accept the agreed chat inputs: `lecture_id`, `question`, optional `at_time`, `level` and `history`. Retrieve evidence from the selected lecture and pass it to Nova with stable chunk IDs.

   Require an answerability decision and references to the supplied evidence. Resolve citation IDs against that evidence and construct citation timestamps, excerpts and frame links from stored source data. Reject invented IDs or timestamps. If a claim loses its support after validation, regenerate or refuse it.

   Return `answerable=false` when the lecture cannot support an answer. Treat retrieval or model outages as service errors. When a question such as "the equation the instructor pointed to" has several possible meanings, use playback context or ask for clarification. Explanation level may change wording, but not the underlying facts.

   **Complete when:** supported questions produce grounded answers, unsupported questions are refused, and ambiguous questions are handled explicitly.

9. **Integrate chat with the backend and frontend.**

   Give Member 2 your callable chat service, configuration requirements and error behavior for the `/chat` route. Give Member 4 an agreed response example with answer text, answerability and citations.

   Test the complete browser flow with an ordinary lecture question, a question requiring equation or gesture evidence, and an unsupported question. Click citations and verify that they seek to the actual supporting moment. Check that frame links work and expired links can be refreshed through the agreed backend path.

   **Complete when:** a real frontend question reaches your service, returns a supported answer and opens the correct lecture moment.

10. **Evaluate the working pipeline.**

    Create 20 questions from the actual recording: 16 supported questions, including five requiring visual or gesture context, and four unsupported questions. Hand-label acceptable answer moments from the cleaned recording. Do not assume the script's timings match the recording.

    Compare fused retrieval with transcript-only retrieval using the same questions, embedding model, chunk boundaries and retrieval settings. Keep the two indexes or variants separate. Record the retrieved IDs and evidence for every question.

    Measure supported evidence in the top three results, using the team's timestamp tolerance of plus or minus 15 seconds. Check content support as well as timing. Report the five contextual questions separately, correct refusals out of four, and false refusals on supported questions. Evaluate the final lecture's equations using the agreed LaTeX metric.

    **Complete when:** results include raw outputs, counts, sample sizes and limitations, and can be reproduced. Do not claim an improvement that was not measured.

11. **Add the Strands agent tools around the tested functions.**

    In `ai/agent`, expose `search_lecture`, `get_moment(t)` and `find_events(type, target)`. Bind tools to the selected lecture, limit tool calls and apply the same evidence and citation checks to the final answer.

    Add `make_quiz` when Member 2's quiz service is available, calling that implementation. Keep the working grounded-chat path usable while integrating the agent.

    **Complete when:** representative questions invoke the appropriate tools and preserve lecture isolation, grounding and citation correctness.

12. **Validate reproducibility and hand off the finished work.**

    Run your modules from a clean checkout using documented commands. Validate all output artifacts, verify clear stage failures and confirm cached outputs are identified correctly. Commit permitted real sample JSON without credentials, signed URLs or videos.

    Give Member 2 setup commands, environment variable names, model configuration, retrieval mode and artifact locations. Give Member 4 verified demo questions, measured results, limitations, AWS evidence and the AI coding tools you used. Ensure the architecture diagram describes the retrieval backend actually used.

    **Complete when:** another team member can reproduce your pipeline and demonstrate a question, a grounded answer, a working timestamp citation and an appropriate refusal.

The essential build sequence is **visuals → notes and fused chunks → retrieval → grounded chat → browser integration**. Evaluation verifies that path; agent tools extend it. If a dependency is missing, continue only with available real inputs and label partial outputs clearly. Keep optional enhancements behind a working core.

This plan adapts `member-3-execution-plan.md`, which was based on the supplied TeachLens team plan. It describes proposed work, not completed implementation.
