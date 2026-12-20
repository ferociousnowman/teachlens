# Member 1: gestures, signs and fusion

Everything here runs locally on CPU; no AWS calls. The outputs (`gestures.json`, `signs.json`,
`events.json`) are what Member 2's pipeline stores and Members 3 and 4 read.

| Folder | What it does |
| --- | --- |
| `ai/gestures` | Video → pose and hand landmarks → per-frame hand shapes → time segments (`gestures.json`). Also the distance test (`spike`), live webcam check (`live`) and scoring against hand labels (`evaluate`). `schemas.py` re-exports the JSON contracts from `backend/app/contracts.py`. |
| `ai/signs` | Record sign clips, train a small classifier, test it on a person it never saw, find signs in a lecture (`signs.json`). |
| `ai/fusion` | Join transcript words, gestures, signs and board boxes on one timeline (`events.json`). |
| `tests` | 33 tests: real MediaPipe on sample photos, plus synthetic data with known answers. |

## 1. Setup (once per machine)

Python 3.11, as in the plan (MediaPipe lags new Python releases; this was built and tested on 3.11.15). From the repo root in PowerShell:

```powershell
py -3.11 -m venv .venv          # or: uv venv --python 3.11
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements-ai.txt
python -m ai.gestures download-models      # 4 MediaPipe models, about 40 MB, into models/
python -m pytest tests -q                  # expect 33 passed
```

All commands below assume the venv is active and you are in the repo root. Put videos under
`data/` (git ignores it, and every `*.mp4`).

## 2. Tonight: the distance test (gate 0)

The risk is that the instructor's hands are too small in a real lecture shot. Test it before anyone records the demo.

1. Shoot 20–30 s on the phone exactly as the lecture will be shot (see "Recording" in `PLAN.md`): landscape 1080p, 2–3 m away, waist-up with the board. Do each gesture for about a second: point at the board, count 1-2-3 on your fingers, open palm, thumbs up, raise a hand, and three or four quick beat strokes.
2. Copy it to `data/raw/spike.mp4` and run:

   ```powershell
   python -m ai.gestures spike data/raw/spike.mp4 --json data/raw/spike.json
   ```

3. Read the last lines:

   | Verdict | Meaning | Do |
   | --- | --- | --- |
   | `Hands are detectable` (≥ 80 % of visible wrists) | Framing works | Tell the recorder to keep it. Use the named strategy for `run` |
   | `Marginal` (50–80 %) | Hands are small | Move closer or zoom in, record again, compare `median palm length` (bigger is better) |
   | `Too far` (< 50 %) | Hand shapes are unreliable | Much closer. Raised hand and emphasis come from the body pose and still work |

4. Open `data/raw/spike_spike.mp4` (written next to the input) to see what was found. Send the framing advice to whoever records the lecture.

The three methods it compares: `full` runs the hand model on the whole frame; `crop` cuts a square around each wrist the pose model finds and enlarges it (better when hands are small); `holistic` is MediaPipe's combined model. `run` defaults to `auto` = crop, falling back to full when the crops find nothing.

## 3. Live check with the webcam

```powershell
python -m ai.gestures live              # q to quit; --source 1 for another camera
```

The window is mirrored like a mirror, but `left`/`right` always mean the person's own hand.
Use it to see which hand shapes the rules accept before the lecture is recorded.

## 4. Processing a lecture

```powershell
python -m ai.gestures run data/raw/lecture.mp4 -o data/out/lecture            # landmarks.json.gz + gestures.json
python -m ai.signs infer data/out/lecture/landmarks.json.gz -o data/out/lecture/signs.json
python -m ai.fusion --transcript data/out/lecture/transcript.json `
                    --gestures data/out/lecture/gestures.json `
                    --signs data/out/lecture/signs.json `
                    --visuals data/out/lecture/visuals.json `
                    -o data/out/lecture/events.json
```

- `run` options: `--fps 15` (frames sampled per second), `--strategy auto|crop|full|holistic` (use the spike's pick), `--mirrored` for selfie-mirrored footage.
- Re-running only the rules is fast: `python -m ai.gestures detect data/out/lecture/landmarks.json.gz -o data/out/lecture/gestures.json [--min-score 0.6]`.
- `--signs` and `--visuals` are optional for fusion. Without visuals, pointing references have no target box.
- Speed, measured on this laptop's CPU with a 4-second test clip: about 70 ms per sampled frame with `auto`, so roughly one minute of processing per minute of video at 15 fps. Re-measure on the real lecture and give Member 2 that number.

## 5. What the outputs mean

| File | Contents | `score` means |
| --- | --- | --- |
| `landmarks.json.gz` | Per sampled frame: time, 33 pose points `[x, y, z, visibility]`, up to one hand per side with 21 image points and 21 world points | – |
| `gestures.json` | Time segments: `point two three four open_palm fist thumbs_up thumbs_down pinch raised_hand emphasis`, which hand, finger count, and for `point` the fingertip and direction | Hand shapes: mean finger-pattern match, 0–1. Raised hand: how far above the shoulders. Emphasis: stroke speed vs threshold. **None of these are probabilities**; the file's `score_meaning` says so |
| `signs.json` | Time segments for the trained sign vocabulary | Classifier probability of the winning windows. Start and end are accurate to about half a window |
| `events.json` | `pointing_reference`, `enumeration`, `emphasis`, `sign`, each with `evidence` (what was detected, from which source), `segment_ids`, `frame_ids`, enumeration `items`, pointing `target` | The lowest score among its evidence. `source: "inferred"`, because an event is a conclusion drawn from detections |

How fusion decides:

- **Pointing reference:** a `point` gesture plus a word like *this, these, that, here, there, look, see, notice* within 1.5 s. The target is the board box the fingertip is on or points at (within 8 % of the frame diagonal).
- **Enumeration:** ordinal words (*first, second, third…*) each matched to a hand showing that many fingers, at least two in increasing order. The items are the words after each ordinal.
- **Emphasis:** a phrase like *important, remember, key point, exam, pay attention*. A beat gesture, point or raised hand within 2 s is added as supporting evidence; speech alone still counts, and `modalities` shows which.
- **Sign:** every detected sign, linked to the transcript segment it falls in.

All names, fields and types are in [`backend/app/contracts.py`](../backend/app/contracts.py), the team's single source of truth.

## 6. Signs: data, training and the honest number

The plan's claim is **"recognises a 5-sign vocabulary, tested on a signer it never saw"**, never "translates ISL".

1. **Choose 5 signs** from the ISLRTC dictionary and watch each video. Candidates: question, important, repeat, understand, stop. Prefer signs the hands alone tell apart (the model sees hands only, not face or mouth).
2. **Everyone records** (about 20 min each; works remotely). Signer numbers are 1–4:

   ```powershell
   python -m ai.signs record --signer 1 --signs question,important,repeat,understand,stop,unknown --reps 20
   ```

   SPACE starts a sign's batch, S skips it, Q quits. Each clip is 2 s after a short countdown. Clips are saved as `data/signs/signer1_question_01.mp4` and so on. Recording again continues the numbering.
3. **The `unknown` class matters as much as the signs.** Record ordinary teaching movement: pointing, counting on fingers, writing in the air, scratching your head, waving, resting your hands. With too narrow an `unknown`, the model labels every gesture it hasn't seen as a sign (seen in testing: pointing was called a sign with 0.94 probability).
4. Remote members send their `data/signs` folder by drive, **never git**.
5. **Train** once you have clips from at least 2 people (all 4 is the goal):

   ```powershell
   python -m ai.signs train data/signs        # writes models/signs.joblib and models/signs_report.json
   ```

   It runs four rounds, each leaving one person out of training and testing on them, then trains the final model on everyone. The report gives:
   - accuracy per held-out person;
   - known-sign accuracy;
   - the share of real signs wrongly rejected as unknown;
   - the share of unknowns correctly rejected;
   - the confusion matrix.

   Landmarks are cached in `data/cache`, so re-training takes seconds.
6. **Decide by the numbers:** with 5 signs plus unknown, guessing scores about 1 in 6. If known-sign accuracy on held-out people is poor, drop the most confused signs and keep 3 (the plan's fallback). Commit `models/signs.joblib` and `models/signs_report.json`; both are small and contain no video.

## 7. Evaluation: gesture precision and recall

1. Copy [`docs/gesture_labels_template.csv`](gesture_labels_template.csv) to `data/labels/take1.csv`. Watch the recorded lecture and write one row per gesture you see: `start,end,label,hand`. Times can be `1:23.5`. `hand` is the instructor's own hand.
2. Score:

   ```powershell
   python -m ai.gestures evaluate data/out/lecture/gestures.json data/labels/take1.csv --json data/out/lecture/gesture_eval.json
   ```

   A detection counts if the label matches and the time overlap (intersection over union) is at least 0.5.
3. Report precision and recall with the number of labelled gestures next to them (for example "precision 0.83, recall 0.71, 24 labelled gestures, 2 takes"). Do it on the second take too, which the rules were not tuned on.

## 8. For Member 2: calling it from the backend

```python
from ai.gestures.extract import extract_video
from ai.gestures.detect import detect_gestures, write_json
from ai.signs.infer import detect_signs
from ai.fusion.fuse import fuse

lm = extract_video(video_path, out_dir / "landmarks.json.gz", sample_fps=15, strategy="auto", quiet=True)
gestures = detect_gestures(lm)
write_json(gestures, out_dir / "gestures.json")
signs = detect_signs(lm, "models/signs.joblib")
events = fuse(transcript, gestures, signs, visuals)   # dicts shaped like schemas.TranscriptFile / VisualsFile
```

- The transcript must be `{"segments": [{"id", "start", "end", "text", "words": [{"word", "start", "end", "confidence"}]}]}` in seconds. Convert Transcribe's output to this; segments without word times still work, with less precise timing.
- **Board boxes (Member 3)** must be `[x0, y0, x1, y1]` as fractions of the *lecture video frame*, taken from a frame of that video at time `t`. Boxes from the slide PDF do not line up with the fingertip and will give wrong targets.
- Every function validates its output against the contracts before returning, so a contract break fails loudly.

## 9. Limitations to state in the README

- Hand shapes need visible hands of reasonable size. The spike decides the framing. Raised hand and emphasis use body pose only and work from further away.
- `left`/`right` assume an ordinary (not mirrored) camera; use `--mirrored` otherwise.
- Gesture scores are pattern-match strengths, not calibrated probabilities.
- Emphasis needs repeated back-and-forth strokes; a single sweeping move is not counted.
- Signs: a closed vocabulary of 3–5 signs, trained on four people, hands only. Not sign-language translation.
- The pointing target is 2D geometry: the nearest box on or along the finger's direction in the image. It does not know depth.

## 10. Troubleshooting

| Problem | Fix |
| --- | --- |
| `model file missing` | `python -m ai.gestures download-models` |
| Want MediaPipe's own log lines back | `$env:TEACHLENS_NATIVE_LOGS=1` before the command (the CLIs hide them) |
| Camera won't open | `--source 1` (live) or `--camera 1` (record); close other apps using it |
| Tests skip | The first run downloads MediaPipe's sample photos into `tests/fixtures/images`; needs internet once |
| Labels file rejected | Labels must be one of the gesture names above; the error names the line |
