# KAIN — Autonomous Brain and Tutor Bridge

Pure PyTorch. No LLM APIs, no agent frameworks.

## Install and verify

Create the `venv` environment, install `requirements.txt`, then run the existing
brain verification harness:

    python -m venv venv
    venv/Scripts/python -m pip install -r requirements.txt
    venv/Scripts/python test_brain.py
    venv/Scripts/python test_tutor_safety.py

Intel XPU support requires an Intel XPU-enabled PyTorch build installed for the
active Python environment. The brain selects XPU first when available, then
CUDA, then CPU.

## Start the Tutor Bridge

Check required local tools and the configured Brain checkpoint without starting
web searches or training:

    venv/Scripts/python tutor_bridge.py --preflight

Preflight uses the same checkpoint loader as Tutor startup when resume is
enabled. To begin the continuous Phase 0 teaching loop after it passes:

    venv/Scripts/python tutor_bridge.py

The Tutor Bridge defaults to deterministic offline relational puzzles
(`LESSON_SOURCE=relational`). Set `LESSON_SOURCE=web` in `.env` to opt into the
allowlisted educational-page pipeline. Python packages for the optional web
source, OCR, and live device checks are listed in `requirements.txt`. To enable
the browser for web lessons, install its Chromium runtime
once with `venv/Scripts/python -m playwright install chromium`. OCR needs
Tesseract, and the optional Whisper voice fallback needs FFmpeg on `PATH`;
restart the terminal or Codex after installing them so Windows refreshes
`PATH`. Tutor video ingestion is disabled because no video host is approved.
Set `BRAIN_CHECKPOINT` to choose the checkpoint
file. By default, the tutor resumes `kain_checkpoint.pt` if it exists and
creates/updates it during periodic saves. This is the same default checkpoint
used by `train.py`.
Tutor App, Tutor Bridge, Data Feeder, `train.py`, and live-assessment correction
or rollback sessions take a shared OS lock for that checkpoint; mastery exams
also hold it while reading. Run only one process against a checkpoint at a
time. A second process will stop with a clear message instead of training a
stale copy and overwriting the first process's work. Tutor App and Tutor Bridge
keep separate curriculum progress, so using one does not complete the other's
lessons.

The live assessment tool loads the same `.env`: `BRAIN_CHECKPOINT` selects the
checkpoint it evaluates, `LESSONS_PER_PHASE` sets the exposure gate, and
`MASTERY_LEDGER` selects the assessment file Tutor Bridge later reads. If you
pass `--mastery-ledger`, use that same path in `MASTERY_LEDGER` for Tutor to
apply its passing records.

Tutor feeds are tagged in the Brain's rehearsal memory by subject (for example,
`tutor:language and perception`) so replay can retain and balance experiences across the
curriculum. This preserves the subject label for sampling; it does not itself
verify that a lesson is correct or that the Brain mastered it.
The Brain also keeps a bounded raw-text archive for replay-window rebuilding
when its online tokenizer grows; this prevents old replay token IDs from being
trained against newly changed tokenizations. Legacy version-1 checkpoints lack
that archive, so their retained replay windows are decoded into a bounded text
archive on load and re-tokenized on the next vocabulary change. This migration
recovers only text represented in the retained windows; discarded source text
cannot be reconstructed from a legacy checkpoint.

## Developmental curriculum

The curriculum is one developmental track. Phases 0–4 teach only foundational
communication and perception: letter names/sounds, first words, common objects,
colors/shapes, listening and speaking, handwriting, reading, short sentences,
familiar pictures, and simple stories. Phase 4 is a foundation mastery gate.
Phase 0 starts with alphabet letter names and sounds, then advances its ordered
starter topics only after an accepted lesson. Early-phase pages must match
multiple words from the selected topic; a generic mention of “word” or “picture”
alone no longer passes relevance filtering.
Before its exam, the parent must confirm that voice input/output works in voice
mode, reading/writing works in chat, and KAIN recognizes the colors/shapes
supported by its current vision branch. The assessment also requires a passing human-rated exam. Advanced
lessons remain locked until that gate passes.

After the gate, phases 5–10 introduce math/scientific thinking, programming,
biology/chemistry/physics, engineering, medical/health sciences, and
interdisciplinary projects—in that order. Each phase requires its lesson quota
and a separate passing human-rated exam. Phase 11 then remains open as an
ongoing catalogue of world skills, including languages, arts/design/3D rendering,
trades, home/outdoor skills, business, humanities, sports, and computer/laptop/
mobile-device use. Edit `world_skills.json` to add domains and search topics;
Tutor rotates through entries in order, persists accepted lesson counts per
topic in `tutor_state.json`, and continues exploring without a final phase.
Medical topics are educational. Cybersecurity is limited to authorized testing and defensive
learning: those searches stay on PortSwigger Web Security Academy, OWASP, or
NIST resources, such as deliberately vulnerable training labs; they do not
search arbitrary targets. Existing progress for retired software, cooking, and mathematics tracks is retained in
`retired_subject_progress` for audit but does not count toward this child's
foundation track.

With `LESSON_SOURCE=web`, Tutor uses DuckDuckGo with Safe Search enabled, but
accepts search results only from a fixed educational-source allowlist in
`tutor_bridge.py`. Every initial
URL and each redirect target is checked before a request is made; the configured
`LEARNING_DOMAINS` list only prioritizes searches and cannot expand that
allowlist. Pages are additionally checked for access walls, content quality,
and `robots.txt` restrictions. Video ingestion is disabled until an approved
video host and safe media-fetch path are implemented. Beginner text can now
pass with 25 words in Phase 0 (45 later), and an
empty or rejected search batch triggers up to two additional topic searches
before the Tutor backs off. Search and page rejection reasons are printed in
the Tutor log. It prioritizes searches on British Council LearnEnglish Kids,
Reading Rockets, Phonics.com, and Khan Academy Kids, then includes a DuckDuckGo
text-search fallback restricted to the same allowlist. Set `LEARNING_DOMAINS`
in `.env` to change the prioritized site list; entries outside the fixed
allowlist will not be fetched.

Each phase also requires the configured accepted-lesson exposure quota; that
count alone is not mastery. Lessons only receive quota credit when `feed_text`
reports at least one optimizer step; zero-step payloads are skipped. Phase
advancement also requires a passing human-rated assessment. Existing version-2
tutor progress is migrated to Phase 0 on its next load because those phase
numbers used a different curriculum.
Tutor's lessons about operating a device or making something are instructional
text and demonstrations; catalog inclusion does not grant the Brain new control
tools. The current desktop bridge can draft text into a specifically approved
window, but it cannot generally operate a computer or mobile phone. Those actions
still require separate, permission-scoped tool implementations and practical
assessments.

The text Brain still learns from text. A separate first visual branch now learns
shape and color from raw RGB pixels, but it uses synthetic teacher-generated
examples plus human corrections, and Tutor Bridge still does not train it from
web images. If `phase0_vision.pt` exists, Tutor Bridge runs downloaded web
images through that local shape/color classifier only when they resemble its
narrow training examples (one vivid shape on a plain light background); it
abstains on obvious out-of-scope images instead of forcing a label. This gate
is a heuristic, not a reliable general-purpose out-of-distribution detector.
For accepted inputs, Tutor includes its explicitly tentative hypothesis beside
OCR in the text lesson. This is inference only: it
does not update visual weights, identify general objects, or make OCR/lesson
claims ground truth. Vision assessments can route the branch's shape/color caption into a
text Brain question-answer turn, but the branches do not share weights or a
jointly learned representation. This is a narrow sensory prototype, not
human-like general vision.

## First raw-pixel vision skill

Train the visual branch on its synthetic Phase 0 shape/color lessons, then test
a still image or camera view. The expected labels are circles, squares, or
triangles in red, green, blue, or yellow; train at least long enough to see the
held-out accuracy printed before using the prediction mode:

    venv/Scripts/python vision_sensory.py train --steps 1000
    venv/Scripts/python live_assessment.py --mode vision --image .\example.png
    venv/Scripts/python live_assessment.py --mode vision --camera
    venv/Scripts/python live_assessment.py --mode vision --image .\example.png --teach-on-correction
    venv/Scripts/python live_assessment.py --mode vision --image .\example.png --ask-brain --question "What color is the shape?"

The camera mode asks before opening the camera, captures/classifies a frame only
when you press C, and does not save frames by default. The visual checkpoint is
`phase0_vision.pt`, separate from
`kain_checkpoint.pt`. With `--teach-on-correction`, marking a prediction wrong
lets you supply one shape/color label. KAIN asks separately before retaining the
image and labels in `vision_lessons/`; when approved, future corrections replay
up to the 256 most recent saved human-labeled images alongside synthetic
shape/color lessons. Archived images are resized to 64×64. If
retention is declined, the current correction is used for that training run but
is not archived. A changed checkpoint is saved only if fixed synthetic
validation does not lose more than five percentage points on either primitive
task. Once at least five distinct saved real images exist, a deterministic
image-level holdout also checks that the update does not regress on those human
labels; the current correction is kept out of that holdout. With fewer examples,
only the synthetic guard applies. This remains a narrow shape/color learner; it does not recognize general
objects or learn visual concepts from web images, and its vision branch does not
share weights with the text Brain. `--ask-brain` passes only the classifier's
short label to the text Brain at inference time; it does not feed raw pixels to
the text model. When resuming synthetic training, KAIN keeps the prior visual
checkpoint if either synthetic validation score regresses by more than five
percentage points; adjust `--max-accuracy-drop` explicitly if needed.

## Try a live assessment

    venv/Scripts/python live_assessment.py --mode chat
    venv/Scripts/python live_assessment.py --mode chat --teach-corrections
    venv/Scripts/python live_assessment.py --mode voice
    venv/Scripts/python live_assessment.py --mode devices
    venv/Scripts/python live_assessment.py --mode desktop
    venv/Scripts/python live_assessment.py --mode coding
    venv/Scripts/python live_assessment.py --mode coding --teach-corrections
    venv/Scripts/python live_assessment.py --mode skill --skill "making vegetable soup"
    venv/Scripts/python live_assessment.py --mode desktop --window-title "WhatsApp" --desktop-task "Thank Alex for the notes"

When a subject reaches its configured lesson quota, create five fresh tasks and
have a human rate KAIN's answers. Four of five must pass to advance that subject
to its next phase; exposure by itself never promotes it:

    venv/Scripts/python live_assessment.py --mode mastery --subject "language and perception"

The mastery exam is human-authored so tasks can test practical use instead of repeating
lesson text. Results are stored in `mastery_assessments.jsonl`; Tutor Bridge
applies a passing record at the next curriculum cycle only if all five human
ratings agree with the recorded score, the active checkpoint still has the
exact SHA-256 hash examined, and the saved stable snapshot has that same hash.
This is human-scored evidence, not an independent objective benchmark.

A passing exam copies the assessed checkpoint to `kain_checkpoint.stable.pt`
(or `STABLE_CHECKPOINT` if set). A failed exam offers a one-time, human-confirmed
restore from that last passing snapshot. You can also request `--mode rollback`
to restore it directly; the current checkpoint is preserved in a dated
`*.pre-rollback-*` backup first. The rollback restores model, tokenizer,
optimizer, and replay state from that snapshot. It does not identify false facts
on its own, and the mastery record is only as reliable as the human ratings.
Stop Tutor before running a mastery exam so it cannot continue updating a
different in-memory Brain while the separate assessment process is grading a
saved checkpoint:

    venv/Scripts/python live_assessment.py --mode rollback

To check a named open-world skill, use `--mode skill --skill "..."`. This accepts
any skill name, asks you to write five fresh tasks, and saves your yes/no ratings
and KAIN's answers to `skill_assessments.jsonl` (or `--skill-ledger`). Four of
five passes marks only that human-rated check as passed; it does not promote a
Tutor phase or certify the skill. For cooking, device use, repairs, and other
hands-on topics, make at least some tasks require an observed real-world
demonstration; a text response alone cannot establish execution ability. Stop
Tutor while assessing so the loaded checkpoint stays fixed.

Coding mode asks the Brain to solve seven function exercises and checks each
answer against core cases and a separate unseen-input transfer suite in a
restricted AST interpreter. A task only passes when both suites pass. Generated
code is not run as normal Python and has no file, network, shell, or desktop access.
Results are appended to `coding_assessments.jsonl`. The evaluator intentionally
supports only simple pure functions (arithmetic, comparisons, branches, bounded
`for` loops over ranges or input lists, and a few built-ins), so advanced code
is reported as unsupported rather than run.
With `--teach-corrections`, a failed exercise offers the option to enter a
reference function. It must pass both suites before KAIN asks separately for
permission to train and save. KAIN then retakes the task against the same core
and transfer suites. This tests generalization to new inputs for those five
function patterns; it still does not establish broad coding ability or transfer
to other algorithms and projects.

Chat mode loads `kain_checkpoint.pt` and records your optional pass/fail ratings
in `assessment_results.jsonl`; by default, assessment chats do not train the Brain. With
`--teach-corrections`, a failed answer can be followed by a parent-provided correction,
separate consent to train and save, and an immediate retest. The retest is evidence
about that example only, not generalization. It prints
the checkpoint's training-token presentations and optimizer-step counts. A small
from-scratch checkpoint is not a conversational model; poor or incoherent replies
are expected until it has learned much more representative language and is tested
on held-out, human-rated tasks. Devices mode asks before opening the camera,
recording a short microphone sample, or playing a speaker tone. It checks hardware
only. The separate visual branch
recognizes basic shape/color labels, and the optional audio branch predicts
characters from locally labeled speech; neither shares latent features with the
text Brain. The Python libraries are listed in
`requirements.txt`; Windows privacy settings and connected hardware still
control whether a device can be opened. Desktop mode checks the foreground
window title against the approved title, asks permission to OCR only that
window, shows KAIN's draft for approval, then asks separately before pasting it
into the already-focused input. Before paste, it explicitly asks to read the
clipboard briefly, replace it with the draft, paste, and restore its former
contents. It never switches windows. For one parent-selected click, use `--mode desktop-click`:
KAIN OCRs the approved window and prints numbered word boxes with their
window-relative centers. The parent names the control and can select an OCR
word such as `#3`, or enter explicit `x,y` coordinates for an icon-only target.
It waits for the parent to refocus the app, rechecks
the foreground window and bounds, and compares OCR text before acting. It then
requires confirmation before clicking. Submission-like actions are detected
from both the parent-written action and the OCR target label, so a target named
`Delete` triggers even when the action text is merely “click this.” Risky clicks
require typing an exact phrase containing both the action and target. This is
one human-directed click, not autonomous screen understanding or a generated
macro. It requires `pyautogui`, `pygetwindow`, and `pytesseract` from
`requirements.txt`.

Voice mode uses push-to-talk turns, passes recognized words into the text Brain,
and reads the reply through Windows text-to-speech. If no learned audio checkpoint
exists, it asks before loading local Whisper weights and before using the
microphone. Whisper is a pretrained fallback, not speech ability learned by KAIN;
the first fallback run may download the `tiny` model weights.

With `--teach-corrections`, a human-corrected microphone transcript can be saved
as a local speech lesson. After at least five saved clips across two distinct
phrases, voice mode asks separately before training the CTC recognizer in-session.
It switches the next voice turn to that from-scratch model only if held-out
character error improves; otherwise it keeps the existing speech checkpoint.

## Teach KAIN speech from recorded audio

For a from-scratch audio path, collect short clips while typing the exact words
spoken, train a CTC character recognizer, then use its checkpoint in voice mode:

    venv/Scripts/python audio_sensory.py collect --count 30 --seconds 4
    venv/Scripts/python audio_sensory.py train --epochs 30
    venv/Scripts/python audio_sensory.py listen
    venv/Scripts/python live_assessment.py --mode voice

Collection asks before opening the microphone and stores WAV files and typed
transcripts locally in `audio_lessons/`. It rejects silent/non-finite clips,
audio outside 0.5–8 seconds, and transcripts that cannot fit the model's CTC
time steps. Training keeps repeated copies of an
exact transcript on one side of the train/validation split, and requires at
least two distinct normalized phrases so validation includes unseen text.
Training prints held-out character error rate before and after fitting; it only
replaces the speech checkpoint when that score strictly improves and is finite.
Otherwise, the previous checkpoint is kept. A small held-out set can still give
noisy estimates, so use varied phrases and speakers and judge performance with
separate live assessments too. When `phase0_audio.pt` exists, voice mode uses this
from-scratch recognizer and sends its transcription to the text Brain; otherwise
it offers the pretrained Whisper adapter. This small model needs varied,
accurately labeled examples and is not expected to match general-purpose ASR.

## Train from local files

Training now refuses to start without a valid, hash-pinned `manifest.json`.
Choose explicit local UTF-8 files for all three splits. The repository has
starter training files and one validation file, but no fresh sealed test file;
do not reuse a test file that has already guided model or hyperparameter
choices. Create or choose a genuinely untouched test file first, then build and
verify the manifest:

    venv/Scripts/python dataset_manifest.py build --train starter_books/01_alphabet_and_words.txt starter_books/02_children_stories.txt starter_books/03_beginner_dialogues.txt starter_books/04_comprehensive_dialogues.txt --validation validation/05_heldout_dialogues.txt --test NEW_UNSEEN_TEST.txt --output manifest.json
    venv/Scripts/python dataset_manifest.py verify --manifest manifest.json

Replace `NEW_UNSEEN_TEST.txt` with the path to that test file. The builder
records file hashes and refuses missing splits, changed sources, and exact
duplicates across splits. Files are the split units, so split multi-document
corpora into source files before building the manifest. Exact hash checks do
not detect paraphrases or partial-document overlap. The builder records
explicit file assignments; it does not randomly repartition files. Use the
seeded document splitter upstream if you need it, and pass `--seed` only to
record that upstream seed for provenance.

Train only from the manifest's training files; validation is used for before
and after loss reporting. The training command does not train on or score the
sealed test split:

    venv/Scripts/python train.py --manifest manifest.json --preset tiny --checkpoint kain_candidate_next.pt

Re-running resumes from the checkpoint. Training defaults to CPU; select a
different device explicitly only after checking that its runtime works. The
default checkpoint is `BRAIN_CHECKPOINT` from `.env` or the project checkpoint
if unset. The checkpoint path may not overwrite a manifest or any corpus file.
Sub-folder names become rehearsal domains. The optional `--data` flag is only
accepted when it exactly matches the manifest's training split.

## Optional KAIN V2 novelty memory

`OnticMonad` is an experimental, parameter-free novelty-memory module. Each
Transformer block tracks a bounded table of pooled hidden-state prototypes;
its “metabolic friction” is the RMS distance to the closest prototype, and a
fixed sinusoidal phase vector modulates a small residual. This is a measurable
activation residual, not biological metabolism, consciousness, or a guarantee
of faster learning. Existing checkpoints remain on the original architecture
unless this option is explicitly enabled:

    venv/Scripts/python train.py --manifest manifest.json --checkpoint kain_candidate_next.pt --ontic-monad

The option can resume the configured checkpoint and retain its learned weights;
it adds no trainable parameters. Run it only after other teachers using that
checkpoint have exited. Compare held-out loss and the reported friction over
the same validation text before deciding whether this experimental mode helps.

## Check whether training helped

Keep validation text outside the training split. `train.py` reads validation
files from the verified manifest and prints token-weighted loss and perplexity
before and after training, with tokenizer growth frozen so the comparison is
meaningful. Lower loss means the model predicts that validation text better.
The sealed test split is not used during training; reserve its final evaluation
for the separate test-release step. Generation is useful to inspect, but one
sample alone does not establish learning or factual correctness:

    venv/Scripts/python -c "from core import AutonomousBrain; b=AutonomousBrain.from_checkpoint('kain_checkpoint.pt'); print('held-out loss:', b.evaluate_loss(open('validation/05_heldout_dialogues.txt', encoding='utf-8').read())); print(b.generate('A prompt from the lesson:', max_new_tokens=100, temperature=0.0))"

Record the printed loss before a run and compare it afterward. If the training
text is also used as validation text, this measures memorization rather than
performance on unseen examples.

## Measure learning from examples

`meta_learning_eval.py` runs a read-only, deterministic exam on three small
symbolic task families: inferring an affine numeric rule, identifying a string
transformation, and extending a relational order. It writes per-family scores,
answers, and the checkpoint SHA-256 to `eval_reports/`. It does not train the
model or save over its checkpoint. Keep these generated prompts out of all
training inputs. Run the same seed and task count to compare checkpoints:

    venv/Scripts/python meta_learning_eval.py --checkpoint kain_checkpoint.pt --seed 20261028

This is an initial transfer diagnostic, not a full meta-learning benchmark: it
tests inference from examples, not weight adaptation, and covers only three
symbolic task families. It does not establish general-purpose ability.

## Train a candidate without changing the active checkpoint

First, run a baseline evaluation while PyTorch is working:

    venv/Scripts/python meta_learning_eval.py --checkpoint kain_checkpoint.pt --seed 20261028 --tasks-per-family 50

Create a separate candidate copy. This refuses to overwrite an existing
candidate, so keep or inspect an earlier experiment before starting another:

    venv/Scripts/python candidate_workflow.py start

Train the candidate. For `train.py`, pass `--checkpoint kain_candidate_next.pt`.
For Tutor Bridge, Tutor App, or Data Feeder, set `BRAIN_CHECKPOINT` to
`kain_candidate_next.pt` in the launching PowerShell session before starting that
program:

    $env:BRAIN_CHECKPOINT = "kain_candidate_next.pt"
    venv/Scripts/python tutor_bridge.py

Then evaluate the candidate using the same seed and task count:

    venv/Scripts/python meta_learning_eval.py --checkpoint kain_candidate_next.pt --seed 20261028 --tasks-per-family 50

Promotion requires an improvement in the selected target family, no other
family regressing by more than two percentage points, matching benchmark
settings, and report hashes matching both current checkpoints. It saves and
verifies a dated backup before replacing the active checkpoint:

    venv/Scripts/python candidate_workflow.py promote --baseline-report eval_reports/BASELINE.json --candidate-report eval_reports/CANDIDATE.json --target-family affine_rule_transfer

Replace the two report filenames with the actual files in `eval_reports/`.
The same candidate can be trained by only one process at a time. The active
checkpoint is read-only during candidate training; promotion takes locks on
both files.

## Sizes (parameters at a 32k vocabulary)
| preset | params | context | practical hardware            |
|--------|--------|---------|-------------------------------|
| tiny   | ~1 M   | 128     | any CPU (tests)               |
| small  | ~25 M  | 256     | laptop / small GPU            |
| base   | ~111 M | 512     | one 16-24 GB GPU              |
| large  | ~516 M | 1024    | one 80 GB GPU                 |
| xl     | ~1.0 B | 1024    | one 80 GB GPU, very slow      |

## Using it as a library
    from core import AutonomousBrain
    from memory import IntakeBuffer
    brain = AutonomousBrain.from_preset("base")          # empty brain
    brain.bootstrap_tokenizer([sample_text])             # once, before big training
    brain.feed_text(page_text, domain="news")            # or feed_files / feed_stream
    print(brain.generate("Once upon", max_new_tokens=100))
    brain.save_checkpoint("brain_state.pt")
