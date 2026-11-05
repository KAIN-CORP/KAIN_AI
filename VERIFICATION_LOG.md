# Verification log

Commands and results observed in this workspace. No credentials or API keys are recorded here.

## Baseline checks

- Baseline root test count: 119 (measured before adding `verify_all.py` tests).
- `py --version` -> `Python 3.11.9`.
- `py -m pytest -q` -> failed: system Python has no pytest installed.
- `..\venv\Scripts\python.exe -m pytest -q` -> failed during collection because existing `venv` PyTorch could not load `torch\lib\c10_xpu.dll` (`PermissionError: [WinError 5]`).
- Created root `.venv` with `py -3.11 -m venv .venv`.
- `python -c "import torch; print(torch.__version__, torch.rand(2,2))"` in root `.venv` -> `2.15.0+cpu` and a real 2x2 tensor.
- Root requirements installed into root `.venv`; `aiohttp` was also installed because `tutor_app.py` imports it but root `requirements.txt` omitted it. This omission remains to be fixed in source.
- `.venv\Scripts\python.exe -m pytest -q` -> failed during collection because pytest recursed into `jarvis\` and imported the nested `memory` package instead of root `memory.py`.
- `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis` -> `119 passed, 38 subtests passed in 13.25s`.
- From `jarvis\`: `..\.venv\Scripts\python.exe -m pytest -q` -> `36 passed, 3 subtests passed in 5.49s`.
- After adding `STATE.md`, `DECISIONS.md`, `VERIFICATION_LOG.md`, and `HUMAN_TODO.md`, reran `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis` -> `119 passed, 38 subtests passed in 16.29s`.
- After the same documentation changes, reran the nested suite with `..\.venv\Scripts\python.exe -m pytest -q` from `jarvis\` -> `36 passed, 3 subtests passed in 3.41s`.
- After adding `verify_all.py` and `test_verify_all.py`, `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis` -> `121 passed, 38 subtests passed in 16.77s`.
- After adding the verifier, the nested suite run from `jarvis\` -> `36 passed, 3 subtests passed in 3.55s`.
- First `.venv\Scripts\python.exe verify_all.py` run -> verifier detected a `NameError` while appending its log after printing the gates. This implementation defect was fixed; no gate was treated as passing because of it.
- Fixed `.venv\Scripts\python.exe verify_all.py` -> exit code 1 as expected because 19 gates remain unmet; G02, G03, and G19 passed. G03 measured root `121 passed, 38 subtests passed` and nested `36 passed, 3 subtests passed`, with zero skipped/errors. The full 22 one-line gate results and captured test output were appended by the verifier below.
- Pinned base dependency install check: `.venv\Scripts\python.exe -m pip install -r requirements.txt` -> every listed package already satisfied; `pip check` -> `No broken requirements found.`
- After pinning requirements, root test suite -> `121 passed, 38 subtests passed in 16.60s`; separate existing nested suite -> `36 passed, 3 subtests passed in 3.45s`.
- `python -m training.overfit_proof --json reports\overfit_proof.json` -> real output: initial loss `2.811540365219116`, final loss `0.00155819917563349`, ratio `0.0005542154738056029`, 120 steps, 0.273345 seconds, 26,496 parameters.
- After adding the proof and parameter tests, root suite -> `124 passed, 38 subtests passed`; nested suite -> `36 passed, 3 subtests passed`, both with zero skips.
- The verifier's first direct-file invocation of the proof script failed to import the root model. It now invokes the module; the subsequent verifier run measured G04 PASS with ratio `0.0005542154738056029` and G08 PASS with 2 parameter-count tests.
- The same run leaves G01 FAIL until an actual fresh-clone requirements install is recorded. Overall: 5 PASS, 17 FAIL; exact per-gate outcomes are in the verifier-run section below.
- Exact resume test `.venv\Scripts\python.exe -m pytest -vv test_resume_equivalence.py` -> `1 passed in 4.93s`; it compares all 20 observed step losses in one run against 10 steps, save/load, and 10 resumed steps.
- After checkpoint/RNG changes, root suite -> `125 passed, 38 subtests passed in 13.86s`; nested suite -> `36 passed, 3 subtests passed in 3.44s`, no skips.
- Latest verifier run after exact resume -> G05 PASS; G03 measured `125 passed` root and `36 passed` nested with zero skips. Total 6 PASS and 16 FAIL; G01 remains FAIL pending a real fresh-clone install.
- First focused run of `test_data_pipeline.py` -> 1 failed, 1 passed because the new test compared Windows path strings with `Path` objects. The test was corrected to compare resolved `Path` values; rerun -> `2 passed in 2.63s`.
- After the data-pipeline tests, root suite -> `127 passed, 38 subtests passed in 17.06s`; separate nested suite -> `36 passed, 3 subtests passed in 3.55s`.
- An isolated root test required normal local Windows loopback because the sandbox blocked Python's asyncio self-pipe; elevated isolated rerun passed in 2.79s.
- Baseline commit: `94f03af6` (`baseline`).

## Verifier run 2026-11-05T07:28:01.256585+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=True; clean-clone install evidence is recorded separately
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 121, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 FAIL: no real training/overfit_proof.py records initial and final CPU loss
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_parameter_count.py
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 FAIL: possible credential value found in tracked file jarvis/teacher/teacher_client.py; value suppressed
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

## Verifier run 2026-11-05T07:29:55.710441+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=True; clean-clone install evidence is recorded separately
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 121, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 FAIL: no real training/overfit_proof.py records initial and final CPU loss
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_parameter_count.py
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 39%]
.......................................................... [ 87%]
...............                                                          [100%]
121 passed, 38 subtests passed in 13.32s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.38s
```

### Tokenizer scale-test step (2026-11-05)

Command: `.venv\Scripts\python.exe -m pytest -q test_tokenizer_scale.py`

```text
..                                                                       [100%]
2 passed in 15.24s
```

Command: `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
129 passed, 38 subtests passed in 25.09s
```

Command from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 3.40s
```

### Fail-closed arbitrary-code step (2026-11-05)

Focused command: `.venv\Scripts\python.exe -m pytest -q test_code_execution_limits.py test_coding_assessment.py`

```text
8 passed, 7 subtests passed in 2.63s
```

Root suite: `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
132 passed, 38 subtests passed in 25.16s
```

Nested suite, from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 3.36s
```

### MOCK emergency-stop safety step (2026-11-05)

Focused command: `.venv\Scripts\python.exe -m pytest -q test_hardware_safety.py test_capability_policy.py test_desktop_actions.py`

```text
14 passed, 14 subtests passed in 3.17s
```

Root suite: `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
135 passed, 38 subtests passed in 25.23s
```

Nested suite, from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 3.52s
```

### MOCK-only peripheral boundary step (2026-11-05)

Focused checks: `.venv\Scripts\python.exe -m pytest -q test_mock_boundary.py test_hardware_safety.py test_desktop_actions.py test_audio_sensory.py test_vision_sensory.py`

```text
35 passed, 17 subtests passed in 3.53s
```

Full root suite: `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
137 passed, 38 subtests passed in 28.22s
```

Nested suite, from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 3.36s
```

### Mock teacher-tutor implementation step (2026-11-05)

Focused command: `.venv\Scripts\python.exe -m pytest -q test_tutor_loop.py test_verify_all.py`

```text
7 passed in 6.15s
```

Full root suite: `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
142 passed, 38 subtests passed in 73.36s
```

Nested suite, from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 10.70s
```

### Real random-init Transformer tutor run (2026-11-05)

Command: `.venv\Scripts\python.exe -m tutor.teaching_by_ai --mode teach`

```text
status: COMPLETE
color fact blue: NOT_MASTERED; best quiz score 0.0 after 8 rounds
arithmetic fact two plus two: NOT_MASTERED; best quiz score 0.0 after 8 rounds
held-out exam: 0/100 (0.0%); 50 questions per topic
train/quiz/final-exam hash overlap: 0
```

The run created the actual `tutor_log.csv`, `mastery_progress.png`, `reports/tutor_report.md`, and `EVAL_REPORT.md`. No mastery claim is made; the model exhausted the allowed rounds and missed the exam.

Resume-state regression fix and focused tests: `.venv\Scripts\python.exe -m pytest -q test_tutor_loop.py test_hardware_safety.py`

```text
8 passed in 6.06s
```

Full root suite after the fix: `.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
142 passed, 38 subtests passed in 75.12s
```

Nested suite after the fix, from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 11.00s
```

### Licensed corpus and manifest metadata step (2026-11-05)

Focused tests: `.venv\Scripts\python.exe -m pytest -q test_dataset_manifest.py test_data_pipeline.py`

```text
11 passed in 5.00s
```

Corpus generation and integrity verification:

```text
Created CC0 corpus files: train=7134 bytes, validation=1826 bytes, test=1827 bytes
Manifest: D:\KAIN CORP\KAIN_AI\data\demo_corpus\manifest.json
Manifest verified: D:\KAIN CORP\KAIN_AI\data\demo_corpus\manifest.json
train: 1 file(s)
validation: 1 file(s)
test: 1 file(s)
```

Full root suite: `145 passed, 38 subtests passed in 51.34s`; nested suite: `36 passed, 3 subtests passed in 8.85s`.

### First real CPU training run and artifacts (2026-11-05)

The first command stopped before optimization with `NameError: time is not defined` while creating a run timer. The exact traceback and correction are in `reports/errors.log`. After importing the missing standard-library module, the same training command completed:

```text
new 'tiny' brain on cpu: 842,880 parameters
tokenizer bootstrap: +148 tokens (vocab 407)
validation loss before training: 6.0004
10 passes; final checkpoint at optimizer step 49
validation loss after training: 1.7250 (change -4.2755)
```

Latest run log measurements: train loss `6.00465699 -> 1.29790437`; validation loss `6.00044706 -> 1.72498840`; final throughput `8211.6509` tokens/second. The measured run used the CPU-only tiny preset with 861,824 active parameters. It generated 20 fixed-seed samples. Non-empty outputs: `checkpoints/demo_train.pt` (10,654,195 bytes), `loss.png` (5,770 bytes), and `samples.md` (1,845 bytes).

Focused artifact tests: `3 passed in 6.30s`; latest full root suite: `146 passed, 38 subtests passed in 50.27s`; nested suite: `36 passed, 3 subtests passed in 8.33s`.

## Verifier run 2026-11-05T07:31:14.393387+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=True; clean-clone install evidence is recorded separately
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 121, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 FAIL: no real training/overfit_proof.py records initial and final CPU loss
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_parameter_count.py
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 39%]
.......................................................... [ 87%]
...............                                                          [100%]
121 passed, 38 subtests passed in 15.86s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.27s
```

## Verifier run 2026-11-05T07:33:52.149905+00:00

Command: `python.exe verify_all.py`

- G01 PASS: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; clean-clone install evidence is recorded separately
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 121, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 FAIL: no real training/overfit_proof.py records initial and final CPU loss
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_parameter_count.py
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 39%]
.......................................................... [ 87%]
...............                                                          [100%]
121 passed, 38 subtests passed in 13.24s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.34s
```

## Verifier run 2026-11-05T07:38:19.404964+00:00

Command: `python.exe verify_all.py`

- G01 PASS: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; clean-clone install evidence is recorded separately
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 124, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 FAIL: Traceback (most recent call last):
  File "D:\KAIN CORP\KAIN_AI\training\overfit_proof.py", line 13, in <module>
    from network import BrainConfig, BrainNetwork
ModuleNotFoundError: No module named 'network'
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 PASS: ..                                                                       [100%]
2 passed in 1.54s
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 38%]
.......................................................... [ 85%]
..................                                                       [100%]
124 passed, 38 subtests passed in 13.78s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.38s
```

## Verifier run 2026-11-05T07:40:18.799742+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 124, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.2735047999995004, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 PASS: ..                                                                       [100%]
2 passed in 1.59s
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 38%]
.......................................................... [ 85%]
..................                                                       [100%]
124 passed, 38 subtests passed in 13.68s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.42s
```

## Verifier run 2026-11-05T07:41:48.083022+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 124, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.27362040000025445, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_resume_equivalence.py
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 PASS: ..                                                                       [100%]
2 passed in 1.53s
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 38%]
.......................................................... [ 85%]
..................                                                       [100%]
124 passed, 38 subtests passed in 16.30s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.44s
```

## Verifier run 2026-11-05T07:46:02.271751+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 125, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.26572179999948276, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 PASS: .                                                                        [100%]
1 passed in 2.91s
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 PASS: ..                                                                       [100%]
2 passed in 1.54s
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 38%]
.......................................................... [ 84%]
...................                                                      [100%]
125 passed, 38 subtests passed in 13.71s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.50s
```

## Verifier run 2026-11-05T07:47:13.461970+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 125, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.26677680000011605, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 PASS: .                                                                        [100%]
1 passed in 2.95s
- G06 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_data_pipeline.py
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 PASS: ..                                                                       [100%]
2 passed in 1.56s
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 38%]
.......................................................... [ 84%]
...................                                                      [100%]
125 passed, 38 subtests passed in 13.63s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.46s
```

## Verifier run 2026-11-05T07:51:21.524438+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 127, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.28728309999951307, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 PASS: .                                                                        [100%]
1 passed in 2.93s
- G06 PASS: ..                                                                       [100%]
2 passed in 1.57s
- G07 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_tokenizer_scale.py
- G08 PASS: ..                                                                       [100%]
2 passed in 1.50s
- G09 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_code_execution_limits.py
- G10 FAIL: no tests ran in 0.00s
ERROR: file or directory not found: test_hardware_safety.py
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 37%]
...............................................................................                                                    [100%]
127 passed, 38 subtests passed in 15.29s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.39s
```

## Verifier run 2026-11-05T08:05:32.771158+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 137, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.27313219999996363, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 PASS: .                                                                        [100%]
1 passed in 2.88s
- G06 PASS: ..                                                                       [100%]
2 passed in 1.56s
- G07 PASS: ..                                                                       [100%]
2 passed in 12.85s
- G08 PASS: ..                                                                       [100%]
2 passed in 1.85s
- G09 PASS: ...                                                                      [100%]
3 passed in 4.94s
- G10 PASS: ...                                                                      [100%]
3 passed in 5.26s

..                                                                       [100%]
2 passed in 5.09s
- G11 FAIL: no real reports/train_log.csv exists
- G12 FAIL: missing or empty real training artifacts: ['loss.png', 'samples.md']
- G13 FAIL: automated tutor loop tests and log-derived progress chart are not complete
- G14 FAIL: no tutor interruption/resume test exists
- G15 FAIL: EVAL_REPORT.md with per-topic and overall exam results is missing
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 FAIL: DATA_SOURCES.md is missing
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 35%]
.........................................................................................                                          [100%]
137 passed, 38 subtests passed in 25.07s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 3.38s
```

## Verifier run 2026-11-05T08:41:10.310855+00:00

Command: `python.exe verify_all.py`

- G01 FAIL: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=False
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 146, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.9530110000014247, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 PASS: .                                                                        [100%]
1 passed in 9.78s
- G06 PASS: ...                                                                      [100%]
3 passed in 5.23s
- G07 PASS: ..                                                                       [100%]
2 passed in 35.77s
- G08 PASS: ..                                                                       [100%]
2 passed in 4.88s
- G09 PASS: ...                                                                      [100%]
3 passed in 5.08s
- G10 PASS: ...                                                                      [100%]
3 passed in 4.96s

..                                                                       [100%]
2 passed in 5.08s
- G11 PASS: latest run 20261105T083114357695Z: train loss 6.004657->1.297904; validation loss 6.000447->1.724988
- G12 PASS: loss plot, samples, and checkpoint are non-empty
- G13 PASS: .....                                                                    [100%]
5 passed in 5.42s
- G14 PASS: .                                                                        [100%]
1 passed, 4 deselected in 5.12s
- G15 PASS: 100+ held-out questions and documented overlap check
- G16 FAIL: tutor_report.md with measured mastery status is missing
- G17 PASS: dataset source, license, and provenance fields are required
- G18 FAIL: cloud\colab_train.ipynb is missing from the canonical project root
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 FAIL: TRAIN_GUIDE.md is missing
- G21 FAIL: FRESH_CLONE_AUDIT.md is missing; independent clone/venv run has not been recorded
- G22 FAIL: missing records: ['FINAL_REPORT.md']

### Captured test command output

```text
................................................ [ 32%]
........................................................................ [ 82%]
..........................                                 [100%]
146 passed, 38 subtests passed in 77.16s (0:01:17)

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 10.67s
```

## Final root-suite run after verifier and recovery-record changes

Command: `.\.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
149 passed, 38 subtests passed in 74.33s (0:01:14)
```

Command from the retained legacy scaffold folder: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 10.51s
```

Both commands exited 0. No test was skipped. The nested folder was already present; no new Jarvis subfolder was created.

## Fresh-clone issue found during audit

The fresh clone's first full root suite run reported `1 failed, 148 passed, 38 subtests passed`. The failing test was `test_web_learning_rejects_unapproved_sources`: it attempted to patch `tutor_app.DDGS`, which does not exist when the explicitly optional `ddgs` extra is absent. The test uses a fake provider, so the fixture now creates the fake attribute with `create=True`; all safety assertions remain unchanged. This fixes test setup rather than removing or reducing a check. A complete suite rerun is required before continuing the audit.

## Regression after the clean-clone test-fixture correction

Command: `.\.venv\Scripts\python.exe -m pytest -q --ignore=jarvis`

```text
149 passed, 38 subtests passed in 73.47s (0:01:13)
```

Command from `jarvis`: `..\.venv\Scripts\python.exe -m pytest -q`

```text
36 passed, 3 subtests passed in 10.48s
```

Both exit codes were 0. The full optional-dependency-independent fake-provider test passed; no tests were skipped.

## Verifier run 2026-11-05T09:44:48.384752+00:00

Command: `python.exe verify_all.py`

- G01 PASS: Python 3.11.9; in root .venv=True; pip check exit=0; unpinned requirements=False; fresh-clone requirements install recorded=True
- G02 PASS: PyTorch 2.15.0+cpu; CPU tensor operation succeeded
- G03 PASS: root={'passed': 149, 'subtests': 38, 'skipped': 0, 'failed': 0, 'errors': 0}, nested={'passed': 36, 'subtests': 3, 'skipped': 0, 'failed': 0, 'errors': 0}, baseline=119; exit codes root=0, nested=0
- G04 PASS: {"elapsed_seconds": 0.3237829999998212, "final_loss": 0.00155819917563349, "initial_loss": 2.811540365219116, "loss_ratio": 0.0005542154738056029, "parameter_count": 26496, "steps": 120}
- G05 PASS: .                                                                        [100%]
1 passed in 5.33s
- G06 PASS: ...                                                                      [100%]
3 passed in 2.78s
- G07 PASS: ..                                                                       [100%]
2 passed in 15.26s
- G08 PASS: ..                                                                       [100%]
2 passed in 2.45s
- G09 PASS: ...                                                                      [100%]
3 passed in 2.72s
- G10 PASS: ...                                                                      [100%]
3 passed in 2.55s

..                                                                       [100%]
2 passed in 2.78s
- G11 PASS: latest run 20261105T085821579985Z: train loss 6.004657->5.730613; validation loss 6.000447->5.458208
- G12 PASS: loss plot, samples, and checkpoint are non-empty
- G13 PASS: .......                                                                  [100%]
7 passed in 3.11s
- G14 PASS: .                                                                        [100%]
1 passed, 6 deselected in 3.10s
- G15 PASS: 100+ held-out questions and documented overlap check
- G16 FAIL: real tutor report records at least one topic below its unchanged threshold
- G17 PASS: dataset source, license, and provenance fields are required
- G18 PASS: both canonical cloud notebooks parse and have only the documented REPO_URL placeholder
- G19 PASS: no credential values found in tracked text; environment files are not tracked
- G20 PASS: found 10 numbered guide sections; 10 are required
- G21 PASS: fresh-clone setup exits install/guide/tests=0/0/0; fresh verifier passes=21, fails=1, G16 is the only non-meta gate failure=True
- G22 PASS: all required records exist

### Captured test command output

```text
................................................ [ 32%]
........................................................................ [ 80%]
.............................                              [100%]
149 passed, 38 subtests passed in 33.45s

--- nested scaffold tests ---
....................................                                  [100%]
36 passed, 3 subtests passed in 5.80s
```
