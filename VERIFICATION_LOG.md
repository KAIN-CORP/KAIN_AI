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
