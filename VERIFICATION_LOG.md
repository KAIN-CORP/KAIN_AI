# Verification log

Commands and results observed in this workspace. No credentials or API keys are recorded here.

## Baseline checks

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
- An isolated root test required normal local Windows loopback because the sandbox blocked Python's asyncio self-pipe; elevated isolated rerun passed in 2.79s.
- Baseline commit: `94f03af6` (`baseline`).
