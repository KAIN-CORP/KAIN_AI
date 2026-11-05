# Decisions

## Project root

- **Decision:** Treat `D:\KAIN CORP\KAIN_AI` as the one canonical KAIN_AI/Jarvis repository and put all new code, reports, and instructions here.
- **Reason:** The user clarified that KAIN_AI is Jarvis and instructed not to create a `jarvis` subfolder. A nested scaffold already exists from earlier work; its tests are run separately so its imports do not shadow the root project's `memory.py`.
- **Rejected alternative:** Continue building inside the nested `jarvis` directory. That would preserve two competing projects and caused root test import collisions.
- **Preservation note:** The existing nested scaffold and its environment have not been moved or deleted. The root project is canonical for this work.

## Python environment

- **Decision:** Use Python 3.11.9 and create `.venv` at the repository root; install CPU-only PyTorch there.
- **Reason:** The existing `venv` has a broken XPU DLL, and the machine has no CUDA GPU. A clean CPU wheel was verified.
- **Rejected alternative:** Reuse or modify the existing `venv`; that would retain the broken XPU installation.

## Git baseline

- **Decision:** Create commit `94f03af6` using a repository-local one-off author identity (`KAIN_AI Maintainer <kain-ai@localhost>`).
- **Reason:** Git had no author identity configured. No global Git identity was changed.
- **Rejected alternative:** Set a global identity or omit the required baseline commit.

## Generated files

- **Decision:** Ignore virtual environments, Python caches, secrets, training data, and generated model weights in Git while keeping the local files on disk.
- **Reason:** They are environment-specific, potentially large, or private; they are reproducible or should remain local.
- **Rejected alternative:** Commit the 36,000+ file virtual environment and local checkpoints.

## Data pipeline validation

- **Decision:** Validate the root project's existing explicit whole-file manifest and streaming reader rather than introducing a second binary token-data pipeline alongside the dynamic-tokenizer trainer.
- **Reason:** `train.py` already consumes only manifest train files, and `core.feed_files` streams them in bounded chunks. Tests now verify split disjointness and streamed-text ordering.
- **Rejected alternative:** Add `train.bin`/`val.bin` files that the active trainer would not consume. This would create redundant data paths without strengthening the actual training run.
