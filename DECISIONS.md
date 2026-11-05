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
- **Unresolved deviation:** The user specifically required `train.bin`/`val.bin` as NumPy memmaps. The current existing trainer reads manifest-pinned text streams and no memmap adapter has been integrated. G06 currently checks its actual stream/leakage guarantees, but the stricter B2 requirement remains open and is not claimed as complete.

## Safety boundary

- **Decision:** Keep the repository’s current public live camera, microphone, speaker, click, and paste entry points blocked by `safety.mock_boundary.MOCK_ONLY`.
- **Reason:** The project rules require peripherals and device features to stay MOCK-only; the existing live implementations did not meet that requirement.
- **Rejected alternative:** Leave real I/O available behind prompts. Human confirmation alone does not satisfy MOCK-only mode or provide an emergency stop.
- **Limit:** `MockEmergencyStop` is a software simulation and cannot stop physical hardware.

## Fresh-clone verification gate

- **Decision:** G21 reads machine-readable evidence captured from an independent clone, including setup exit codes and the clone verifier's gate results. It permits the clone run's G21 result to be stale in that captured snapshot because the verifier writes its result only after all gates finish.
- **Reason:** Requiring the verifier to read its own final output before it has written that output creates a circular check. A follow-up verifier run validates the saved clone evidence, while the captured child result must have every substantive gate pass except the measured G16 mastery failure.
- **Rejected alternative:** Require the clone verifier's audit file to say it exited 0. That incorrectly makes an honestly reported G16 NOT_MET run impossible to audit.

## Optional search dependency in test suite

- **Decision:** Let the web-source-filter test install its fake `DDGS` attribute with `unittest.mock.patch(create=True)`.
- **Reason:** `ddgs` is deliberately an optional extra, while the test exercises the source allowlist using a fake provider. The fresh-clone run failed only because the test tried to patch an import that is absent when optional extras are omitted. With the test double installed, its original safe/unsafe URL assertions still run unchanged.
- **Rejected alternative:** Make the optional web-search package a mandatory install just to satisfy a fake-provider unit test.

## Tutor state location

- **Decision:** Store new teacher-loop resume state at `data/tutor/loop_state.json`.
- **Reason:** Root `tutor_state.json` is an existing, tracked Tutor App state file. The first real run collided with it; the file was restored from the committed version and the new loop now uses a separate ignored data path.
- **Rejected alternative:** Reuse the generic root state filename, which would overwrite the older app's state.
