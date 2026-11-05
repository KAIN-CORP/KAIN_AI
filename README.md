# KAIN_AI

KAIN_AI is the project's from-scratch Transformer experiment. KAIN_AI and Jarvis refer to this same project; the active work is in this repository root.

## Current measured results

- A random-initialized 861,824-parameter Transformer trained on the CPU for 49 optimizer steps.
- Train loss fell from 6.0047 to 1.2979. Validation loss fell from 6.0004 to 1.7250. Measured throughput was about 8,212 tokens/second.
- The latest real tutor experiment scored 50/100 on a held-out 100-question exam. Color recall was 0/50 and arithmetic recall was 50/50. Its status is `NOT_MET`.
- These results show a working small training path. They do not show general assistant ability or mastery of the curriculum.

## Set up on Windows

1. Follow [SETUP_GUIDE.md](SETUP_GUIDE.md).
2. Run the short test and then the training steps in [TRAIN_GUIDE.md](TRAIN_GUIDE.md).
3. The base install uses Python 3.11, CPU-only PyTorch, and pinned packages. No API key is required for local training or the offline mock teacher.

## Run a small training job

```powershell
.\.venv\Scripts\python.exe -m training.build_demo_corpus
.\.venv\Scripts\python.exe train.py --manifest data/demo_corpus/manifest.json --preset tiny --checkpoint checkpoints/demo_train.pt --passes 10 --epochs-per-chunk 1 --chunk-chars 20000 --vocab-size 2048 --bootstrap-mb 0.01 --save-every 0 --prompt "Arithmetic practice" --sample-count 20 --sample-seed 20261105
```

The generated corpus and manifest are under `data/demo_corpus/`. Training outputs include `reports/train_log.csv`, `loss.png`, `samples.md`, and a checkpoint under `checkpoints/`. Both generated data and checkpoints are ignored by Git.

## Run the tutor

```powershell
.\.venv\Scripts\python.exe -m tutor.teaching_by_ai --mode teach --root reports/tutor_run_next
```

This runs the offline teacher against the actual from-scratch Transformer, creates new practice questions, scores answers with code, and writes the results in the selected folder. It uses bounded rounds and logs quiz and final-exam scores. The test-only `LearnableMockStudent` checks the loop mechanics; it is not a language model and its perfect test scores are not model results.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q --ignore=jarvis
Set-Location jarvis
..\.venv\Scripts\python.exe -m pytest -q
Set-Location ..
```

The nested legacy tests are run separately because that older scaffold has imports that conflict with root module names. To run the evidence gates, use:

```powershell
.\.venv\Scripts\python.exe verify_all.py
```

A non-zero exit means a gate is unmet. Read `VERIFY_RESULT.json` and `VERIFICATION_LOG.md` for the measured results.

## Free cloud notebooks

`cloud/colab_train.ipynb` and `cloud/kaggle_train.ipynb` clone the repository, look for the newest checkpoint, train in short passes, and save after each completed pass. Put the repository clone address in the first notebook cell's `REPO_URL` setting. Free GPU time is not guaranteed. See the cloud sections of [TRAIN_GUIDE.md](TRAIN_GUIDE.md).

## Safety status

**Live peripheral access is MOCK-only.** Camera, microphone, speaker, desktop click, and desktop paste entry points stop before opening hardware or changing a window. They print `[MOCK]`. The emergency stop is a simulation, not a physical safety circuit. Do not connect this project to a robot or actuator.

## Known limits

- This is a small next-token language model with limited training. It is not a capable general assistant.
- The hosted teacher, broad tool/agent system, physical device connectors, and robot drivers are not implemented in the active root project.
- Real tutor attempts remain below the 90% mastery target. See `reports/tutor_attempts.md`, `tutor_report.md`, and `EVAL_REPORT.md`.
- Existing `starter_books/` files are not used in the verified run because their original licenses and provenance were not established. `DATA_SOURCES.md` lists the self-generated CC0 data that is used.
- The text trainer streams files through its current text pipeline. It does not yet use the requested token memmap files, and a mid-file stream cursor is not stored in checkpoints.
- A month is enough to build and measure a narrow CPU prototype and try free cloud sessions. It is not enough to train a broadly capable assistant from scratch on a laptop.
