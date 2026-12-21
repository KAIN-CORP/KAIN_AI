# KAIN AI — User Decisions Log

These choices were made by the user (Kavinitin M / KAIN CORP) and must be respected across all sessions without asking again:

1. **Pure Local Architecture & Tokenizer:** Keep KAIN's own PyTorch Transformer (`network.py`, `core.py`) and `DynamicTokenizer` (`tokenizer.py`). Never replace with external pre-trained weights.
2. **Model Size & Scaling:** Make model size a single config setting (`MODEL_TIER` / `BrainConfig`) so a larger GPU scales it up with zero code changes. Currently running `100m` (`87.7M` parameters) on Intel Arc 140T GPU (16GB) via `PyTorch XPU`.
3. **Hardware Priority:** Auto-detect fastest backend in order: `PyTorch XPU` -> `OpenVINO` -> `CUDA` -> `CPU`.
4. **Web Dashboard:** Named `model_testing.py` (never `perplexity_app`) running on port `8090`.
5. **AI Teacher:** Use free OpenRouter model (`nvidia/nemotron-3.5-super-vl:free`) configured via `.env` (`OPENROUTER_API_KEY`).
6. **Checkpoints & Resume:** Save checkpoints periodically plus a `latest` pointer (`KAIN_STATE/latest_checkpoint.json`), and make training/teacher scripts auto-resume without redoing finished work.
7. **Safety & Self-Improvement:** Self-changes happen ONLY after the user clicks **Approve**, with rollback always available. Risky PC/file/terminal actions require confirmation and are logged.
8. **Communication:** User has never coded — explain everything in simple, everyday words and write every file completely.
