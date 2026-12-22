# KAIN AI (KAIN CORP)

**KAIN AI** is a custom local neural assistant built by **Kavinitin M** under **KAIN CORP**, powered by KAIN's own `BrainNetwork` (`network.py`) and `DynamicTokenizer` (`tokenizer.py`) — scaled to **101.88M parameters** (`kain_100m_checkpoint.pt`) with **Smart Chat** (multi-turn memory, exact math solver, verified knowledge lookup, and live `/teach` learning).

---

## Quick Start for Customers

1. **Read the full step-by-step guide:** [CUSTOMER_SETUP_GUIDE.md](CUSTOMER_SETUP_GUIDE.md)
2. **One-click Windows setup:** Double-click `setup_customer.bat` (creates `venv` and installs all needs from `requirements.txt`).
3. **Add your KAIN model file:** Place `kain_100m_checkpoint.pt` (provided by KAIN CORP) inside the `KAIN_AI` folder.
   *(No checkpoint file? See Option B in [CUSTOMER_SETUP_GUIDE.md](CUSTOMER_SETUP_GUIDE.md) to train one locally.)*
4. **Start chatting:**
   - **Desktop Chat Window:** Double-click `launch_kain_chat.bat` (or run `python kain_chat_window.py`)
   - **Web Chat Dashboard:** Run `python model_testing.py` and open `http://localhost:8090`

---

## What's Inside
- `kain_chat_window.py` & `launch_kain_chat.bat` — Native desktop chat window with **Smart Chat (Math + Memory)** and **Pure Neural Weights** toggle
- `kain_chat_assistant.py` — Multi-turn conversation memory, safe exact math solver, and local knowledge retrieval
- `model_testing.py` — Web chat & testing dashboard on `http://localhost:8090`
- `network.py`, `tokenizer.py`, `core.py` — KAIN's own neural network and dynamic BPE tokenizer
- `scale_model_100m.py`, `train_super_cycle.py`, `kain_instruct_trainer.py` — Training and Teach-Test-Reteach scripts
- `exports/colab_bundle/` — Ready-to-run Google Colab T4 GPU training bundle


## Documentation

- [Customer setup](CUSTOMER_SETUP_GUIDE.md)
- [Desktop guide](README_KAIN_DESKTOP.md)
- [Training guide](TRAIN_GUIDE.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)

Model checkpoints are not included in this repository. See the setup guide for model options. Keep local credentials and training data out of commits.
