# KAIN AI — Customer Setup & Chat Guide

Welcome! Follow these simple steps to set up **KAIN AI** on your computer and start chatting with your model right away.

---

## 1. What Your Computer Needs (System Requirements)
- **Operating System:** Windows 10 / 11 (recommended for `.bat` launchers), macOS, or Linux
- **Python:** **Python 3.10, 3.11, or 3.12** (Download from https://www.python.org/downloads/ — on Windows, check **"Add Python to PATH"** during install)
- **RAM:** At least **8 GB RAM** (16 GB recommended for the 100M+ model)
- **Disk Space:** ~3 GB free (for Python packages + model file)
- **GPU (Optional):** Works on **CPU**, **NVIDIA CUDA GPU**, or **Intel Arc XPU**

---

## 2. Step-by-Step Installation

### Easy Way (Windows One-Click Setup)
1. Download or clone this repository into a folder (for example `D:\KAIN_AI`).
2. Double-click **`setup_customer.bat`**.
   - It automatically creates a local `venv` environment and installs all required libraries from `requirements.txt`.

### Manual Way (Windows / Mac / Linux Terminal)
Open your terminal inside the `KAIN_AI` folder and run:

```bash
python -m venv venv
```

Activate it:
- **Windows (PowerShell/CMD):** `venv\Scripts\activate`
- **Mac / Linux:** `source venv/bin/activate`

Install all required packages:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional — only if using an Intel Arc GPU on Windows, install PyTorch XPU from Intel's official wheel index.)*

---

## 3. Add the KAIN Model File (`.pt` Checkpoint)
Because GitHub does not store files larger than 100 MB directly in git history, the trained model file (`kain_100m_checkpoint.pt`) is provided separately by **KAIN CORP**.

- **Option A — You received `kain_100m_checkpoint.pt`:**
  Copy `kain_100m_checkpoint.pt` directly into the main `KAIN_AI\` folder (next to `kain_chat_window.py`).

- **Option B — You want to train a fresh model yourself:**
  Run:
  ```bash
  python build_universal_qa_corpus.py
  python kain_instruct_trainer.py --model 5.5m --epochs 20 --corpus data/kain_universal_qa_corpus.json
  ```
  *(Use `--model 100m` if you have a GPU, or `--model 5.5m` for fast CPU training.)*

---

## 4. How to Chat with KAIN

### Option 1: Desktop Chat Window (Recommended)
- **Windows:** Double-click **`launch_kain_chat.bat`**
- **Any OS (with `venv` activated):**
  ```bash
  python kain_chat_window.py
  ```

### Option 2: Web Chat Dashboard (Browser)
1. With `venv` activated, run:
   ```bash
   python model_testing.py
   ```
2. Open your browser and go to: **`http://localhost:8090`**

---

## 5. Chat Features & Tips
- **Smart Chat (Math + Memory) Checkbox (ON by default):**
  - Remembers your recent conversation so you can ask follow-up questions.
  - Solves math, percentages (`What is 15% of 400?`), and square roots (`sqrt(256)`) accurately.
  - Uses KAIN's verified knowledge + `101.88M` neural model together.
- **Pure Neural Weights Mode:** Uncheck **Smart Chat (Math + Memory)** at the top right if you want to test raw output straight from KAIN's neural network weights alone.
- **Teach KAIN Live in Chat:** Type `/teach your question | the answer` and press Enter to teach KAIN something new on the spot!
- **Clear Conversation:** Click **Clear** to start a fresh conversation.

---

## 6. Troubleshooting
- **`python` not found:** Reinstall Python from https://www.python.org/downloads/ and make sure **"Add python.exe to PATH"** is checked.
- **Missing `kain_100m_checkpoint.pt` error:** Copy your `.pt` checkpoint file into the main `KAIN_AI\` folder, or switch the dropdown at the top right of `kain_chat_window.py` to `KAIN 5.5M (Instant Instruct)` if you trained the 5.5M model.
- **Port 8090 already in use:** Close any already-running `model_testing.py` window before starting a new one.
