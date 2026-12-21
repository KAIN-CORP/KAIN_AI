# KAIN AI — Simple User & Training Guide

Welcome! You don't need any coding experience to use or train KAIN. Everything is set up so you can run simple commands or click buttons in the dashboard.

---

## 1. What Each Part of KAIN Does (In Simple Words)

- **Brain (`core.py`, `network.py`, `tokenizer.py`):** Your own local AI brain (`87.7M` parameters) running on your Intel Arc GPU (`xpu`). You can change the model size in one config setting (`tiny`, `small`, `base` / `100m`, `large`, `xl`) if you ever move to a bigger GPU.
- **Save-Game System (`KAIN_STATE/`):**
  - [PROGRESS.md](file:///d:/KAIN%20CORP/KAIN_AI/KAIN_STATE/PROGRESS.md) tracks every phase (`passed` / `in progress` / `failed`).
  - [DECISIONS.md](file:///d:/KAIN%20CORP/KAIN_AI/KAIN_STATE/DECISIONS.md) remembers your choices so you are never asked twice.
  - `latest_checkpoint.json` points to the newest saved brain so training automatically resumes without repeating finished work.
- **Teacher Loop (`ai_teacher.py`):** Uses a free AI teacher via OpenRouter (key stored in `.env`) to create Q&A lessons, test KAIN, reteach mistakes, and skip already-completed topics if restarted.
- **Ears & Voice (`voice_interface.py`, `audio_sensory.py`):** Listens for the wake word **"KAIN"** and speaks answers aloud offline using Windows voice (`pyttsx3`).
- **Eyes (`eyes_interface.py`, `vision_sensory.py`):** Captures your screen or webcam and reads text from images using Tesseract OCR.
- **Hands (`hands_controller.py`, `workspaces.py`, `system_commands.py`, `desktop_actions.py`):** Controls the built-in browser, terminal (strict safe command list), workspace files, and device/driver info. Risky actions require your confirmation.
- **Long-Term Memory (`long_term_memory.py`, `memory.py`):** Remembers facts, preferences, and summaries across restarts in `KAIN_STATE/kain_memory.db`.
- **"Train" Mode (`training_loop.py`, `world_learner.py`):** Browses a topic, summarizes it, quizzes KAIN, and keeps only lessons that pass the quiz.
- **Safe Self-Improvement (`self_improvement.py`):** Tests any new skill in a safe copy first, shows before/after results, applies changes **only after you click Approve**, and lets you **Rollback** anytime.
- **Golden Holographic Sphere (`overlay_app.py`, `overlay_ui/ai-overlay.html`):** Floating golden orb that pulses while KAIN is listening or speaking.
- **Safety (`safety_guard.py`, `safety/hardware_estop.py`):** Includes a persistent Kill Switch, permission levels (`READ_ONLY`, `STANDARD`, `ADMIN`), and an action log (`KAIN_STATE/action_log.jsonl`).

---

## 2. Everyday Commands (Copy & Paste in PowerShell)

First, open PowerShell in `d:\KAIN CORP\KAIN_AI`:

```powershell
cd "d:\KAIN CORP\KAIN_AI"
```

### Start the Web Testing Dashboard (Port 8090)
```powershell
.\venv\Scripts\python.exe model_testing.py
```
Then open **http://localhost:8090** in your browser.

### Start the Golden Sphere Desktop Overlay
```powershell
.\venv\Scripts\python.exe overlay_app.py
```

### Train KAIN on Your Master Corpus (Auto-Resumes from `latest`)
```powershell
.\venv\Scripts\python.exe kain_instruct_trainer.py --model 100m --epochs 25 --batch-size 16 --max-seq-len 320 --corpus data/kain_master_corpus.json
```

### Run the AI Teacher Loop (Auto-Resumes Completed Topics)
*(Make sure your OpenRouter key is in `.env`)*
```powershell
.\venv\Scripts\python.exe ai_teacher.py --model 100m --pairs 20 --epochs 12
```

### Run Tests Anytime
```powershell
.\venv\Scripts\python.exe benchmark_tester.py --tier 100m --tests 40 --suite core
.\venv\Scripts\python.exe -m pytest test_phase1_streaming.py test_phases_5_6_10.py test_phases_7_8.py -q
```

---

## 3. How to Resume in Any New Chat
Just paste this line:
> `continue KAIN: read KAIN_STATE/PROGRESS.md and DECISIONS.md, check the latest checkpoint, tell me where we stopped, then resume.`
