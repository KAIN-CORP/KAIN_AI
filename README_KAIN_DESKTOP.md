# KAIN Desktop Overlay & Autonomous Agent

## Step-by-Step Run Instructions

1. **Open a terminal** in `D:\KAIN CORP\KAIN_AI`.
2. **Launch the transparent KAIN Overlay**:
   ```powershell
   .\venv\Scripts\python.exe overlay_app.py
   ```
3. **Use the Overlay**:
   - The floating **golden holographic circuit sphere** appears directly over your Windows desktop (drag the top bar or sphere to move it, click `✕` to close).
   - **Speak**: Click the microphone button (`🎤`) to talk; the sphere turns **Listening**, then **Thinking**, then **Responding**.
   - **Type or Attach**: Type any question, system command, or workspace task in the input bar (or click `📎` to attach a file).
4. **Internal Workspaces (No External Apps)**:
   - Click **Workspaces** (or ask KAIN to browse a URL, run a shell command, or write code).
   - **Browser**: Embedded Playwright browser (`open_url`, `click`, `type`, `scroll`, `read_text`, screenshot).
   - **Terminal**: Sandbox shell (`workspace_sandbox/`) with command history and safety block for dangerous commands.
   - **Code Workspace**: Built-in editor & runner (`workspace/`) for writing, running, and testing Python code.
5. **System Commands**:
   - Try: `"open notepad"`, `"set volume to 50"`, `"set brightness to 70"`, `"check system status"`.
   - Run the 30-command self-test anytime:
     ```powershell
     .\venv\Scripts\python.exe selftest_system.py
     ```
6. **Training Mode (`train` / `stop training`)**:
   - Type or say **`train`** (or `train <topic>`) to start the autonomous learning loop (sphere enters **Training** state).
   - Type or say **`stop training`** to stop it cleanly.
   - Curated datasets are saved in `training/curated_dataset.jsonl` and can be exported for Google Colab GPU training via `exports/colab_bundle/`.
7. **Mouse, Keyboard, Camera & Voice Controls (Permission-Gated)**:
   - Every mouse/keyboard action, camera photo/video/face-recognition, and microphone recording/voice-recognition pops up a **Permit / Deny** banner before running.
