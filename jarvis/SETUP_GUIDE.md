# Windows setup guide

## Install the project

1. Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/).
2. During installation, select **Add Python to PATH**.
3. Open the `jarvis` folder in File Explorer.
4. Click the address bar, type `powershell`, and press Enter.
5. In the PowerShell window, copy and run:

   ```powershell
   py --version
   ```

   You should see Python 3.10 or a newer version. If Windows says it cannot find Python, rerun the installer and enable **Add Python to PATH**.

6. Create a private environment and install the project dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   py -m pip install -r requirements.txt
   ```

   If script activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` in that same PowerShell window, then activate again.

7. Run the project checks:

   ```powershell
   py -m unittest discover -s tests -v
   ```

8. Run the no-hardware demo:

   ```powershell
   py main.py demo
   ```

   The demo uses mock devices and local sample text. It does not need an account, API key, microphone, camera, or GPU.

9. To prepare text for training, put one or more `.txt` files you are allowed to use in `data\raw`, then run:

   ```powershell
   py training\prepare_data.py --input data\raw --output data\processed --vocab-size 8192
   ```

10. Run a short from-scratch CPU proof:

   ```powershell
   py main.py train --steps 20
   ```

   On a CPU, KAIN_AI uses a small model for the laptop proof and saves it under `checkpoints\tiny`. If training reports that PyTorch cannot load a DLL, use the cloud notebooks after setting up a repository and GPU session.

11. Try the no-key teacher preview:

   ```powershell
   py teaching_by_ai.py --rounds 1 --max-hours 1 --max-api-calls 20 --mode both --dry-run
   ```

   Real teaching is disabled until you review the teacher license and set `allow_training_on_outputs: true` in `configs\teacher.yaml`.

## Safety of credentials

For a hosted Engineer AI provider, copy `.env.example` to `.env` and enter its URL, key, and model in the Engineer fields. The data teacher defaults to local Ollama; if you use a hosted open-weight teacher, set its separate fields and first check its license. Training on its outputs remains disabled until you set `allow_training_on_outputs: true` in `configs/teacher.yaml`. Never share `.env` or paste a real key into a chat or screenshot.

## Optional features

- Dashboard: `py -m pip install -r requirements-dashboard.txt`, then `py main.py dashboard`.
- Speech and image loading: `py -m pip install -r requirements-senses.txt`.
- Intel OpenVINO export: `py -m pip install -r requirements-deploy.txt`, then run `py deploy/export_openvino.py` after creating a checkpoint.
- Chroma semantic memory: `py -m pip install -r requirements-memory.txt` (SQLite search works without this).
- Full Kociemba cube solver: `py -m pip install -r requirements-simulation.txt` (known simulation scrambles also have a local inverse-move fallback).

## Free cloud training

The Colab and Kaggle notebooks need a Git repository URL and prepared `train.bin` and `val.bin` files. This folder has no configured Git remote yet. Set `REPO_URL` in the notebook after connecting your repository. Cloud sessions have their own changing time and storage limits; save the notebook outputs or Drive checkpoints as described in each notebook.

