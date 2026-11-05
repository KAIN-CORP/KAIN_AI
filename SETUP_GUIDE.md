# KAIN_AI setup guide for Windows

Follow these steps in order. Keep every command inside the KAIN_AI folder.

## 1. Check Python

1. Open the KAIN_AI folder in File Explorer.
2. Click the address bar, type `powershell`, and press Enter.
3. Copy and run:

   ```powershell
   py -3.11 --version
   ```

4. It should print Python 3.11. If it says Python is not installed, install Python 3.11 from python.org and select **Add Python to PATH** in the installer.

## 2. Create the project environment

1. In the same PowerShell window, run:

   ```powershell
   py -3.11 -m venv .venv
   ```

2. Install the CPU-only PyTorch build inside that environment:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   ```

3. Install the other pinned project packages:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Check PyTorch:

   ```powershell
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.rand(2,2))"
   ```

   It should print a version containing `+cpu` and a 2-by-2 tensor.

## 3. Run the checks

1. Run the root tests:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q --ignore=jarvis
   ```

2. Run the preserved legacy subfolder tests separately:

   ```powershell
   Set-Location jarvis
   ..\.venv\Scripts\python.exe -m pytest -q
   Set-Location ..
   ```

3. The current recorded result is 149 root tests and 36 legacy tests passing. The project can change, so use the numbers printed on your computer as the current result.

## 4. Safety

1. Camera, microphone, speaker, desktop click, and desktop paste commands print `[MOCK]` and do not open or control real devices.
2. The emergency stop is a software simulation. It cannot stop physical hardware.
3. Do not connect KAIN_AI to a robot or other physical device.

## 5. Start the small model

Follow the numbered steps in `TRAIN_GUIDE.md`. The short test uses a tiny model and a project-written CC0 dataset. Training is on the CPU and does not need an API key.
