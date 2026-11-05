# KAIN_AI / Jarvis

This project builds a small language model from scratch, then adds teaching, tools, senses, and carefully controlled device connections. The student Transformer and byte-pair tokenizer are original code in this project; weights start random and are trained from scratch.

## Honest scope

The eventual system can operate software or devices only when it has a reachable connection, such as a network API, Bluetooth, USB/serial, GPIO, MQTT, CAN, infrared/radio, or a screen it can operate. Its real ability depends on model size, training, available tools, device drivers, hardware, and permissions. It will grow in phases; a small model is not a general-purpose assistant by default.

## Your setup

The current configuration assumes Windows 11, 32 GB RAM, integrated Intel graphics, and no cloud spend. Google Colab and Kaggle are possible free training options, subject to their changing limits. Laptop training begins with tiny CPU examples. Paid services and physical devices are not required for mock modes.

## Build stages

1. Skeleton and configuration
2. Safety
3. Brain and CPU training proof
4. Cloud notebooks
5. Teacher and Engineer AI
6. Memory, tools, and agents
7. Connectors, drivers, simulation, and control loop
8. Senses
9. Driver generator with human approval
10. Deployment, interface, and demo

See `SETUP_GUIDE.md` for beginner-friendly setup steps.

## First commands

From PowerShell inside this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py main.py demo
```

Run `py main.py chat`, `py main.py devices`, or `py main.py dashboard`. Optional speech and dashboard packages are listed separately. For a no-key teacher demo, use `py teaching_by_ai.py --rounds 1 --max-hours 1 --max-api-calls 20 --mode both --dry-run`.

## Teacher and Engineer AI

The data teacher defaults to a local open-weight Ollama model. Training on hosted teacher outputs is disabled by default and requires checking the provider/model terms and explicitly setting `allow_training_on_outputs: true` in `configs/teacher.yaml`. The Engineer AI never creates training samples; it reviews reports and proposes one bounded experiment. Its provider terms should be checked before sending logs. Provider keys belong in `.env`, never in source control.

Public material is collected in small samples from TinyStories (CDLA-Sharing-1.0), FineWeb-Edu (ODC-By), English Wikipedia extracts (CC BY-SA), and CodeParrot Apps (MIT). Source and license labels are saved alongside downloaded files. TinyStories contains machine-generated stories and is counted as synthetic; generated teacher material is mixed by word-token count so the synthetic portion stays at or below 50% of the mixed set. [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories), [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [CodeParrot Apps dataset](https://huggingface.co/datasets/codeparrot/apps).

## Current limits

Real model training requires a working PyTorch runtime and prepared text data. The existing system PyTorch install in this workspace currently fails while loading `c10_xpu.dll`; the offline tests and mock demo work without it. The sample Colab/Kaggle notebooks need a repository URL and prepared data. Most hardware connector real paths are intentionally unimplemented and fail closed; only mock control is available until each device has a reviewed connector and explicit setup. Local Whisper, OpenCV, pyttsx3, Streamlit, OpenVINO, Chroma, and Kociemba support are optional packages. Install Chroma with `requirements-memory.txt` and the full cube solver with `requirements-simulation.txt`.

