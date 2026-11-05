# KAIN_AI / Jarvis — final build report

## Delivered

The staged build contains the from-scratch tokenizer and Transformer, resumable training utilities, separated data-teacher and Engineer AI flows, bounded experiment logging, memory and approved tools, safety-first mock device drivers, simulation, optional senses, driver approval, CLI/dashboard, cloud notebook starters, deployment helper, setup guide, and project documentation.

The Engineer AI addition is configured in `configs/teacher.yaml`. It observes reports and experiment history, diagnoses training/data issues, proposes a bounded learning-rate change, records an experiment, compares a fixed validation file and fixed exam, and promotes only an improvement. Failed learning-rate trials are not repeated. Error answers can be grouped and turned into correction lessons for later rounds.

## Verification

- `py -m compileall -q .`: passed.
- Both cloud notebook files parse as valid JSON.
- `py -m unittest discover -s tests -v`: 36 tests ran; 35 passed and the CPU overfit proof was skipped because installed PyTorch fails to load its Intel `c10_xpu.dll` with `PermissionError`.
- `py main.py demo`: completed in mock mode with no API key, GPU, camera, microphone, or real device.
- `py teaching_by_ai.py --rounds 1 --max-hours 0.1 --max-api-calls 10 --mode both --dry-run`: completed without a key and wrote a mock round report.
- `py -m pytest -q` could not run because pytest is not installed in the current global Python. It is listed in `requirements.txt` for project setup.
- `py main.py train --steps 1` reports the PyTorch DLL failure cleanly. No loss-decreasing training proof has been verified on this computer.

## Current limits and setup still needed

- A working PyTorch install is needed before local model training, validation, SFT, and the 10M CPU overfit test can run. No model weights have been trained in this session.
- Colab/Kaggle runs need the user’s Git repository URL and prepared data in the notebook paths. The workspace has no configured Git remote. The notebooks persist/resume checkpoints in Drive or Kaggle notebook outputs.
- Real teacher use needs a running Ollama model, or a configured hosted provider. Hosted Engineer use needs the URL, model, API key in `.env`, provider terms reviewed, and an accurate cost per 1,000 tokens in config. Hosted teacher output training stays disabled until explicitly allowed after license review.
- Physical device use needs a reviewed device-specific implementation and hardware. Bluetooth, USB/serial, GPIO, MQTT, CAN, and screen-control adapters are mock/fail-closed stubs. The example smart bulb HTTP adapter requires a configured HTTPS service. The hardware E-stop input is not connected.
- Speech, image processing, Chroma, Kociemba, dashboard, and OpenVINO integrations need their optional packages. They are not required for the mock demo.
- The collected-source manifest records dataset-level licenses and source links. TinyStories is machine-generated and is treated as synthetic; teacher-generated material is capped with the synthetic share at 50% by word-token count.

## First commands

From PowerShell:

```powershell
cd "D:\KAIN CORP\KAIN_AI\jarvis"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py main.py demo
```

After installing a working PyTorch runtime and putting licensed `.txt` data in `data\raw`, prepare data with `py training\prepare_data.py --input data\raw --output data\processed --vocab-size 8192`, then try `py main.py train --steps 20`. For the key-free teacher preview, run `py teaching_by_ai.py --rounds 1 --max-hours 1 --max-api-calls 20 --mode both --dry-run`.

## File tree
- `bodies\__init__.py`
- `bodies\base_body.py`
- `bodies\cooking_robot\body.yaml`
- `bodies\cooking_robot\driver.py`
- `bodies\cooking_robot\skills.py`
- `bodies\cube_solver\__init__.py`
- `bodies\cube_solver\simulation.py`
- `bodies\cube_solver\solver.py`
- `bodies\humanoid\body.yaml`
- `bodies\humanoid\driver.py`
- `bodies\humanoid\skills.py`
- `brain\__init__.py`
- `brain\agents.py`
- `brain\brain_loop.py`
- `brain\generate.py`
- `brain\model.py`
- `brain\planner.py`
- `brain\skill_selector.py`
- `brain\tokenizer.py`
- `cloud\colab_train.ipynb`
- `cloud\kaggle_train.ipynb`
- `common\__init__.py`
- `common\config.py`
- `configs\model_100m.yaml`
- `configs\model_10m.yaml`
- `configs\model_1b.yaml`
- `configs\personality.md`
- `configs\system.yaml`
- `configs\teacher.yaml`
- `configs\training.yaml`
- `connectors\__init__.py`
- `connectors\base_connector.py`
- `connectors\bluetooth.py`
- `connectors\can_bus.py`
- `connectors\gpio.py`
- `connectors\mqtt.py`
- `connectors\screen_control.py`
- `connectors\usb_serial.py`
- `connectors\wifi_http.py`
- `control\__init__.py`
- `control\controller.py`
- `control\motion_planner.py`
- `deploy\export_openvino.py`
- `device_registry\__init__.py`
- `device_registry\discovery.py`
- `device_registry\driver.py`
- `device_registry\registry.py`
- `docs\architecture.md`
- `docs\compute_plan.md`
- `docs\safety_model.md`
- `driver_generator\__init__.py`
- `driver_generator\approve.py`
- `driver_generator\read_manual.py`
- `driver_generator\test_driver.py`
- `driver_generator\write_driver.py`
- `drivers\robot_arm.yaml`
- `drivers\smart_bulb.yaml`
- `drivers\tv.yaml`
- `experiments\exp_1\result.json`
- `experiments\exp_1\training.yaml`
- `experiments\exp_2\result.json`
- `experiments\exp_2\training.yaml`
- `experiments\exp_3\result.json`
- `experiments\exp_3\training.yaml`
- `experiments\exp_4\result.json`
- `experiments\exp_4\training.yaml`
- `experiments\exp_5\result.json`
- `experiments\exp_5\training.yaml`
- `experiments\log.jsonl`
- `interface\__init__.py`
- `interface\app.py`
- `interface\dashboard.py`
- `main.py`
- `memory\__init__.py`
- `memory\long_term.py`
- `memory\short_term.py`
- `memory\user_facts.json`
- `README.md`
- `reports\baseline.json`
- `reports\engineer_round_1.md`
- `reports\round_1.json`
- `requirements-dashboard.txt`
- `requirements-deploy.txt`
- `requirements-dev.txt`
- `requirements-memory.txt`
- `requirements-senses.txt`
- `requirements-simulation.txt`
- `requirements.txt`
- `safety\__init__.py`
- `safety\audit_log.py`
- `safety\confirm.py`
- `safety\hardware_estop.py`
- `safety\kill_switch.py`
- `safety\limits.yaml`
- `safety\permissions.py`
- `senses\__init__.py`
- `senses\listen.py`
- `senses\speak.py`
- `senses\state_reader.py`
- `senses\vision.py`
- `SETUP_GUIDE.md`
- `simulation\__init__.py`
- `simulation\sim_env.py`
- `simulation\train_in_sim.py`
- `skills\skill_library.json`
- `teacher\__init__.py`
- `teacher\collect_material.py`
- `teacher\correction_writer.py`
- `teacher\curriculum.py`
- `teacher\engineer.py`
- `teacher\examiner.py`
- `teacher\lesson_writer.py`
- `teacher\mix_real_data.py`
- `teacher\practice_maker.py`
- `teacher\quality_filter.py`
- `teacher\teacher_client.py`
- `teacher\tool_use_data.py`
- `teacher\topics.txt`
- `teacher\weakness_finder.py`
- `teaching_by_ai.py`
- `tests\test_brain.py`
- `tests\test_data_prep.py`
- `tests\test_devices.py`
- `tests\test_overfit.py`
- `tests\test_safety.py`
- `tests\test_senses_drivers.py`
- `tests\test_stage1_configs.py`
- `tests\test_teacher.py`
- `tests\test_tools_memory.py`
- `tools\__init__.py`
- `tools\code_runner.py`
- `tools\email_calendar.py`
- `tools\files.py`
- `tools\tool_registry.py`
- `tools\web_search.py`
- `training\__init__.py`
- `training\evaluate.py`
- `training\finetune.py`
- `training\plan_run.py`
- `training\prepare_data.py`
- `training\train.py`

- `docs\final_report.md`
- `data\raw\.gitkeep`, `data\processed\.gitkeep`, `data\lessons\.gitkeep`, `checkpoints\.gitkeep`, `reports\.gitkeep`
