# KAIN_AI architecture

## Layers

- `brain/` contains a tokenizer and a decoder-only Transformer implemented in this project. The model starts with random weights and learns only from training code and data supplied to it.
- `teacher/` writes optional lessons and evaluates results. `data_teacher` and `engineer` are separate roles. The data teacher is local Ollama by default; Engineer AI uses a separately configured provider.
- `training/` tokenizes text, trains with AdamW, gradient accumulation, warm-up and cosine decay, checkpoints, and evaluates saved models.
- `memory/`, `tools/`, and `brain/agents.py` support bounded memory and explicitly registered functions.
- `safety/` runs before tools and connector actions. Device profiles declare which actions and numeric ranges exist.
- `connectors/`, `drivers/`, `control/`, and `simulation/` define mock-first device I/O and simulation.
- `senses/` provides optional local speech and image adapters.

## Device flow

The planner can only propose a step. A registered tool or device driver validates the action and arguments, and the safety gate checks the stop flag, permission level, confirmation, rate limit, and workspace. A connector defaults to dry-run. Unknown and high-risk categories require a human approval token and physical-presence indication. Generated profiles remain outside the active driver directory until a person uses the approval script.

## Compute

Training selects CUDA, then Intel XPU, then CPU when the installed PyTorch build exposes those backends. OpenVINO export is an optional separate step for Intel CPU inference. A cloud notebook needs an accessible Git repository and prepared data; it saves progress in its selected persistent location.

