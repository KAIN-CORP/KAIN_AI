# Compute roadmap

These targets and costs are planning assumptions from the project brief, not current provider quotes. Free notebook access has changing quotas, so confirm availability in the service before starting a long run.

| Phase | Goal | Compute assumption |
|---|---|---|
| 1 | 10M-class model on TinyStories | Free GPU notebook, subject to session limits |
| 2 | 100M model, roughly 2B tokens | Under $50 target |
| 3 | Tool-use training | Small additional cost |
| 4 | About 1B parameters, roughly 20B tokens | Roughly $500–$3,000 |
| 5 | 7B+ model | Roughly $50k–$500k+, with a team |

## Laptop

Use CPU for small proofs. The configuration prefers CUDA, then XPU, then CPU. In this workspace the system PyTorch install currently fails to load its `c10_xpu.dll`, so real model training has not been verified here. Install the project requirements in its own virtual environment and rerun `py -m pytest` after resolving that local runtime issue.

## Free cloud notebooks

The Colab and Kaggle notebooks clone a Git repository URL that you provide. This workspace currently has no Git remote, so publish or connect a repository and set `REPO_URL` in the notebook before running. Put prepared `train.bin` and `val.bin` files in the location noted by the notebook. Use the same checkpoint folder to resume; training writes checkpoints every ten minutes and when a run completes.

## Planning formula

`training/plan_run.py` estimates hours as tokens divided by measured tokens per second and 3,600. Supply the hourly cost yourself; the default is zero. Treat the estimate as a rough capacity plan because sequence length, batch size, model, and notebook limits change throughput.

