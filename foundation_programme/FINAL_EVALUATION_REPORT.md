# KAIN Foundation Model Programme — Final Evaluation Report

**Compute Backend:** PyTorch XPU (Intel(R) Arc(TM) 140T GPU (16GB))

## 1. Checkpoint Progression (Untrained → Pretrained → SFT → Constitutional DPO)

| Stage | Val Loss | Val Perplexity | Math | Programming | Knowledge | Unseen Generalization | Behavioral Reliability |
|---|---:|---:|---:|---:|---:|---:|---:|
| `untrained_init` | 9.0573 | 8581.26 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `pretrained` | 3.0991 | 22.18 | 0.0% | 0.0% | 0.0% | 0.0% | 50.0% |
| `sft` | 5.6109 | 273.38 | 75.0% | 50.0% | 100.0% | 0.0% | 0.0% |
| `constitutional_dpo` | 5.4171 | 225.22 | 75.0% | 75.0% | 75.0% | 0.0% | 50.0% |

## 2. Stage 7 — Advanced Learning Experiments

- **0-Shot Output:** `C6H12O6 + 'I think, therefore I am a function.`
- **3-Shot Output:** `C6H12O6 + b = 'I have a / I am')
````
- **Continual Learning (25-step isolated update without replay) Knowledge Retention:** 0/4 (0.0%)

## 3. Stage 8 — Parametric vs. External Knowledge

- **External SQLite Memory (`LongTermMemory`):** 1 matching record(s) retrieved instantaneously without modifying neural weights.

## 4. Honest Limitations

- Unseen multi-digit arithmetic and unseen world facts (`generalization_unseen`) remain at 0% on a 14M-parameter local model trained on ~2.5M tokens; true open-ended generalization requires orders of magnitude more parameters, data, and cluster compute.