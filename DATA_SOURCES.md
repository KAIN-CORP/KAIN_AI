# Data sources, licenses, and provenance

KAIN_AI uses no downloaded corpus in the verified CPU demo. All model-training
and tutor examples described below are written by this project.

| Dataset | Source and provenance | License | Use |
|---|---|---|---|
| Demo language-model corpus (`data/demo_corpus/`) | Generated deterministically by `training/build_demo_corpus.py`; separate numeric index ranges are reserved for train, validation, and test. The manifest records per-file SHA-256, license, and provenance. | CC0-1.0, project-authored | Small CPU language-model training and held-out validation/test. |
| Tutor lessons (`data/tutor/training.jsonl`) | Generated offline by `MockTeacher` in `tutor/teaching_by_ai.py`; each JSON record stores question, answer, license, and provenance. | CC0-1.0, project-authored | Narrow color and arithmetic recall lessons only. |

The existing `starter_books/` and `validation/` files are not used by the
verified run because their original licenses and provenance were not established
in this audit. No hosted teacher output is used for training. Every generated
file is local; the demo makes no network requests.
