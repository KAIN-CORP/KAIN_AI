# Independent fresh-clone audit

- Commit tested: `f0465028e0f0dcf80edc83e06de72152809dcaa2`.
- Clone: `.fresh_clone_audit/clone2`.
- Python 3.11.9 and clean project-local `.venv` created.
- Requirements install exit code: 0.
- CPU PyTorch 2.15.0 tensor check: passed.
- TRAIN_GUIDE.md five-minute short test exit code: 0; checkpoint written; validation loss 6.0004 to 5.4582.
- Ten-pass training guide command exit code: 0; 49 optimizer steps; training loss 6.004657 to 1.297904; validation loss 6.000447 to 1.724988; checkpoint, loss chart, training log, and 20 samples written.
- Guide tutor command exit code: 0; held-out score 50/100; status NOT_MET.
- Full root tests: 149 passed, 38 subtests passed, zero skipped, exit code 0.
- Retained nested tests: 36 passed, 3 subtests passed, zero skipped, exit code 0.
- Fresh-clone `verify_all.py` latest result: exit code 1, with 21 PASS and only G16 FAIL. G16 is NOT_MET after the configured rounds; exact result is in `FRESH_CLONE_AUDIT.json` and `.fresh_clone_audit/clone2/VERIFY_RESULT.json`.

An earlier fresh clone exposed an optional-package assumption in a fake-provider test; that fixture was fixed without changing its assertions. The corrected commit above was used for this final clean-clone run.
