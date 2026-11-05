# Final report (audit in progress)

This is a working report for the independent-clone audit. It will be replaced by the measured final gate table after the clean-clone verifier has run. No completion claim is made here.

## Current measured model results

- Real CPU training: 49 optimizer steps; training loss 6.004657 to 1.297904; validation loss 6.000447 to 1.724988; throughput 8,211.65 tokens/second.
- Real tutor attempt: 50/100 on the held-out exam (color 0/50, arithmetic 50/50); both topics remained below mastery after their round limits; question overlap was zero.
- Tests most recently recorded: root 149 passed with 38 subtests; retained nested scaffold 36 passed with 3 subtests; neither suite skipped tests.

## Remaining audit work

The fresh-clone setup and verifier run, final machine-readable results, and final gate table are still pending. Known scope gaps include the absent NumPy memmap data pipeline, no mid-file data cursor restore, and mastery NOT_MET. See `HUMAN_TODO.md` and `TRAIN_GUIDE.md` for human-run account and month-plan steps.
