# Real-model tutor experiment history

All attempts used a freshly initialized from-scratch Transformer, the offline
CC0 MockTeacher, deterministic code scoring, and separate output folders. Each
run used quiz questions outside that run's training data and a 100-question final
exam. Scores below are the observed results, not targets.

| Attempt | Change tested | Quiz / regression findings | Final exam | Result |
|---|---|---|---:|---|
| 1 | Initial prompt format, four generated lessons per round, short training cap | Both topics scored 0% on their quizzes. | 0/100 (0%) | Both topics NOT_MASTERED. |
| 2 | Matched lesson and quiz wording; 32 generated lessons and up to 16 model updates per round | Color reached two passing quizzes. Arithmetic later training caused color recall to regress. | 29/100 (29%); color 0/50, arithmetic 29/50 | Color regressed; overall NOT_MET. |
| 3 | Replayed mastered-topic lessons, tested regressions every three later rounds, and added final-exam reteaching when rounds remained | The regression test detected color recall falling below threshold. Both topic budgets were exhausted before a further final-exam reteach could run. | 50/100 (50%); color 0/50, arithmetic 50/50 | Improved by 21 percentage points over attempt 2, but both topics are NOT_MASTERED and overall is NOT_MET. |

Attempt 3 used all eight training rounds for each curriculum topic. The final
exam had zero exact question-hash overlap with the run's training examples and
quiz questions. The model did not reach the 90% threshold. The failure is
recorded honestly; no score threshold was lowered.
