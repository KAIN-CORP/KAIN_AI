# Desktop verification

Selected output from the local runs. The earlier isolated pytest folder used a hyphen in its package name, causing import errors. The rerun used a valid Python package name and a temporary folder fixture for the existing quiz test. No test was removed.

```text
.\venv\Scripts\python.exe -u desktop_router.py
Frozen parameters 101875968
Training examples 144 head parameters 9222
Step 0 validation loss 1.7876, correct 2/12
Step 20 validation loss 0.9986, correct 9/12
Step 200 validation loss 1.5747, correct 9/12

vision_sensory.train_model on CPU
INFO:kain.vision:step 1/600 | synthetic loss 2.4833
INFO:kain.vision:step 600/600 | synthetic loss 0.1020
INFO:kain.vision:synthetic validation accuracy | shape 90.8% | color 100.0%

python -m pytest -q -s --tb=short
Audio frames 41327
12 passed in 16.54s

Hidden Tk window and backend check
UI OK
Loaded KAIN 100M+ (Master) (101.88M params) on cpu
The answer is 144.
Suggested next step — /write name | topic

Fresh classifier checks and isolated drawing correction
fresh shapes/colors 464 499 of 500
Updated drawing model. Synthetic shape accuracy 90.8% to 92.5%, color 100.0% to 100.0%. Use /undo to restore.
Restored the previous drawing model.
['image', 'write', 'code', 'code', 'image', 'cook', 'chat', 'image', 'voice', 'voice', 'chat', 'chat'] 9 of 12
```

## KAIN instruction lesson, December 21, 2026

The T4 reported CUDA True. Drive was unmounted. The upload timed out and the session disappeared before training. The same job completed on CPU. The original checkpoint hash remained unchanged. The final block was trained in evaluation mode with gradients enabled and dropout off. This is one pass over original, generated CC0 examples from kain_lesson_pack.py. No sealed test files were used. The desktop model remains unchanged because old answers regressed.

Selected command output

```text
parameters 101875968 trainable 7087872
resume 0 baseline {'pos': 0, 'loss': 9.855179701869195, 'accuracy': 0.05138339920948617, 'exact': 0, 'count': 181}
{'pos': 1999, 'tokens': 11078, 'loss': 2.112129561632518, 'accuracy': 0.5968379446640316, 'exact': 8, 'count': 181}
seconds 1168.39 best 2.112129561632518 records 1999 of 1999
candidate.pt 47ca4d4cfceeda96682f49a5c606d81b5a8cf11fbb6a15dcfaa4aa9a45174d7b
resume.pt 7a9964adba0d69a4e741e6e84ee9e8ed5cf1d450ce2f99564c82732bac160a6f

.\venv\Scripts\python.exe -u evaluate_kain_lesson.py
original {'fresh': {'exact': 0, 'questions': 128, 'token_accuracy': 0.05314685314685315}, 'old_examples': {'exact': 16, 'questions': 32, 'token_accuracy': 0.9852941176470589}}
candidate {'fresh': {'exact': 16, 'questions': 128, 'token_accuracy': 0.5734265734265734}, 'old_examples': {'exact': 11, 'questions': 32, 'token_accuracy': 0.9761904761904762}}

python -m pytest -q --tb=short
14 passed in 27.89s
```

The 128 prompts use fresh inputs from the same templates. Old examples are a retention check. Exact match requires greedy token matches including EOS. The candidate is a block delta in data/local_instruction. Loading requires the original model. The 389 one-MiB parts were verified locally. No successful remote training or transfer has been established.

## Isolated instruction weights

The desktop /lesson command loads the experimental final block into a separate module registry after checking the base and candidate hashes. The test used CPU greedy decoding with a 32-token cap on 64 new prompts from seed 89721, excluding prior prompts from seeds 731, 174 and 91731. The retention check used the original 32 examples before and after. This checks isolation, not broad competence.

```text
Greedy correct 7 64
Old before {'exact': 16, 'questions': 32, 'token_accuracy': 0.9852941176470589} after {'exact': 16, 'questions': 32, 'token_accuracy': 0.9852941176470589}
15 passed in 25.77s
```

## Additional CPU training

Round two completed 3,072 new records. In a separate comparison with 24 previously unused prompts in each of eight groups, the base answered 0/192 exactly, the first candidate 11/192, and the second candidate 32/192. Older-answer retention was 16/32, 11/32 and 10/32 respectively. Neither candidate replaces the original.

Selected local output
```text
round2 {'first': 6, 'last': 6, 'reverse': 0, 'repeat': 0, 'python_print': 0, 'larger': 7, 'expression': 8, 'reading': 5} 32 {'exact': 10, 'questions': 32, 'token_accuracy': 0.976890756302521}
parameters 101875968 trainable 21263616
resume 0 baseline {'pos': 0, 'loss': 1.556250990497265, 'accuracy': 0.6709486166007905, 'exact': 12, 'count': 181}
{'pos': 1024, 'tokens': 6942, 'loss': 1.3921540604514095, 'accuracy': 0.708498023715415, 'exact': 24, 'count': 181}
18 passed in 12.66s
```

Round three onwards uses three trainable blocks and targeted fresh practice. Each quiz is generated after the corresponding training pass. Repeated validation measures progress only. The new candidates remain offline. Resume an interrupted tutor with .\venv\Scripts\python.exe -u instruction_tutor.py from this folder only after the previous process exits.

Round 3 processed 2,400 records and 16,017 answer tokens. The 192-question quiz returned 37 exact matches. The generator then exhausted its initial 32-word reading pool. Round 4 resumed with a wider vocabulary, keeping the previous round seed streams intact. Quiz difficulty can vary across vocabularies.

```text
seconds 156.84 best 1.234732287792349 records 2400 of 2400
Round 3 exact 0.19270833333333334
Round 4 training {'first': 480, 'last': 480, 'reverse': 480, 'repeat': 480, 'python_print': 480, 'larger': 320, 'expression': 320, 'reading': 480}
19 passed in 9.44s
```

## 2026-12-22 daily check
The six locally saved rounds processed 18,031 exercises and 110,315 supervised tokens including discarded attempts. Three consecutive stalled rounds ended the run. Round 3 remained the candidate. The final exam was 37/256. The separate daily check generated 100 distinct prompts and recorded raw model answers before adding Smart Chat word operations.

```text
16 {'first': [1, 13], 'last': [1, 13], 'reverse': [0, 12], 'repeat': [0, 12], 'python_print': [0, 13], 'larger': [5, 12], 'expression': [9, 12], 'reading': [0, 13]}
21 passed in 10.22s
2 passed in 0.33s
100 100 50 50
```

The last line counts prompts, unique prompts, supported word operations and correct tool outputs on a replay. Tool results do not count toward neural accuracy. Run daily_instruction.py once per India calendar day. It reuses the saved result on repeat calls and excludes earlier daily prompts on later dates.

## Round 7 on Colab T4
The CLI returned no trainer logs. A second read of the remote checkpoint confirmed completion. The remote and local SHA-256 values matched. Drive was unmounted. The previous candidate remains unchanged. Runtime duration was not measured independently.

```text
CUDA True Tesla T4
KAIN resume.pt 255203913 877c04b7d86ae84b420f608046df39d22f93bf52958158fe07e4de99e7ef28bf
KAIN {'pos': 0, 'loss': 1.2346725106946093, 'accuracy': 0.7440711462450593, 'exact': 35, 'count': 181} {'pos': 7296, 'tokens': 55720, 'loss': 1.459501970073451, 'accuracy': 0.7233201581027668, 'exact': 44, 'count': 181} 1.2346725106946093
Round 7 records 7296 answer tokens 55720 best loss 1.2346725106946093
[colab] Session terminated.
[colab] No active sessions.
21 passed in 11.89s
```

The same 100 fresh generated prompts produced 20 exact text answers in each round. The older 32 examples went from 10 to 9 correct. See data/gpu7/answers.md and data/gpu7/comparison.json. The transfer used half-precision weights, restored into a float32 model. Keep the older weights for deployment.
