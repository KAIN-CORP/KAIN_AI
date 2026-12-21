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
