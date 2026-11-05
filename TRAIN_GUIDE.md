# KAIN_AI training guide

Use the commands in PowerShell, opened in the KAIN_AI folder. Do not type an API key into a command.

## 1. What this does

KAIN_AI builds a small Transformer with new, random weights and trains it on text written for this project. The offline teacher creates short lessons, then the model is tested with questions that were not used for training. The measured model currently scores below its topic mastery target, so this is a small research prototype, not a general assistant.

## 2. One-time setup

1. Install Python 3.11 and create the project environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Create the small, project-written dataset and its license/provenance manifest:

   ```powershell
   .\.venv\Scripts\python.exe -m training.build_demo_corpus
   .\.venv\Scripts\python.exe dataset_manifest.py verify --manifest data/demo_corpus/manifest.json
   ```

3. The corpus files are saved under `data/demo_corpus/`. Each manifest record contains its source path, license, and provenance.

## 3. Run the five-minute short test

1. Run this one-pass CPU training command:

   ```powershell
   .\.venv\Scripts\python.exe train.py --manifest data/demo_corpus/manifest.json --preset tiny --checkpoint checkpoints/short_test.pt --passes 1 --epochs-per-chunk 1 --chunk-chars 20000 --vocab-size 2048 --bootstrap-mb 0.01 --save-every 0 --prompt "Arithmetic practice" --sample-count 2 --sample-seed 20261105
   ```

2. Success means you see `checkpoint saved`, a validation-loss line, and `Training evidence saved`. The model and sample text can look wrong; the short test checks that the training code runs.

3. Check that the checkpoint was created:

   ```powershell
   Get-Item checkpoints/short_test.pt
   ```

## 4. Run the full small CPU training

1. Run 10 passes on the CPU:

   ```powershell
   .\.venv\Scripts\python.exe train.py --manifest data/demo_corpus/manifest.json --preset tiny --checkpoint checkpoints/demo_train.pt --passes 10 --epochs-per-chunk 1 --chunk-chars 20000 --vocab-size 2048 --bootstrap-mb 0.01 --save-every 0 --prompt "Arithmetic practice" --sample-count 20 --sample-seed 20261105
   ```

2. The training log is `reports/train_log.csv`. The loss chart is `loss.png`. Twenty raw samples are in `samples.md`. The checkpoint is `checkpoints/demo_train.pt`.

3. The last measured run on this laptop trained 49 optimizer steps. Train loss fell from 6.0047 to 1.2979 and validation loss fell from 6.0004 to 1.7250. It ran at about 8,212 tokens per second. These numbers describe that run only; a new run can differ.

## 5. Run free on Colab or Kaggle

### Colab

1. Put this project in a Git repository that you can access from Colab. Do not upload `.env`, private keys, or checkpoint files.
2. Open `cloud/colab_train.ipynb` in Google Colab.
3. In **Runtime → Change runtime type**, select a free GPU if one is offered. Free GPU access is not guaranteed.
4. In the first code cell, replace the empty `REPO_URL` value with your repository clone address. Keep the quotation marks.
5. Run the cells from top to bottom. Approve the Google Drive connection when asked.
6. At the end of each training pass, the notebook copies the checkpoint and logs to `My Drive/KAIN_AI/checkpoints/`.
7. If Colab disconnects, open the notebook again, run from the top, and connect the same Drive. The notebook finds the newest saved `.pt` checkpoint and resumes.

### Kaggle

1. Open a new Kaggle Notebook and import `cloud/kaggle_train.ipynb`.
2. In **Settings → Accelerator**, select a free GPU if one is offered.
3. In the first code cell, replace the empty `REPO_URL` value with your repository clone address.
4. Run the cells from top to bottom.
5. Before closing the session, click **Save Version** and include notebook output.
6. For the next session, add the saved output as an Input dataset. The notebook looks for the newest `.pt` checkpoint under `/kaggle/input/` and resumes it.

7. Both notebooks save after every completed training pass, which is more frequent than ten minutes on this small corpus. If a pass is interrupted, the latest completed-pass checkpoint remains available.

## 6. Resume after a stop

1. Run the same training command again with the same `--checkpoint` path. The trainer loads that checkpoint automatically:

   ```powershell
   .\.venv\Scripts\python.exe train.py --manifest data/demo_corpus/manifest.json --preset tiny --checkpoint checkpoints/demo_train.pt --passes 1 --epochs-per-chunk 1 --chunk-chars 20000 --vocab-size 2048 --bootstrap-mb 0.01 --save-every 0 --prompt "Arithmetic practice" --sample-count 2 --sample-seed 20261105
   ```

2. The training-file reader saves at the end of each pass. It does not save a mid-file cursor, so an interrupted pass starts again from the beginning of that pass.

## 7. Check whether it learned

1. Read `tutor_report.md` and `EVAL_REPORT.md`.
2. A topic counts as mastered only when it scores at least its curriculum threshold on two fresh quizzes. The final exam must have at least 100 questions and score at least 90% overall.
3. The latest real model experiment scored 50/100 (50%). Color recall scored 0/50 and arithmetic recall scored 50/50. Its overall status is `NOT_MET`; the model is not perfect or broadly capable.
4. An example of a passing result **(illustration only, not a measured KAIN_AI result)** is every topic marked `MASTERED` at 0.90 or higher and a 90/100 final exam. A bad result is any topic marked `NOT_MASTERED` or a final exam below 90/100.

## 8. If a topic is still not mastered

1. Open `tutor/curriculum.yaml` in Notepad.
2. Find the topic. For example, the current line is:

   ```yaml
   lessons_per_round: 32
   ```

3. You can change `32` to `48` to add more generated practice material per round. Keep `mastery_threshold: 0.90` unchanged.
4. You can also split a large topic into two smaller entries, each with a distinct `name` and a short `answer`.
5. Save the file and run the tutor again:

   ```powershell
   .\.venv\Scripts\python.exe -m tutor.teaching_by_ai --mode teach --root reports/tutor_run_next
   ```

6. Read the new result in `reports/tutor_run_next/tutor_report.md`.

## 9. Four-week plan

1. **Week 1:** Install Python, create the environment, run the short test, and read the measured reports.
2. **Week 2:** Run the 10-pass CPU training command. Keep the CSV, checkpoint, and samples.
3. **Week 3:** Try one free Colab or Kaggle session. Save and reattach its checkpoint.
4. **Week 4:** Run the tutor, inspect weak topics, and add narrower CC0 lessons. Do not expect a general assistant or physical-device control in one month.

## 10. Troubleshooting

| Message | Meaning | Fix |
|---|---|---|
| `c10_xpu.dll` or PyTorch import error | A broken Intel accelerator build is being used. | Use the commands above with the project `.venv` and CPU wheel. Do not use the old `venv`. |
| `No module named torch` | Packages were installed into another Python environment. | Run the commands with `.\.venv\Scripts\python.exe`. |
| `manifest source is missing` | The corpus or manifest was moved. | Run `python -m training.build_demo_corpus` again from the KAIN_AI folder. |
| `missing license metadata` | The manifest was made by an older version or edited. | Rebuild it using `training.build_demo_corpus.py`, or specify the real license and provenance when building a custom manifest. |
| `[MOCK] ... no real device or sensor was opened` | This safety message is expected. | No fix is needed; live hardware is disabled. |
| `NOT_MET` or `NOT_MASTERED` | The measured score did not reach the fixed threshold before the round limit. | Follow Section 8 to add practice or narrow the topic, then train and test again. |
| Colab/Kaggle disconnected | The free session ended. | Reopen the notebook and attach the saved Drive or Kaggle output checkpoint. |
