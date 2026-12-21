# KAIN desktop

1. Open PowerShell and paste these two lines. This uses your existing Windows environment and weights.

   ```powershell
   Set-Location 'D:\KAIN CORP\KAIN_AI'
   .\launch_kain_chat.bat
   ```

2. Leave Smart Chat on and select KAIN 100M. Click Skills. Enter one line at a time.

   ```text
   /suggest write an email to my friend
   /write Maya | meeting on Friday
   /code average
   /cook salad
   /speak Hello from KAIN
   /teach What is my project? | KAIN
   What is my project?
   /forget What is my project?
   ```

3. Open the WAV file in the data folder to listen. The voice uses Windows speech. If Windows PowerShell cannot load a voice, use a terminal with PowerShell 7 (pwsh) on PATH. This machine's test succeeded with pwsh. The app does not use a microphone or play audio automatically.
4. Click Open Image. Pick a PNG, JPEG, WebP or BMP under 16 megapixels. Try a centered red, green, blue or yellow circle, square or triangle on white. Other photos get dimensions and average color. The drawing detector can mistake unfamiliar objects for shapes.
5. To correct the most recent supported drawing, type e.g. `/label red circle` and approve. Training uses that example and synthetic replay. The update must predict your label and preserve both synthetic validation scores. Use `/undo` to restore the last saved version. Clear removes the selected image and chat history. Saved answers remain in data/desktop_memory.json until forgotten. They are plain text. Keep secrets out.
6. Use one window at a time. If model loading fails, choose another model. If the safety state is missing, corrupt or stopped, check KAIN's safety controls before proceeding. The desktop cannot reset the stop. Device control remains MOCK. Never treat generated code as verified.
7. Only if the two desktop weights are missing, regenerate them from this project folder. The original language checkpoint must be present. Keep the data folder when moving KAIN. Model weights are excluded from Git.

   ```powershell
   .\venv\Scripts\python.exe vision_sensory.py train --device cpu --checkpoint data/desktop_vision.pt --steps 600
   .\venv\Scripts\python.exe desktop_router.py
   ```

## Scope and measurements

Training data came from local geometric drawing generation and original intent phrases in desktop_router.py. No downloaded teacher output. The 101,875,968 language weights stayed frozen. The six-way skill classifier has 9,222 trainable parameters. It only suggests commands. Writing, Python and meal examples use limited templates. Saved answers match exact questions after case and spacing normalization. No autonomous code changes or physical actions.

The CPU run used 144 routing examples. Validation loss dropped from 1.7876 to 0.9986 at step 20, then rose to 1.5747 at step 200. The best checkpoint scored 9/12 on separate hand-written prompts. It confused a letter and dinner request with image requests and a picture question with chat. These samples are too small to establish broad accuracy.

The drawing model trained for 600 steps from random weights. Synthetic loss moved from 2.4833 to 0.1020. A separate 500-drawing batch with seed 29743 scored 464 correct shapes and 499 correct colors. These scores measure the classifier on generated inputs before the desktop image filter.

Original launcher, chat code and language checkpoint are backed up in backups/desktop_v1. The original checkpoint SHA-256 matched before and after training.
