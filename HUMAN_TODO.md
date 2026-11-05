# Human actions needed

These steps need your account login or a decision that only you can make. The local CPU work does not depend on them.

1. **Cloud training (optional):** Sign in to your Google Colab or Kaggle account when you are ready to try a free GPU. Free GPU time is not guaranteed. Follow the numbered Colab/Kaggle clicks in `TRAIN_GUIDE.md`.
2. **Repository URL (needed for the notebook clone cell):** In GitHub, create a private repository for KAIN_AI and copy its HTTPS clone address. In PowerShell, run `git remote add origin YOUR_PRIVATE_REPOSITORY_URL`, then `git push -u origin main`. In the notebook's first cell, paste that same address into `REPO_URL`. Do not put an API key in the URL or notebook.
3. **Teacher API (optional):** Before entering any key, review the provider's terms and the project's teacher-output setting. Keep the key only in the root `.env` file. Do not paste it into chat or screenshots.
4. **Physical devices:** Do not connect or activate hardware until a device-specific driver, permission level, and physical emergency stop have been reviewed and tested. Existing hardware controls are mock or fail-closed.
