# Running cy-villages on Kaggle

Kaggle gives about 30 free GPU-hours a week (T4 or P100), 12 hours per session. Claude pushes and polls jobs with the Kaggle API.

One-time setup by the account owner:
1. Kaggle account, phone-verified (needed for GPU and internet in notebooks).
2. Settings > API > Create New Token. Put the username and key into the Claude environment as `KAGGLE_USERNAME` and `KAGGLE_KEY` (environment variables, never in chat or in the repo).
3. Allow the host `www.kaggle.com` in the environment's network settings.

Per job (Claude):
```
sed -i "s/KAGGLE_USERNAME/$KAGGLE_USERNAME/" kaggle/kernel-metadata.json   # local copy only, don't commit
kaggle kernels push -p kaggle/
kaggle kernels status $KAGGLE_USERNAME/cy-villages-gpu
kaggle kernels output $KAGGLE_USERNAME/cy-villages-gpu -p out/
```
Edit `JOB` in `run_kaggle.py` to choose what runs. Outputs (CSV logs, JSON summaries, checkpoints) land in `/kaggle/working` and come back with `kernels output`.
