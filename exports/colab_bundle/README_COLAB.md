# KAIN AI — Training in Google Colab Terminal

This folder lets you train **KAIN (87.7M parameters)** on Google Colab's free **T4 GPU** using Colab's terminal.

## Note on Local vs. Colab
- Your laptop does **not** have a Google Colab CLI installed locally, so local terminal runs train on your laptop's **Intel Arc 140T GPU (PyTorch XPU)**.
- To run on **Google Colab's cloud GPU**, follow the 4 simple steps below.

## 4 Simple Steps for Colab Terminal
1. Open [Google Colab](https://colab.research.google.com/) and upload `kain_colab_train.ipynb` (or create a new notebook).
2. Click **Runtime -> Change runtime type -> T4 GPU -> Save**.
3. Upload your `KAIN_AI` project (including `network.py`, `tokenizer.py`, `kain_instruct_trainer.py`, `kain_100m_checkpoint.pt`, `data/kain_perfect_conv_corpus.json`, and `exports/colab_bundle/colab_terminal_train.py`) into `/content/KAIN_AI`.
4. Open the **Terminal** icon in Colab (bottom-left) and run:
   ```bash
   cd /content/KAIN_AI
   python exports/colab_bundle/colab_terminal_train.py --model 100m --epochs 28 --batch-size 32 --lr 2e-4 --corpus data/kain_perfect_conv_corpus.json
   ```
5. When it finishes, download `kain_100m_checkpoint.pt` back into `D:\KAIN CORP\KAIN_AI\kain_100m_checkpoint.pt`.
