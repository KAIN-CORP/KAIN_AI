# KAIN Standalone Mobile Model

- **Android (PyTorch Android / Lite)**: Add `org.pytorch:pytorch_android_lite` in Gradle and load `kain_mobile.ptl`.
- **iOS (LibTorch-Lite)**: Add `LibTorch-Lite` pod and load `kain_mobile.ptl`.
- **Full TorchScript**: `kain_mobile_ts.pt` works with standard LibTorch.
- **Tokenizer**: `tokenizer_vocab.json` holds the BPE merges.
