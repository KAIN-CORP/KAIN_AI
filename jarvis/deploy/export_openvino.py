"""Export a trained KAIN Transformer checkpoint to OpenVINO IR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def export(checkpoint_path: Path, output_dir: Path) -> Path:
    try:
        import torch
        from brain.model import KainTransformer, ModelConfig
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"PyTorch could not load ({type(exc).__name__}).") from None
    try:
        import openvino as ov
    except ImportError as exc:
        raise RuntimeError("Install OpenVINO with `py -m pip install -r requirements-deploy.txt`.") from exc
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = KainTransformer(ModelConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval()
    class LogitsOnly(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, tokens):
            return self.inner(tokens)[0]

    export_model = LogitsOnly(model).eval()
    example = torch.ones((1, min(8, model.config.block_size)), dtype=torch.long)
    converted = ov.convert_model(export_model, example_input=example, input=[(1, -1)])
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "kain_transformer.xml"
    ov.save_model(converted, target)
    (output_dir / "model_config.json").write_text(
        json.dumps({"block_size": model.config.block_size, "vocab_size": model.config.vocab_size}, indent=2),
        encoding="utf-8",
    )
    return target


def run_openvino(model_xml: Path, tokenizer_path: Path, prompt: str, max_new_tokens: int = 80) -> str:
    """Run greedy token generation on OpenVINO CPU using a saved student tokenizer."""
    try:
        import openvino as ov
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install OpenVINO and NumPy before running deployment inference.") from exc
    from brain.tokenizer import BPETokenizer
    tokenizer = BPETokenizer.load(tokenizer_path)
    compiled = ov.Core().compile_model(model_xml, "CPU")
    config_path = model_xml.parent / "model_config.json"
    block_size = json.loads(config_path.read_text(encoding="utf-8"))["block_size"] if config_path.exists() else 256
    tokens = tokenizer.encode(f"<|user|>{prompt}<|end|><|assistant|>")
    for _ in range(max(0, min(max_new_tokens, 512))):
        context = np.asarray([tokens[-block_size:]], dtype=np.int64)
        logits = compiled([context])[compiled.output(0)][0, -1]
        next_token = int(np.argmax(logits))
        tokens.append(next_token)
        if next_token == tokenizer.special_to_id["<|end|>"]:
            break
    return tokenizer.decode(tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("deploy/openvino_model"))
    parser.add_argument("--prompt", help="Optionally run one prompt after exporting the model")
    parser.add_argument("--tokenizer", type=Path, default=Path("data/processed/tokenizer.json"))
    args = parser.parse_args()
    try:
        target = export(args.checkpoint, args.output)
        print(f"OpenVINO model saved to {target}")
        if args.prompt:
            print(run_openvino(target, args.tokenizer, args.prompt))
    except Exception as exc:
        print(f"Export could not finish ({type(exc).__name__}). Check the checkpoint and OpenVINO setup.")
        raise SystemExit(1)
