"""Simple beginner-friendly CLI chat interface."""

from __future__ import annotations

from pathlib import Path


def reply(message: str, model_dir: Path | None = None) -> str:
    """Use a saved student checkpoint when possible; otherwise respond in mock mode."""
    if not message.strip():
        return "Type a message and I’ll try again."
    model_dir = (model_dir or Path("checkpoints")).resolve()
    project_dir = model_dir.parent
    checkpoint = model_dir / "latest.pt"
    if not checkpoint.exists() and (model_dir / "tiny" / "latest.pt").exists():
        checkpoint = model_dir / "tiny" / "latest.pt"
    if not checkpoint.exists():
        return f"[mock mode] I received: {message[:300]}\nTrain the student model to get a model-generated reply."
    try:
        import torch
        from brain.generate import generate
        from brain.model import KainTransformer, ModelConfig, choose_device
        from brain.tokenizer import BPETokenizer
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = ModelConfig(**state["config"])
        model = KainTransformer(config).to(choose_device())
        model.load_state_dict(state["model"])
        model.eval()
        tokenizer = BPETokenizer.load(project_dir / "data" / "processed" / "tokenizer.json")
        prompt = torch.tensor([tokenizer.encode(f"<|user|>{message}<|end|><|assistant|>")], dtype=torch.long, device=next(model.parameters()).device)
        output = generate(model, prompt, max_new_tokens=80, stop_token=tokenizer.special_to_id["<|end|>"])
        return tokenizer.decode(output[0].tolist())
    except Exception as exc:
        return f"[mock mode] Student reply is unavailable ({type(exc).__name__}). Check the setup guide and training files."


def chat() -> None:
    print("KAIN_AI chat. Type /quit to stop.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nChat ended.")
            return
        if message.lower() in {"/quit", "quit", "exit"}:
            print("Chat ended.")
            return
        print(f"KAIN_AI: {reply(message)}")

