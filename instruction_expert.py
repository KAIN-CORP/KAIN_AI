"""Opt-in KAIN instruction weights. Never modify the active model."""
from pathlib import Path
import copy
import json
import torch
from desktop_router import running
from kain_gpu_lesson import digest
from tokenizer import EOS_ID


def load_expert(model, root: Path):
    folder = root / "data/local_instruction"
    path = folder / "candidate.pt"
    report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    if digest(path) != report["candidate_hash"]:
        raise ValueError("Candidate checksum failed")
    patch = torch.load(path, weights_only=True, map_location="cpu")
    if patch["base"] != digest(root / "kain_100m_checkpoint.pt"):
        raise ValueError("Base model has changed")
    if not patch["metrics"]["loss"] < patch["baseline"]["loss"]:
        raise ValueError("Validation did not improve")
    # Share frozen modules, isolate the final layer and module registry.
    expert = copy.copy(model)
    expert._modules = model._modules.copy()
    last = copy.deepcopy(model.blocks[-1])
    last.load_state_dict(patch["block"], strict=True)
    expert.blocks = torch.nn.ModuleList([*model.blocks[:-1], last])
    return expert


@torch.inference_mode()
def answer(expert, tok, question: str, root: Path) -> str:
    ids = tok.encode(f"User: {question}\nKAIN: ")
    if len(ids) + 32 > expert.config.block_size:
        return "Please shorten the question."
    x = torch.tensor([ids], device=expert.tok_emb.weight.device)
    output = []
    cache = None
    for _ in range(32):
        if not running(root):
            return "Safety stop."
        logits, cache = expert.forward_cached(x, cache)
        x = logits[:, -1].argmax(-1, keepdim=True)
        token = int(x.item())
        if token == EOS_ID:
            return tok.decode(output).strip() or "No answer generated."
        output.append(token)
    return "No complete answer generated."
