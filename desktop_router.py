"""Train a local skill classifier on frozen KAIN features. Original synthetic examples, CC0."""
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
LABELS = ["write", "code", "cook", "image", "voice", "chat"]
LESSONS = [
    "write an email|draft a thank you note|compose a letter|write a message|help with an email|draft an apology",
    "write python code|code a function|program in python|give me a script|python example|show code",
    "cook a meal|make a recipe|how to cook rice|make breakfast|recipe for oats|prepare lunch",
    "recognize an image|look at a photo|identify a shape|describe this picture|inspect my drawing|check the image",
    "read aloud|speak to me|use your voice|say this out loud|create audio|make a voice recording",
    "hello|what is the moon|how are you|who invented chess|tell me a joke|what is two plus two",
]
VALIDATION = [
    "draft a short email|write a friendly note",
    "python code for lists|program a calculator",
    "how can I cook pasta|suggest a recipe",
    "describe my photo|identify this image",
    "speak this sentence|read the message aloud",
    "good morning|what is gravity",
]


def running(root: Path) -> bool:
    try:
        state = json.loads((root / "KAIN_STATE/safety_state.json").read_text(encoding="utf-8"))
        return isinstance(state, dict) and state.get("kill_switch_active") is False
    except (OSError, ValueError):
        return False


@torch.no_grad()
def features(model, tokenizer, prompt: str) -> torch.Tensor:
    ids = tokenizer.encode(prompt.lower())[:96]
    if not ids:
        raise ValueError("Empty input")
    x = torch.tensor([ids], device=model.tok_emb.weight.device)
    hidden, _ = model._trunk(x, None, False)
    return torch.cat([F.normalize(t.mean(dim=1)) for t in (model.tok_emb(x), hidden)], dim=1).cpu()


def suggest(model, tokenizer, prompt: str, path: Path) -> str:
    state = torch.load(path, map_location="cpu", weights_only=True)
    scores = F.linear(features(model, tokenizer, prompt), state["weight"], state["bias"])
    return LABELS[int(scores.argmax())]


def train() -> None:
    from core import AutonomousBrain
    torch.manual_seed(63)
    torch.set_num_threads(4)
    brain = AutonomousBrain.from_checkpoint(str(ROOT / "kain_100m_checkpoint.pt"), device="cpu")
    model = brain.model.eval()
    print("Frozen parameters", model.num_parameters())

    def dataset(groups: list[str], prefixes: list[str]) -> tuple:
        rows = []
        for label, group in enumerate(groups):
            for phrase in group.split("|"):
                for prefix in prefixes:
                    if not running(ROOT):
                        raise SystemExit("Safety stop")
                    rows.append((features(model, brain.tokenizer, prefix + phrase), label))
        return torch.cat([x for x, _ in rows]), torch.tensor([y for _, y in rows])

    x, y = dataset(LESSONS, ["", "please ", "can you ", "help me "])
    v, labels = dataset(VALIDATION, [""])
    head = nn.Linear(x.size(1), len(LABELS))
    optim = torch.optim.AdamW(head.parameters(), lr=0.04)
    print("Training examples", len(y), "head parameters", sum(p.numel() for p in head.parameters()))
    dest = ROOT / "data/desktop_router.pt"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        head.load_state_dict(torch.load(dest, weights_only=True, map_location="cpu"))
    best = float("inf")
    for step in range(201):
        if step % 20 == 0:
            if not running(ROOT):
                raise SystemExit("Safety stop")
            with torch.no_grad():
                scores = head(v)
                loss = F.cross_entropy(scores, labels).item()
                correct = int((scores.argmax(1) == labels).sum())
                print(f"Step {step} validation loss {loss:.4f}, correct {correct}/{len(labels)}")
                if step and loss < best:
                    torch.save(head.state_dict(), dest.with_suffix(".tmp"))
                    dest.with_suffix(".tmp").replace(dest)
                best = min(best, loss)
        if step < 200:
            optim.zero_grad()
            F.cross_entropy(head(x), y).backward()
            optim.step()


if __name__ == "__main__":
    train()
