"""One bounded pass. Train only the last transformer block. Save the best candidate separately."""
import hashlib
import math
import os
from pathlib import Path
import random
import time
import torch
from torch.nn.utils.rnn import pad_sequence
from network import BrainConfig, BrainNetwork


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(folder: Path, device="cuda", limit=540, batch=16, stop=None):
    start = time.monotonic()
    torch.manual_seed(33)
    source = folder / "input.pt"
    identity = digest(source)
    data = torch.load(source, weights_only=True, map_location="cpu")
    model = BrainNetwork(BrainConfig.from_dict(data["config"]))
    model.load_state_dict(data["model"])
    model.to(device).requires_grad_(False).eval()
    depth = data.get("depth", 1)
    if not 1 <= depth <= len(model.blocks):
        raise ValueError("Invalid trainable depth")
    block = (model.blocks[-1] if depth == 1 else model.blocks[-depth:]).requires_grad_(True)
    opt = torch.optim.AdamW(block.parameters(), lr=data.get("lr",0.0001), betas=(0.9, 0.95), weight_decay=0.1)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rows = data["train"]
    random.Random(19).shuffle(rows)
    print("parameters",model.num_parameters(),"trainable",sum(p.numel() for p in block.parameters()),flush=True)

    def forward(records):
        xs, ys = [], []
        for ids, cut in records:
            xs.append(torch.tensor(ids[:-1]))
            ys.append(torch.tensor([-100]*(cut-1)+ids[cut:]))
        x = pad_sequence(xs, batch_first=True).to(device)
        y = pad_sequence(ys, batch_first=True, padding_value=-100).to(device)
        with torch.autocast(device, enabled=amp):
            logits, loss = model(x, y)
        return loss, logits.detach(), y

    @torch.no_grad()
    def evaluate():
        total = correct = tokens = exact = 0
        for i in range(0,len(data["val"]),batch):
            loss, logits, y = forward(data["val"][i:i+batch])
            mask = y != -100
            hits = logits.argmax(-1) == y
            total += loss.item()*int(mask.sum())
            correct += int((hits & mask).sum())
            exact += int((hits | ~mask).all(1).sum())
            tokens += int(mask.sum())
        return dict(loss=total/tokens, accuracy=correct/tokens, exact=exact, count=len(data["val"]))

    resume = folder / "resume.pt"
    candidate = folder / "candidate.pt"
    pos = tokens = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Input changed. Refusing incompatible resume.")
        block.load_state_dict(state["block"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        pos, tokens, best, log = (state[k] for k in ("pos","tokens","best","log"))
    else:
        baseline = evaluate()
        best = baseline["loss"]
        log = [dict(pos=0, **baseline)]
    print("resume",pos,"baseline",log[0],flush=True)
    while pos < len(rows) and time.monotonic()-start < limit:
        if stop and stop():
            print("Safety stop. Keeping the last saved checkpoint.",flush=True)
            break
        end = min(pos+batch,len(rows))
        opt.zero_grad(set_to_none=True)
        loss, _, y = forward(rows[pos:end])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(block.parameters(),1.0)
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale:
            continue
        pos = end
        tokens += int((y != -100).sum())
        if pos % (batch*16) == 0 or pos == len(rows) or time.monotonic()-start >= limit-5:
            result = evaluate()
            log.append(dict(pos=pos,tokens=tokens,**result))
            print(log[-1],flush=True)
            if result["loss"] < best:
                best = result["loss"]
                save(dict(base=data["base"],depth=depth,block=block.state_dict(),metrics=log[-1],baseline=log[0]),candidate)
            save(dict(identity=identity,block=block.state_dict(),optimizer=opt.state_dict(),
                      scaler=scaler.state_dict(),pos=pos,tokens=tokens,best=best,log=log),resume)
            if time.monotonic()-start >= limit-5:
                break
    print("seconds",round(time.monotonic()-start,2),"best",best,"records",pos,"of",len(rows),flush=True)
    for path in (candidate,resume):
        if path.exists():
            print(path.name,digest(path),flush=True)


if __name__ == "__main__":
    run(Path(__file__).parent)
