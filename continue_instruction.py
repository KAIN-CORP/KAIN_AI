"""Further local KAIN training. Fresh CC0 prompts, isolated weights and scored retention."""
import json
from pathlib import Path
import torch
from kain_gpu_lesson import digest, run, save
from kain_lesson_pack import ROOT, examples
from desktop_router import running
from tokenizer import DynamicTokenizer, EOS_ID


def build(tok, count=3072):
    def encode(q):
        return tuple(tok.encode(f"User: {q}\nKAIN: "))
    seen = {encode(q) for seed,n in [(731,2048),(174,192),(91731,300),(89721,300)]
            for q,_ in examples(seed,n)}
    rows = []
    for q,a in examples(66115,count*2):
        prefix = encode(q)
        if prefix in seen:
            continue
        seen.add(prefix)
        rows.append((list(prefix)+tok.encode(a)+[EOS_ID],len(prefix)))
        if len(rows)==count:
            return rows
    raise ValueError("Insufficient fresh examples")


def train_round():
    torch.set_num_threads(6)
    first = ROOT/"data/local_instruction"
    folder = ROOT/"data/instruction_round2"
    folder.mkdir(exist_ok=True)
    if not running(ROOT):
        raise SystemExit("Safety stop")
    patch_path = first/"candidate.pt"
    report = json.loads((first/"comparison.json").read_text(encoding="utf-8"))
    if digest(patch_path)!=report["candidate_hash"]:
        raise ValueError("Candidate checksum mismatch")
    path=folder/"input.pt"
    if not path.exists():
        patch = torch.load(patch_path,map_location="cpu",weights_only=True)
        base = ROOT/"kain_100m_checkpoint.pt"
        if digest(base)!=patch["base"]:
            raise ValueError("Base changed")
        ck=torch.load(base,map_location="cpu",weights_only=True)
        tok=DynamicTokenizer.from_state(ck["tokenizer"])
        weights=ck["model"]
        for key,value in patch["block"].items():
            weights[f"blocks.{ck['model_config']['n_layers']-1}.{key}"]=value
        val=torch.load(first/"input.pt",map_location="cpu",weights_only=True)["val"]
        rows=build(tok)
        save(dict(config=ck["model_config"],model=weights,base=patch["base"],
                  train=rows,val=val,parent=report["candidate_hash"]),path)
        del ck,weights
    run(folder,"cpu",limit=1800,batch=16,stop=lambda: not running(ROOT))


if __name__=="__main__":
    train_round()
