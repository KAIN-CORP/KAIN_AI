"""Compare the original KAIN and the saved candidate on fresh prompts and old chat tasks."""
from pathlib import Path
import json
import torch
from torch.nn.utils.rnn import pad_sequence
from kain_gpu_lesson import digest
from kain_lesson_pack import ROOT, examples
from network import BrainConfig, BrainNetwork
from tokenizer import DynamicTokenizer, EOS_ID


@torch.inference_mode()
def score(model, rows):
    # For a causal model, a greedy answer matches iff every next-token argmax
    # along the reference path matches, including the final EOS.
    correct = tokens = exact = 0
    for start in range(0,len(rows),8):
        group = rows[start:start+8]
        x = pad_sequence([torch.tensor(q+a[:-1]) for q,a in group],batch_first=True)
        pred = model(x)[0].argmax(-1)
        for i,(q,a) in enumerate(group):
            hits = pred[i,len(q)-1:len(q)-1+len(a)] == torch.tensor(a)
            correct += int(hits.sum())
            tokens += len(a)
            exact += int(hits.all())
    return {"exact":exact,"questions":len(rows),"token_accuracy":correct/tokens}


def compare(folder: Path):
    torch.set_num_threads(5)
    original = ROOT / "kain_100m_checkpoint.pt"
    patch = torch.load(folder/"candidate.pt",map_location="cpu",weights_only=True)
    if patch["base"] != digest(original):
        raise RuntimeError("Base checkpoint changed")
    ck = torch.load(original,map_location="cpu",weights_only=True)
    tok = DynamicTokenizer.from_state(ck["tokenizer"])
    model = BrainNetwork(BrainConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    def encode(q,a):
        return tok.encode(f"User: {q}\nKAIN: "),tok.encode(a)+[EOS_ID]
    seen = {tuple(encode(q,a)[0]) for seed,n in [(731,2048),(174,192)] for q,a in examples(seed,n)}
    new = []
    for q,a in examples(91731,300):
        row = encode(q,a)
        if tuple(row[0]) not in seen:
            seen.add(tuple(row[0]))
            new.append(row)
        if len(new) == 128:
            break
    assert len(new)==128
    corpus = json.loads((ROOT/"data/kain_instruct_corpus.json").read_text(encoding="utf-8"))
    replay = [encode(item["prompt"],item["response"]) for item in corpus[:32]]
    replay = [(q,a) for q,a in replay if len(q)+len(a)<=model.config.block_size]
    results = {"candidate_validation":patch["metrics"],"original_validation":patch["baseline"]}
    for label in ("original","candidate"):
        if label=="candidate":
            model.blocks[-1].load_state_dict(patch["block"])
        results[label] = {"fresh":score(model,new), "old_examples":score(model,replay)}
        print(label,results[label],flush=True)
    results["candidate_hash"]=digest(folder/"candidate.pt")
    (folder/"comparison.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__=="__main__":
    compare(ROOT/"data/local_instruction")
