"""Evaluate both rounds on an identical, new, balanced test after training."""
import json
import torch
from continue_instruction import ROOT, build, examples
from evaluate_kain_lesson import score
from kain_gpu_lesson import digest
from network import BrainConfig, BrainNetwork
from tokenizer import DynamicTokenizer, EOS_ID


def held_out(tok, per_topic=24):
    def encode(q):
        return tuple(tok.encode(f"User: {q}\nKAIN: "))
    seen = {encode(q) for seed,n in [(731,2048),(174,192),(91731,300),(89721,300)]
            for q,_ in examples(seed,n)}
    seen.update(tuple(ids[:cut]) for ids,cut in build(tok))
    names=["first","last","reverse","repeat","python_print","larger","expression","reading"]
    groups={name:[] for name in names}
    for i,(q,a) in enumerate(examples(383701,3000)):
        key=names[i%len(names)]
        prefix=encode(q)
        if prefix not in seen and len(groups[key])<per_topic:
            seen.add(prefix)
            groups[key].append((list(prefix),tok.encode(a)+[EOS_ID]))
    if any(len(v)!=per_topic for v in groups.values()):
        raise RuntimeError("Insufficient independent examples")
    return groups


def evaluate():
    torch.set_num_threads(6)
    folder=ROOT/"data/instruction_round2"
    resume=torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
    if resume["pos"]!=3072 or resume["identity"]!=digest(folder/"input.pt"):
        raise ValueError("Incomplete training or input changed")
    base=ROOT/"kain_100m_checkpoint.pt"
    ck=torch.load(base,map_location="cpu",weights_only=True)
    model=BrainNetwork(BrainConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    tok=DynamicTokenizer.from_state(ck["tokenizer"])
    groups=held_out(tok)
    old=json.loads((ROOT/"data/kain_instruct_corpus.json").read_text(encoding="utf-8"))
    replay=[(tok.encode("User: "+i["prompt"]+"\nKAIN: "),tok.encode(i["response"])+[EOS_ID]) for i in old[:32]]
    result={}
    for name,source in [("original",None),("round1",ROOT/"data/local_instruction"),("round2",folder)]:
        if source:
            patch=torch.load(source/"candidate.pt",map_location="cpu",weights_only=True)
            if patch["base"]!=digest(base):
                raise ValueError("Mismatched base")
            model.blocks[-1].load_state_dict(patch["block"])
        report={k:score(model,rows) for k,rows in groups.items()}
        result[name]=dict(topics=report,correct=sum(v["exact"] for v in report.values()),
                          total=sum(v["questions"] for v in report.values()),retention=score(model,replay))
        print(name,{k:v["exact"] for k,v in report.items()},result[name]["correct"],result[name]["retention"],flush=True)
    result["candidate_hash"]=digest(folder/"candidate.pt")
    (folder/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    evaluate()
