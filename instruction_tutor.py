"""Bounded local instruction tutor, round 3 onward. CC0 examples from kain_lesson_pack."""
import json
import time
import torch
from continue_instruction import ROOT, build, examples, running, DynamicTokenizer, EOS_ID
from compare_instruction_rounds import held_out, score
from kain_gpu_lesson import BrainConfig, BrainNetwork, digest, run, save

DATA=ROOT/"data"
BASE=ROOT/"kain_100m_checkpoint.pt"
NAMES=["first","last","reverse","repeat","python_print","larger","expression","reading"]


def fresh(tok, seen, seed, sizes):
    groups={key:[] for key in NAMES}
    # Preserve round 3's exact seed stream for replay. Later rounds need more
    # than the original 32 x 31 distinct reading pairs.
    for i,(q,a) in enumerate(examples(seed,40000,expanded=seed not in (95120,140813))):
        key=NAMES[i%8]
        if len(groups[key])>=sizes[key]:
            continue
        ids=tuple(tok.encode(f"User: {q}\nKAIN: "))
        if ids in seen:
            continue
        seen.add(ids)
        groups[key].append((list(ids),tok.encode(a)+[EOS_ID]))
        if all(len(groups[k])==sizes[k] for k in NAMES):
            return groups
    raise RuntimeError("Unique practice material exhausted. Refusing duplicates.")


def apply(model,patch):
    n=patch.get("depth",1)
    target=model.blocks[-1] if n==1 else model.blocks[-n:]
    target.load_state_dict(patch["block"],strict=True)


def write_report(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    tmp.replace(path)


def tutor():
    torch.set_num_threads(6)
    deadline=time.monotonic()+7200
    base_hash=digest(BASE)
    ck=torch.load(BASE,map_location="cpu",weights_only=True)
    tok=DynamicTokenizer.from_state(ck["tokenizer"])
    model=BrainNetwork(BrainConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    seen={tuple(tok.encode(f"User: {q}\nKAIN: ")) for seed,n in
          [(731,2048),(174,192),(91731,300),(89721,300)] for q,_ in examples(seed,n)}
    seen.update(tuple(ids[:cut]) for ids,cut in build(tok))
    seen.update(tuple(q) for rows in held_out(tok).values() for q,_ in rows)
    val=torch.load(DATA/"local_instruction/input.pt",map_location="cpu",weights_only=True)["val"]
    parent=DATA/"instruction_round2"
    initial=json.loads((parent/"comparison.json").read_text())
    expected=initial["candidate_hash"]
    weak={k for k,v in initial["round2"]["topics"].items() if v["exact"]<v["questions"]*.2}
    streak=stalled=0
    best=initial["round2"]["correct"]/initial["round2"]["total"]
    for number in range(3,9):
        if time.monotonic()>=deadline or not running(ROOT):
            return
        folder=DATA/f"instruction_round{number}"
        folder.mkdir(exist_ok=True)
        path=folder/"input.pt"
        report=folder/"tutor.json"
        sizes={k:480 if k in weak else 192 for k in NAMES}
        # Numeric pairs have a much smaller unique prompt pool than word triples.
        for key in ("larger","expression"):
            sizes[key]=min(sizes[key],320)
        practice=fresh(tok,seen,95117+number,sizes)
        parent_file=parent/"candidate.pt"
        if digest(parent_file)!=expected:
            raise RuntimeError("Parent checksum mismatch")
        patch=torch.load(parent_file,map_location="cpu",weights_only=True)
        if patch["base"]!=base_hash:
            raise RuntimeError("Base model changed")
        apply(model,patch)
        if not path.exists() and not report.exists():
            rows=[(q+a,len(q)) for group in practice.values() for q,a in group]
            save(dict(config=ck["model_config"],model=model.state_dict(),base=base_hash,
                      train=rows,val=val,parent=expected,depth=3,lr=0.00006),path)
        if not report.exists():
            data=torch.load(path,map_location="cpu",weights_only=True)
            if data["parent"]!=expected or data["train"]!=[(q+a,len(q)) for group in practice.values() for q,a in group]:
                raise RuntimeError("Training plan changed")
            del data
            print("Round",number,"training",sizes,flush=True)
            run(folder,"cpu",limit=max(0,deadline-time.monotonic()),batch=16,stop=lambda:not running(ROOT))
            if not running(ROOT) or not (folder/"resume.pt").exists():
                return
            state=torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
            if state["pos"]!=sum(sizes.values()):
                return
            del state
        quiz=fresh(tok,seen,140810+number,dict.fromkeys(NAMES,24))
        if report.exists():
            result=json.loads(report.read_text())
        else:
            candidate=folder/"candidate.pt"
            if candidate.exists():
                apply(model,torch.load(candidate,map_location="cpu",weights_only=True))
            metrics={key:score(model,rows) for key,rows in quiz.items()}
            result=dict(round=number,topics=metrics,score=sum(v["exact"] for v in metrics.values())/192,
                        candidate_hash=digest(candidate) if candidate.exists() else None,
                        parent_hash=expected,practice=sizes)
            write_report(report,result)
        print("Round",number,"exact",result["score"],flush=True)
        if result["parent_hash"]!=expected:
            raise RuntimeError("Round chain mismatch")
        if result["candidate_hash"]:
            parent,expected=folder,result["candidate_hash"]
        weak={k for k,v in result["topics"].items() if v["exact"]<.90*v["questions"]}
        streak=0 if weak else streak+1
        stalled=stalled+1 if result["score"]<=best else 0
        best=max(best,result["score"])
        if streak>=2 or stalled>=3 or number==8:
            final=fresh(tok,seen,201171+number,dict.fromkeys(NAMES,32))
            apply(model,torch.load(parent/"candidate.pt",map_location="cpu",weights_only=True))
            scores={key:score(model,rows) for key,rows in final.items()}
            overall=sum(v["exact"] for v in scores.values())/256
            write_report(folder/"exam.json",dict(topics=scores,overall=overall,streak=streak,
                       met=streak>=2 and overall>=.90,candidate_hash=expected))
            print("Final exam",overall,flush=True)
            return


if __name__=="__main__":
    tutor()
