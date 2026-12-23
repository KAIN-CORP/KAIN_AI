"""Daily CC0 exercise audit. Keep the deployment and the candidate unchanged."""
from datetime import datetime, timezone, timedelta
import json
import random
import torch
from instruction_tutor import (NAMES, ROOT, BASE, DATA, apply, build, fresh, examples,
                               held_out, digest, BrainNetwork, BrainConfig, DynamicTokenizer,
                               running, write_report)
from instruction_expert import answer


def questions(tok, day, previous):
    def prefix(q):
        return tuple(tok.encode(f"User: {q}\nKAIN: "))
    seen={prefix(q) for seed,n in [(731,2048),(174,192),(91731,300),(89721,300)]
          for q,_ in examples(seed,n)}
    seen.update(tuple(ids[:cut]) for ids,cut in build(tok))
    seen.update(tuple(q) for rows in held_out(tok).values() for q,_ in rows)
    for number in range(3,7):
        folder=DATA/f"instruction_round{number}"
        sizes=json.loads((folder/"tutor.json").read_text())["practice"]
        fresh(tok,seen,95117+number,sizes)
        fresh(tok,seen,140810+number,dict.fromkeys(NAMES,24))
    fresh(tok,seen,201177,dict.fromkeys(NAMES,32))
    gpu_pack=DATA/"gpu7/input.pt"
    if gpu_pack.exists():
        data=torch.load(gpu_pack,map_location="cpu",weights_only=True,mmap=True)
        seen.update(tuple(ids[:cut]) for ids,cut in data["train"])
    comparison=DATA/"gpu7/comparison.json"
    if comparison.exists() and day!="7180317":
        seen.update(prefix(row["prompt"]) for row in json.loads(comparison.read_text())["questions"])
    seen.update(prefix(q) for q in previous)
    seed=int(day.replace("-",""))
    rng=random.Random(seed)
    extra=rng.sample(NAMES,4)
    remaining={key:12+int(key in extra) for key in NAMES}
    result=[]
    for i,(q,a) in enumerate(examples(seed,50000,expanded=True)):
        key=NAMES[i%8]
        if not remaining[key]:
            continue
        ids=prefix(q)
        if ids in seen:
            continue
        seen.add(ids)
        result.append(dict(topic=key,prompt=q,expected=a))
        remaining[key]-=1
        if len(result)==100:
            rng.shuffle(result)
            return result
    raise RuntimeError("No fresh balanced quiz available")


def main():
    day=datetime.now(timezone(timedelta(hours=5,minutes=30))).date().isoformat()
    folder=DATA/"daily_checks"
    folder.mkdir(exist_ok=True)
    path=folder/f"{day}.json"
    if path.exists():
        print("Already scored",path)
        return
    if not running(ROOT):
        raise SystemExit("Safety stop")
    torch.set_num_threads(5)
    candidate=DATA/"instruction_round3/candidate.pt"
    exam=json.loads((DATA/"instruction_round6/exam.json").read_text())
    if digest(candidate)!=exam["candidate_hash"]:
        raise ValueError("Candidate checksum mismatch")
    patch=torch.load(candidate,map_location="cpu",weights_only=True)
    if digest(BASE)!=patch["base"]:
        raise ValueError("Base checksum mismatch")
    ck=torch.load(BASE,map_location="cpu",weights_only=True)
    tok=DynamicTokenizer.from_state(ck["tokenizer"])
    model=BrainNetwork(BrainConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    apply(model,patch)
    previous={row["prompt"] for file in folder.glob("????-??-??.json")
              for row in json.loads(file.read_text(encoding="utf-8"))["answers"]}
    rows=questions(tok,day,previous)
    for i,row in enumerate(rows):
        text=answer(model,tok,row["prompt"],ROOT)
        if not running(ROOT) or text=="Safety stop.":
            raise SystemExit("Safety stop")
        row.update(answer=text,correct=text==row["expected"])
        if (i+1)%25==0:
            print("Scored",i+1,flush=True)
    scores={k:[sum(r["correct"] for r in rows if r["topic"]==k),
               sum(r["topic"]==k for r in rows)] for k in NAMES}
    total=sum(r["correct"] for r in rows)
    print(total,scores)
    def escape(s):
        return s.replace("|","&#124;").replace("\n","<br>").replace("<script","&lt;script")
    lines=[f"# KAIN instruction check · {day}", "",
           f"Round 3 candidate scored **{total}/100**. Exact text after trimming. "
           "Generated exercises cover eight familiar formats. No desktop tools were used.",
           "", "## Results by skill", ""]
    lines.extend(f"- {k} — {n}/{d}" for k,(n,d) in scores.items())
    lines.extend(["","## All answers","","| # | Prompt | KAIN | Expected | Result |","|---|---|---|---|---|"])
    for i,r in enumerate(rows,1):
        lines.append(f'| {i} | {escape(r["prompt"])} | {escape(r["answer"])} | {escape(r["expected"])} | {"Pass" if r["correct"] else "Miss"} |')
    path.with_suffix(".md").write_text("\n".join(lines),encoding="utf-8")
    write_report(path,dict(day=day,hash=exam["candidate_hash"],correct=total,topics=scores,answers=rows))


if __name__=="__main__":
    main()
