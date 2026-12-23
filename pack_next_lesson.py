"""Prepare a distinct round-seven transfer from the accepted round-three weights."""
import json
import zipfile
import torch
from instruction_tutor import (ROOT, BASE, DATA, NAMES, fresh, running, apply, digest,
                               BrainNetwork, BrainConfig, DynamicTokenizer, examples, build, held_out)


def pack():
    if not running(ROOT):
        raise SystemExit("Safety stop")
    folder=DATA/"gpu7"
    folder.mkdir(exist_ok=True)
    path=DATA/"instruction_round3/candidate.pt"
    if digest(path)!=json.loads((DATA/"instruction_round6/exam.json").read_text())["candidate_hash"]:
        raise ValueError("Wrong candidate")
    patch=torch.load(path,map_location="cpu",weights_only=True)
    if digest(BASE)!=patch["base"]:
        raise ValueError("Wrong base")
    ck=torch.load(BASE,map_location="cpu",weights_only=True)
    tok=DynamicTokenizer.from_state(ck["tokenizer"])
    model=BrainNetwork(BrainConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    apply(model,patch)
    def prefix(q):
        return tuple(tok.encode(f"User: {q}\nKAIN: "))
    seen={prefix(q) for seed,n in [(731,2048),(174,192),(91731,300),(89721,300)] for q,_ in examples(seed,n)}
    seen.update(tuple(ids[:cut]) for ids,cut in build(tok))
    seen.update(tuple(q) for rows in held_out(tok).values() for q,_ in rows)
    for number in range(3,7):
        sizes=json.loads((DATA/f"instruction_round{number}/tutor.json").read_text())["practice"]
        fresh(tok,seen,95117+number,sizes)
        fresh(tok,seen,140810+number,dict.fromkeys(NAMES,24))
    fresh(tok,seen,201177,dict.fromkeys(NAMES,32))
    for f in (DATA/"daily_checks").glob("????-??-??.json"):
        seen.update(prefix(r["prompt"]) for r in json.loads(f.read_text())["answers"])
    practice=fresh(tok,seen,81171,dict(first=640,last=640,reverse=1536,repeat=1536,
                                     python_print=1536,larger=256,expression=256,reading=896))
    rows=[(q+a,len(q)) for group in practice.values() for q,a in group]
    val=torch.load(DATA/"local_instruction/input.pt",map_location="cpu",weights_only=True)["val"]
    torch.save(dict(config=ck["model_config"],model=model.half().state_dict(),train=rows,val=val,
                    base=patch["base"],depth=3,lr=0.000025,parent=digest(path)),folder/"input.pt")
    bundle=folder/"lesson.zip"
    with zipfile.ZipFile(bundle,"w") as z:
        z.write(folder/"input.pt","input.pt")
        for name in ["network.py","kain_gpu_lesson.py"]:
            z.write(ROOT/name,name)
    with bundle.open("rb") as f:
        for i,chunk in enumerate(iter(lambda:f.read(3*1024**2),b"")):
            (folder/f"{i:04}.part").write_bytes(chunk)
    template=(ROOT/"colab_run_lesson.py").read_text()
    script=template.replace("EXPECTED = None",f"EXPECTED = '{digest(bundle)}'").replace(
        'Path("/content") / expected','Path("/content/kain7")')
    (folder/"launch.py").write_text(script)
    print(len(rows),i+1,digest(bundle),flush=True)


if __name__=="__main__":
    pack()
