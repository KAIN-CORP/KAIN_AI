"""Compare the downloaded block update with the previous candidate on fresh prompts."""
import json
import torch
from instruction_tutor import BASE, DATA, apply, digest, DynamicTokenizer, BrainNetwork, BrainConfig, write_report
from daily_instruction import questions
from evaluate_kain_lesson import score
from tokenizer import EOS_ID
from instruction_expert import answer


def evaluate():
    folder=DATA/"gpu7"
    ck=torch.load(BASE,map_location="cpu",weights_only=True)
    tok=DynamicTokenizer.from_state(ck["tokenizer"])
    model=BrainNetwork(BrainConfig.from_dict(ck["model_config"])).eval()
    model.load_state_dict(ck["model"])
    previous={r["prompt"] for f in (DATA/"daily_checks").glob("????-??-??.json")
              for r in json.loads(f.read_text())["answers"]}
    rows=questions(tok,"7180317",previous)
    def encode(q,a):
        return tok.encode(f"User: {q}\nKAIN: "),tok.encode(a)+[EOS_ID]
    quiz=[encode(r["prompt"],r["expected"]) for r in rows]
    old=json.loads((DATA/"kain_instruct_corpus.json").read_text(encoding="utf-8"))
    replay=[encode(r["prompt"],r["response"]) for r in old[:32]]
    tests={}
    for name,path in [("round3",DATA/"instruction_round3/candidate.pt"),("round7",folder/"resume.pt")]:
        patch=torch.load(path,map_location="cpu",weights_only=True)
        if name=="round7":
            source=folder/"input.pt"
            if patch["identity"]!=digest(source):
                raise RuntimeError("Wrong training input")
            data=torch.load(source,map_location="cpu",weights_only=True,mmap=True)
            if patch["pos"]!=len(data["train"]):
                raise RuntimeError("Incomplete training")
            patch.update(base=data["base"],depth=data["depth"])
            print("Round 7 records",patch["pos"],"answer tokens",patch["tokens"],"best loss",patch["best"])
        if patch["base"]!=digest(BASE):
            raise RuntimeError("Different base model")
        apply(model,patch)
        tests[name]=dict(fresh=score(model,quiz),old=score(model,replay),sha256=digest(path))
        for row in rows:
            row[name]=answer(model,tok,row["prompt"],DATA.parent)
        tests[name]["text_correct"]=sum(r[name]==r["expected"] for r in rows)
        print(name,tests[name],flush=True)
    write_report(folder/"comparison.json",dict(results=tests,questions=rows))
    lines=["# KAIN GPU round 7","", "Greedy answers on the same 100 new prompts. The desktop tools were disabled.",
           "", "| # | Prompt | Expected | Round 3 | Round 7 | Round 7 result |",
           "|---|---|---|---|---|---|"]
    import html
    for i,row in enumerate(rows,1):
        values=[html.escape(row[k]).replace("|","&#124;").replace("\n","<br>") for k in
                ["prompt","expected","round3","round7"]]
        result="Pass" if row["round7"]==row["expected"] else "Miss"
        lines.append(f"| {i} | "+" | ".join(values)+f" | {result} |")
    (folder/"answers.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(5)
    evaluate()
