from pathlib import Path
import hashlib
import torch
for name in ["input.pt","candidate.pt","resume.pt"]:
    p=Path("/content/kain_instruct")/name
    if p.is_file():
        with p.open("rb") as f:
            print("KAIN",name,p.stat().st_size,hashlib.file_digest(f,"sha256").hexdigest())
        if name=="resume.pt":
            s=torch.load(p,map_location="cpu",weights_only=True)
            print("KAIN",s["log"][0],s["log"][-1],s["best"])
    else:
        print("KAIN missing",name)
