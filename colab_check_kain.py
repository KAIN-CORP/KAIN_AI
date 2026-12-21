from pathlib import Path
import torch
print("CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("Drive mounted", Path("/content/drive/MyDrive").is_dir())
print("KAIN job folder", Path("/content/kain_instruct").exists())
print("Parts", [(p.name,p.stat().st_size) for p in sorted(Path("/content/data").glob("lesson??.part"))])
