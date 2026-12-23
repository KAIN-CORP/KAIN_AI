from pathlib import Path
folder = Path("/content/kain7")
folder.mkdir(exist_ok=True)
print("PARTS",len(list(folder.glob("*.part"))),"missing",[i for i in range(66) if not (folder/f"{i:04}.part").exists()])
