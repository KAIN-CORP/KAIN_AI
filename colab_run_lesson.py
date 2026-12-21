from pathlib import Path
import subprocess
import sys
import zipfile
import hashlib
import shutil

EXPECTED = None

def assemble(parts_dir, bundle, expected):
    parts = sorted(parts_dir.glob("????.part"))
    temp = bundle.with_suffix(".tmp")
    with temp.open("wb") as output:
        for p in parts:
            with p.open("rb") as source:
                shutil.copyfileobj(source, output)
    with temp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Upload hash mismatch")
    temp.replace(bundle)


def launch():
    root = Path("/content/kain_instruct")
    root.mkdir(exist_ok=True)
    bundle = root / "lesson_input.zip"
    expected = EXPECTED
    if not expected:
        raise RuntimeError("Use the generated run_lesson.py in the bundle directory.")
    assemble(Path("/content") / expected, bundle, expected)
    with zipfile.ZipFile(bundle) as z:
        for name in ["input.pt", "network.py", "kain_gpu_lesson.py"]:
            z.extract(name,root)
    subprocess.run([sys.executable, "-u", str(root/"kain_gpu_lesson.py")], cwd=root, check=True, timeout=600)

if __name__ == "__main__":
    launch()
