"""Original CC0 instruction exercises. Only token IDs, network code and weights leave this PC."""
from pathlib import Path
import hashlib
import random
import zipfile
import torch
from desktop_router import running, ROOT
from tokenizer import DynamicTokenizer, EOS_ID


def split_bundle(bundle: Path) -> Path:
    """Create a content-addressed transfer that can retry individual 1 MiB files."""
    with bundle.open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    target = bundle.parent / identity
    target.mkdir(exist_ok=True)
    with bundle.open("rb") as stream:
        for index, part in enumerate(iter(lambda: stream.read(1024**2), b"")):
            (target / f"{index:04}.part").write_bytes(part)
    template = (ROOT / "colab_run_lesson.py").read_text(encoding="utf-8")
    (target / "run_lesson.py").write_text(
        template.replace("EXPECTED = None", f"EXPECTED = {identity!r}"), encoding="utf-8")
    return target


def examples(seed: int, count: int, *, expanded=False):
    rng = random.Random(seed)
    words = "river tree moon cat cloud fish blue garden star song bird lake sun frog sky road music apple lamp table book paper stone light green rain ocean red hill house dog horse".split()
    if expanded:
        words += ("boat hat bookcase tent gate lampstand park bike cup kite plane tower clock "
                  "chair desk bowl box wall door frame ship trail shell rock beach bridge duck "
                  "bear mouse fox owl wolf deer goat horsefly froglet rabbit nest feather sheep "
                  "lion field farm forest flower rose seed grass leaf pond stream path cabin "
                  "window pillow key applecart truck bus train car cart spoon fork plate bed "
                  "basket bag ring shoe sock coat shirt scarf glove ball bench flag bell drum").split()
    for i in range(count):
        a, b, c = rng.sample(words, 3)
        x, y = rng.sample(range(1, 80), 2)
        yield [
            (f"Return only the first word: {a} {b} {c}", a),
            (f"Return only the last word: {a} {b} {c}", c),
            (f"Reverse the word order: {a} {b} {c}", f"{c} {b} {a}"),
            (f"Repeat exactly: {a} {b} {c}", f"{a} {b} {c}"),
            (f"Write Python to print the word {a} followed by {b} and {c}.", f'print("{a} {b} {c}")'),
            (f"Which is larger, {x} or {y}? Reply with the number.", str(max(x,y))),
            (f"Write a Python expression for {x} plus {y}.", f"{x} + {y}"),
            (f"The {a} is near the {b}. What is near the {b}? Answer in one word.", a),
        ][i % 8]


def pack():
    if not running(ROOT):
        raise SystemExit("Safety stop")
    src = ROOT / "kain_100m_checkpoint.pt"
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    ck = torch.load(src, map_location="cpu", weights_only=True)
    tok = DynamicTokenizer.from_state(ck["tokenizer"])
    seen = set()
    def split(seed, count):
        rows = []
        for question, answer in examples(seed, count):
            prefix = tok.encode(f"User: {question}\nKAIN: ")
            if tuple(prefix) in seen:
                continue
            seen.add(tuple(prefix))
            ids = prefix + tok.encode(answer) + [EOS_ID]
            assert len(ids) <= ck["model_config"]["block_size"]
            rows.append((ids, len(prefix)))
        return rows
    train, val = split(731, 2048), split(174, 192)
    print("train",len(train),"validation",len(val),"base",digest)
    out = ROOT / "data"
    payload = out / "lesson_input.pt"
    torch.save(dict(config=ck["model_config"], model=ck["model"], train=train, val=val, base=digest), payload)
    with zipfile.ZipFile(out / "lesson_input.zip", "w") as z:
        z.write(payload, "input.pt")
        for name in ["network.py", "kain_gpu_lesson.py"]:
            z.write(ROOT / name, name)
    print(split_bundle(out / "lesson_input.zip"))


if __name__ == "__main__":
    pack()
