"""Local text and image skills. No shell input, generated code execution or robot control."""
import json
from pathlib import Path
import shutil
import subprocess
import uuid
import wave
from PIL import Image, ImageOps
import torch
import vision_sensory as vision
from desktop_router import running, suggest

STOP = "Stopped. Check KAIN's emergency stop and safety state."
HELP = """Open Image to inspect a drawing. Correct it with /label red circle or restore with /undo.
Try /suggest help me prepare lunch
/lesson Repeat exactly: river moon tree   (experimental, may be wrong)
/write Maya | moving our meeting to Friday
/code sort   (or count, average)
/cook oats   (or salad)
/speak Hello there   (creates a WAV file locally)
/teach What is my project? | KAIN
/forget What is my project?
Memory saves plain text on this PC. Keep passwords and keys out of chat.
Physical control is MOCK only. Code examples are never run."""
CODE = {
    "sort": "def sorted_copy(values):\n    return sorted(values)\n\nprint(sorted_copy([3, 1, 2]))",
    "count": "from collections import Counter\n\ndef word_counts(text):\n    return Counter(text.casefold().split())",
    "average": "def average(values):\n    if not values:\n        raise ValueError('Provide at least one number')\n    return sum(values) / len(values)",
}
FOOD = {
    "oats": "1. Mix ½ cup rolled oats and ½ cup milk in a covered jar.\n2. Refrigerate overnight.\n3. Add a sliced banana and cinnamon before serving.",
    "salad": "1. Wash and chop a cucumber and two tomatoes.\n2. Drain and rinse a can of cooked chickpeas.\n3. Toss together with lemon juice and olive oil.",
}
HINTS = dict(write="/write name | topic", code="/code sort", cook="/cook oats",
             image="Open Image", voice="/speak followed by text", chat="ask in regular chat")


def render_voice(text: str, folder: Path) -> Path:
    # Text travels on stdin as data. The script and output filename are fixed.
    dest = folder / ("voice-" + uuid.uuid4().hex + ".wav")
    script = r"""
$ErrorActionPreference='Stop'
[Console]::InputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice.SetOutputToWaveFile([IO.Path]::GetFullPath('OUTPUT'))
    $voice.Speak([Console]::In.ReadToEnd())
} finally { $voice.Dispose() }
""".replace("OUTPUT", dest.name)
    subprocess.run([shutil.which("pwsh.exe") or "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                    "Set-Location -LiteralPath ([Environment]::CurrentDirectory)\n" + script],
                   input=text.encode("utf-8"), cwd=folder, timeout=45, capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
    with wave.open(str(dest), "rb") as audio:
        if not audio.getnframes():
            raise ValueError("Empty recording")
    return dest


class Skills:
    def __init__(self, root: Path):
        self.root = root
        self.folder = root / "data"
        self.weights = self.folder / "desktop_vision.pt"
        self.previous = self.folder / "desktop_previous.pt"
        self.memory = self.folder / "desktop_memory.json"
        self.image = None
        self.device = torch.device("cpu")

    def inspect(self, path: Path) -> str:
        self.image = None
        if not running(self.root):
            return STOP
        with Image.open(path, formats=["JPEG", "PNG", "WEBP", "BMP"]) as source:
            if source.width * source.height > 16_000_000:
                return "Please choose a smaller image (up to 16 megapixels)."
            image = ImageOps.exif_transpose(source).convert("RGB")
        info = f"{image.width} × {image.height} pixels. Mean RGB {image.resize((1, 1)).getpixel((0, 0))}.\n"
        if not self.weights.exists():
            return info + "Shape model missing. See DESKTOP.md."
        image.thumbnail((768, 768))
        model = vision.load_model(self.weights, self.device)
        pred = vision.predict_image(model, image, self.device)
        if pred.in_scope:
            self.image = image
        return info + "Basic drawing estimate only. " + pred.to_text()

    def correct(self, label: str) -> str:
        if self.image is None:
            return "Open a simple drawing first."
        parts = label.lower().split()
        if len(parts) != 2 or parts[0] not in vision.COLORS or parts[1] not in vision.SHAPES:
            return "Use /label red circle. Colors are red, green, blue or yellow. Shapes are circle, square or triangle."
        color, shape = parts
        model = vision.load_model(self.weights, self.device)
        candidate = self.folder / ("candidate-" + uuid.uuid4().hex + ".pt")
        try:
            ok, before, after, _ = vision.teach_labeled_image(
                model, self.image, shape, color, self.device, candidate, max_accuracy_drop=0)
            pred = vision.predict_image(model, self.image, self.device)
            if not ok or (pred.color, pred.shape) != (color, shape):
                return "Correction rejected. Validation fell or the prediction still disagrees. Previous weights kept."
            if not running(self.root):
                return STOP
            temp = self.previous.with_suffix(".tmp")
            shutil.copyfile(self.weights, temp)
            temp.replace(self.previous)
            candidate.replace(self.weights)
            return (f"Updated drawing model. Synthetic shape accuracy {before[0]:.1%} to {after[0]:.1%}, "
                    f"color {before[1]:.1%} to {after[1]:.1%}. Use /undo to restore.")
        finally:
            candidate.unlink(missing_ok=True)

    def handle(self, prompt: str, backend) -> str | None:
        cmd, _, body = prompt.partition(" ")
        cmd, body = cmd.lower(), body.strip()
        if cmd == "/skills":
            return HELP
        if not running(self.root):
            return STOP
        self.folder.mkdir(exist_ok=True)
        if cmd == "/label":
            return self.correct(body)
        if cmd == "/lesson":
            if not body or backend.active_name != "KAIN 100M+ (Master)":
                return "Select KAIN 100M and type /lesson followed by a short instruction."
            from instruction_expert import load_expert, answer
            expert = load_expert(backend.model, self.root)
            return "Experimental answer — " + answer(expert, backend.tokenizer, body, self.root)
        if cmd == "/undo":
            if not self.previous.exists():
                return "No previous drawing model available."
            vision.load_model(self.previous, self.device)
            self.previous.replace(self.weights)
            return "Restored the previous drawing model."
        if cmd == "/suggest":
            path = self.folder / "desktop_router.pt"
            if not body or not path.exists() or not backend.active_name.startswith("KAIN 100M"):
                return "Select KAIN 100M and try /suggest write a note. For training see DESKTOP.md."
            return "Suggested next step — " + HINTS[suggest(backend.model, backend.tokenizer, body, path)]
        if cmd == "/write":
            name, sep, topic = body.partition("|")
            if not sep or not name.strip() or not topic.strip():
                return "Try /write Maya | meeting on Friday"
            return (f"Subject: {topic.strip().capitalize()}\n\nHi {name.strip()},\n\n"
                    f"I'm writing about {topic.strip()}. Could you let me know what works for you? "
                    "I'm happy to adjust the plan.\n\nThanks!")
        if cmd in ("/code", "/cook"):
            options = CODE if cmd == "/code" else FOOD
            return options.get(body.lower(), f"Use {cmd} with " + ", ".join(options))
        if cmd == "/speak":
            if not 1 <= len(body) <= 1000:
                return "Enter 1 to 1000 characters after /speak."
            return "Open this local voice file to listen — " + str(render_voice(body, self.folder))
        if cmd.startswith("/") and cmd not in ("/teach", "/forget"):
            return "Unknown command. Type /skills."
        facts = json.loads(self.memory.read_text(encoding="utf-8")) if self.memory.exists() else {}
        if not isinstance(facts, dict) or not all(isinstance(v, str) for v in facts.values()):
            raise ValueError("Invalid memory")
        if cmd in ("/teach", "/forget"):
            question, _, answer = body.partition("|")
            key = " ".join(question.casefold().split())
            if not key or key.startswith("/") or (cmd == "/teach" and not answer.strip()):
                return "Try /teach question | answer or /forget question"
            if cmd == "/forget":
                if facts.pop(key, None) is None:
                    return "No saved answer found."
            else:
                facts[key] = answer.strip()
            temp = self.memory.with_suffix(".tmp")
            temp.write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
            temp.replace(self.memory)
            return "Saved locally." if cmd == "/teach" else "Removed the saved answer."
        return facts.get(" ".join(prompt.casefold().split()))
