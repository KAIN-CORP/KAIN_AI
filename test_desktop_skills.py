import json
from pathlib import Path
import shutil
import wave
import ast
from PIL import Image, ImageDraw
import pytest
import torch
from desktop_skills import Skills, STOP, CODE, render_voice
from desktop_router import LESSONS, VALIDATION, ROOT, suggest
import vision_sensory as vision


@pytest.fixture
def skills(tmp_path):
    torch.set_num_threads(4)
    state = tmp_path / "KAIN_STATE"
    state.mkdir()
    (state / "safety_state.json").write_text(json.dumps({"kill_switch_active": False}))
    app = Skills(tmp_path)
    app.folder.mkdir()
    return app


def test_memory(skills):
    skills.handle("/teach My NAME | /speak Hello", None)
    assert Skills(skills.root).handle("my  name", None) == "/speak Hello"
    assert not list(skills.folder.glob("*.wav"))
    skills.handle("/forget my name", None)
    assert skills.handle("my name", None) is None


def test_stop(skills):
    state = skills.root / "KAIN_STATE/safety_state.json"
    for text in ("{", "{}", '{"kill_switch_active":true}', "null"):
        state.write_text(text)
        assert skills.handle("/teach hi | hello", None) == STOP
        assert skills.inspect(Path("missing")) == STOP
    state.unlink()
    assert skills.handle("/speak hello", None) == STOP
    assert not skills.memory.exists()


def test_templates(skills):
    assert "Maya" in skills.handle("/write Maya | lunch", None)
    assert "chickpeas" in skills.handle("/cook salad", None)
    for name in CODE:
        ast.parse(skills.handle("/code " + name, None))
    assert "Unknown" in skills.handle("/run command", None)


def test_photo_and_restore(skills):
    vision.save_checkpoint(skills.weights, vision.PrimitiveVisionModel())
    img = Image.new("RGB", (64, 64), "white")
    path = skills.folder / "sample.png"
    img.save(path)
    assert "cannot classify" in skills.inspect(path)
    assert "first" in skills.handle("/label red square", None)
    ImageDraw.Draw(img).rectangle((14, 14, 49, 49), fill=vision.COLOR_RGB["red"])
    img.save(path)
    assert "confidence" in skills.inspect(path)
    assert "Colors" in skills.handle("/label purple spider", None)
    original = skills.weights.read_bytes()
    result = skills.handle("/label red square", None)
    if "Updated" in result:
        assert "Restored" in skills.handle("/undo", None)
    else:
        assert "rejected" in result
    assert skills.weights.read_bytes() == original


def test_voice(skills):
    path = render_voice("Hello from KAIN", skills.folder)
    with wave.open(str(path)) as f:
        assert f.getnframes() > 1000
        print("Audio frames", f.getnframes())


def test_training_split():
    examples = {s for group in LESSONS for s in group.split("|")}
    assert all(s not in examples for group in VALIDATION for s in group.split("|"))
