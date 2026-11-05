"""Phase 0 visual primitives: teacher-labelled synthetic images, learned from scratch.

This is a narrow first vision skill (shape and dominant shape color), not general
object recognition. It is kept separate from the text checkpoint until the Brain
has a shared multimodal training objective.

Examples (Windows):
    .\\venv\\Scripts\\python.exe vision_sensory.py train --steps 200
    .\\venv\\Scripts\\python.exe vision_sensory.py predict --image .\\circle.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger("kain.vision")
IMAGE_SIZE = 64
SHAPES = ("circle", "square", "triangle")
COLORS = ("red", "green", "blue", "yellow")
COLOR_RGB = {
    "red": (220, 45, 45),
    "green": (35, 175, 65),
    "blue": (45, 90, 220),
    "yellow": (230, 195, 30),
}
CHECKPOINT_VERSION = 2
LESSON_DIR = Path(__file__).resolve().parent / "vision_lessons"
LESSON_MANIFEST = LESSON_DIR / "manifest.jsonl"


class PrimitiveVisionModel(nn.Module):
    """Small convolutional model with separate shape and color predictions."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            # Keep coarse spatial layout: global pooling erases much of the
            # geometry needed to tell circles, squares, and triangles apart.
            nn.Linear(64 * 8 * 8, 128),
            nn.GELU(),
        )
        self.shape_head = nn.Linear(128, len(SHAPES))
        self.color_head = nn.Linear(128, len(COLORS))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.features(images)
        return self.shape_head(hidden), self.color_head(hidden)


@dataclass(frozen=True)
class VisionPrediction:
    shape: str
    color: str
    shape_confidence: float
    color_confidence: float
    in_scope: bool = True
    scope_reason: str = ""

    def to_text(self) -> str:
        if not self.in_scope:
            return ("I cannot classify this image yet. Show one clear red, green, blue, "
                    "or yellow basic shape against a plain light background. "
                    f"({self.scope_reason})")
        return (f"I see a {self.shape} that is {self.color} "
                f"(shape confidence {self.shape_confidence:.0%}, "
                f"color confidence {self.color_confidence:.0%}).")


def _draw_sample(rng: random.Random) -> tuple[torch.Tensor, int, int]:
    shape_id = rng.randrange(len(SHAPES))
    color_id = rng.randrange(len(COLORS))
    bg = rng.randint(238, 255)
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (bg, bg, bg))
    draw = ImageDraw.Draw(image)
    size = rng.randint(27, 43)
    left = rng.randint(5, IMAGE_SIZE - size - 5)
    top = rng.randint(5, IMAGE_SIZE - size - 5)
    right, bottom = left + size, top + size
    color_name = COLORS[color_id]
    base = COLOR_RGB[color_name]
    jitter = tuple(max(0, min(255, channel + rng.randint(-15, 15))) for channel in base)

    if shape_id == 0:
        draw.ellipse((left, top, right, bottom), fill=jitter)
    elif shape_id == 1:
        draw.rectangle((left, top, right, bottom), fill=jitter)
    else:
        points = ((left + size // 2, top), (left, bottom), (right, bottom))
        draw.polygon(points, fill=jitter)

    arr = np.asarray(image, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return tensor, shape_id, color_id


def make_batch(batch_size: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    samples = [_draw_sample(rng) for _ in range(batch_size)]
    images = torch.stack([item[0] for item in samples])
    shapes = torch.tensor([item[1] for item in samples], dtype=torch.long)
    colors = torch.tensor([item[2] for item in samples], dtype=torch.long)
    return images, shapes, colors


def choose_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(path: Path, model: PrimitiveVisionModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "format_version": CHECKPOINT_VERSION,
        "image_size": IMAGE_SIZE,
        "shapes": list(SHAPES),
        "colors": list(COLORS),
        "model": model.state_dict(),
    }, temp)
    os.replace(temp, path)


def load_model(path: Path, device: torch.device) -> PrimitiveVisionModel:
    if not path.exists():
        raise FileNotFoundError(f"vision checkpoint not found: {path}; train it first")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported vision checkpoint format: {payload.get('format_version')!r}")
    if payload.get("shapes") != list(SHAPES) or payload.get("colors") != list(COLORS):
        raise ValueError("vision checkpoint label set does not match this code")
    model = PrimitiveVisionModel()
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model


@torch.no_grad()
def evaluate_synthetic(model: PrimitiveVisionModel, device: torch.device, count: int = 240) -> tuple[float, float]:
    rng = random.Random(78123)
    images, shape_targets, color_targets = make_batch(count, rng)
    shape_logits, color_logits = model(images.to(device))
    shape_acc = float((shape_logits.argmax(-1).cpu() == shape_targets).float().mean().item())
    color_acc = float((color_logits.argmax(-1).cpu() == color_targets).float().mean().item())
    return shape_acc, color_acc


@torch.no_grad()
def evaluate_labeled_images(
    model: PrimitiveVisionModel,
    examples: list[tuple[Image.Image, str, str]],
    device: torch.device,
) -> tuple[float, float]:
    """Measure shape/color accuracy on explicitly human-labeled real images."""
    if not examples:
        raise ValueError("real-image evaluation requires at least one labeled example")
    tensors, shape_targets, color_targets = [], [], []
    for image, shape, color in examples:
        if shape not in SHAPES or color not in COLORS:
            raise ValueError("real-image labels are outside the supported classes")
        fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                              method=Image.Resampling.BILINEAR)
        arr = np.asarray(fitted, dtype=np.float32).copy() / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        shape_targets.append(SHAPES.index(shape))
        color_targets.append(COLORS.index(color))
    model.eval()
    shape_logits, color_logits = model(torch.stack(tensors).to(device))
    expected_shape = torch.tensor(shape_targets, dtype=torch.long)
    expected_color = torch.tensor(color_targets, dtype=torch.long)
    shape_acc = float((shape_logits.argmax(-1).cpu() == expected_shape).float().mean().item())
    color_acc = float((color_logits.argmax(-1).cpu() == expected_color).float().mean().item())
    return shape_acc, color_acc


def save_labeled_image(
    image: Image.Image,
    shape: str,
    color: str,
    manifest: Path = LESSON_MANIFEST,
) -> Path:
    """Store one explicitly approved human-labeled image for future replay."""
    if shape not in SHAPES or color not in COLORS:
        raise ValueError(f"labels must be shape in {SHAPES} and color in {COLORS}")
    manifest = Path(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.png"
    image_path = manifest.parent / filename
    temporary = image_path.with_suffix(".png.tmp")
    try:
        fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR)
        fitted.save(temporary, format="PNG")
        os.replace(temporary, image_path)
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"file": filename, "shape": shape, "color": color}) + "\n")
            stream.flush()
    except Exception:
        temporary.unlink(missing_ok=True)
        image_path.unlink(missing_ok=True)
        raise
    return image_path


def load_labeled_images(
    manifest: Path = LESSON_MANIFEST,
    max_examples: int = 256,
) -> list[tuple[Image.Image, str, str]]:
    """Read recent labeled lessons under a bounded memory budget."""
    manifest = Path(manifest)
    if max_examples < 1:
        raise ValueError("max_examples must be positive")
    if not manifest.is_file():
        return []
    examples: dict[str, tuple[Image.Image, str, str]] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            filename = Path(str(row["file"])).name
            shape, color = str(row["shape"]), str(row["color"])
            if shape not in SHAPES or color not in COLORS:
                continue
            image_path = manifest.parent / filename
            if not image_path.is_file() or image_path.resolve().parent != manifest.parent.resolve():
                continue
            with Image.open(image_path) as image:
                fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                                      method=Image.Resampling.BILINEAR)
                fitted = fitted.copy()
                fingerprint = hashlib.sha256(fitted.tobytes()).hexdigest()
                # A later human correction supersedes the earlier label for
                # these exact pixels. Never replay conflicting labels together.
                examples.pop(fingerprint, None)
                examples[fingerprint] = (fitted, shape, color)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return list(examples.values())[-max_examples:]


def split_real_labeled_examples(
    examples: list[tuple[Image.Image, str, str]], seed: int = 42, minimum: int = 5,
) -> tuple[list[tuple[Image.Image, str, str]], list[tuple[Image.Image, str, str]]]:
    """Deterministically split distinct human-labeled images into replay and holdout."""
    unique: dict[str, tuple[Image.Image, str, str]] = {}
    for image, shape, color in examples:
        if shape not in SHAPES or color not in COLORS:
            continue
        fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                              method=Image.Resampling.BILINEAR)
        fingerprint = hashlib.sha256(fitted.tobytes()).hexdigest()
        unique.pop(fingerprint, None)
        unique[fingerprint] = (fitted.copy(), shape, color)
    if len(unique) < minimum:
        return list(unique.values()), []
    ordered = sorted(unique, key=lambda fingerprint: hashlib.sha256(
        f"{seed}:{fingerprint}".encode("ascii")).digest())
    heldout = {fingerprint for fingerprint in ordered if int.from_bytes(
        hashlib.sha256(f"{seed}:{fingerprint}".encode("ascii")).digest()[:4], "big") % 5 == 0}
    if not heldout:
        heldout.add(ordered[0])
    if len(heldout) == len(ordered):
        heldout.remove(ordered[-1])
    training = [item for fingerprint, item in unique.items() if fingerprint not in heldout]
    validation = [item for fingerprint, item in unique.items() if fingerprint in heldout]
    return training, validation


def primitive_input_scope(image: Image.Image) -> tuple[bool, str]:
    """Reject obvious out-of-domain images before the tiny primitive classifier.

    The learner was trained on one saturated geometric shape over a neutral,
    nearly-white background. This inexpensive gate catches blank frames and
    many ordinary photos; it is not a general-purpose OOD detector.
    """
    fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                          method=Image.Resampling.BILINEAR)
    pixels = np.asarray(fitted, dtype=np.int16)
    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    saturation = maximum - minimum
    foreground = (saturation >= 35) & (maximum <= 250) & (maximum >= 35)
    fraction = float(foreground.mean())
    if fraction < 0.07:
        return False, "no clear colored shape was detected"
    if fraction > 0.62:
        return False, "the image is too filled or visually complex for this learner"

    background = ~foreground
    if int(background.sum()) < IMAGE_SIZE * IMAGE_SIZE * 0.30:
        return False, "there is not enough plain background around one shape"
    background_brightness = pixels[background].mean(axis=1)
    if float(np.median(background_brightness)) < 210:
        return False, "the background is not the plain light background used in lessons"
    background_chroma = saturation[background]
    if float(np.percentile(background_chroma, 90)) > 32:
        return False, "the background contains too many competing colors"

    ys, xs = np.where(foreground)
    box_width = int(xs.max() - xs.min() + 1)
    box_height = int(ys.max() - ys.min() + 1)
    if min(box_width, box_height) < 18 or max(box_width, box_height) > IMAGE_SIZE - 4:
        return False, "the colored region is not one centered lesson-sized shape"
    aspect = box_width / box_height
    if not 0.55 <= aspect <= 1.8:
        return False, "the colored region does not match the basic shape examples"
    fill = fraction * IMAGE_SIZE * IMAGE_SIZE / (box_width * box_height)
    if not 0.38 <= fill <= 1.05:
        return False, "the colored region does not match the basic shape examples"
    return True, ""


def teach_labeled_image(
    model: PrimitiveVisionModel,
    image: Image.Image,
    shape: str,
    color: str,
    device: torch.device,
    checkpoint: Path,
    steps: int = 20,
    replay_batch_size: int = 32,
    max_accuracy_drop: float = 0.05,
    replay_examples: list[tuple[Image.Image, str, str]] | None = None,
) -> tuple[bool, tuple[float, float], tuple[float, float], tuple[float, float] | None]:
    """Learn a human-labeled image set while replay-checking primitive skill.

    A checkpoint is written only if synthetic validation and (once there are
    enough archived images) unseen human-labeled image validation stay stable.
    """
    if shape not in SHAPES or color not in COLORS:
        raise ValueError(f"labels must be shape in {SHAPES} and color in {COLORS}")
    if steps < 1 or replay_batch_size < 1 or not 0 <= max_accuracy_drop <= 1:
        raise ValueError("steps and replay_batch_size must be positive; accuracy drop must be in [0, 1]")

    def prepare_lesson(source: Image.Image, lesson_shape: str, lesson_color: str):
        fitted = ImageOps.fit(source.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR)
        arr = np.asarray(fitted, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor, SHAPES.index(lesson_shape), COLORS.index(lesson_color)

    current_fingerprint = hashlib.sha256(
        ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                     method=Image.Resampling.BILINEAR).tobytes()).hexdigest()
    archived = []
    for replay_image, replay_shape, replay_color in replay_examples or []:
        if replay_shape in SHAPES and replay_color in COLORS:
            fingerprint = hashlib.sha256(
                ImageOps.fit(replay_image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                             method=Image.Resampling.BILINEAR).tobytes()).hexdigest()
            if fingerprint != current_fingerprint:
                archived.append((replay_image, replay_shape, replay_color))
    replay_training, real_validation = split_real_labeled_examples(archived)
    lessons = [prepare_lesson(image, shape, color)]
    lessons.extend(prepare_lesson(*example) for example in replay_training)
    lesson_images = torch.stack([row[0] for row in lessons]).to(device)
    lesson_shapes = torch.tensor([row[1] for row in lessons], dtype=torch.long, device=device)
    lesson_colors = torch.tensor([row[2] for row in lessons], dtype=torch.long, device=device)

    shape_before, color_before = evaluate_synthetic(model, device)
    real_before = evaluate_labeled_images(model, real_validation, device) if real_validation else None
    original = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    was_training = model.training
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = random.Random(99173)
    try:
        for _ in range(steps):
            replay_images, replay_shapes, replay_colors = make_batch(replay_batch_size, rng)
            replay_images = replay_images.to(device)
            replay_shapes = replay_shapes.to(device)
            replay_colors = replay_colors.to(device)
            lesson_count = min(4, len(lessons))
            lesson_indices = rng.sample(range(len(lessons)), lesson_count)
            selected = torch.tensor(lesson_indices, dtype=torch.long, device=device)
            real_shape_logits, real_color_logits = model(lesson_images.index_select(0, selected))
            replay_shape_logits, replay_color_logits = model(replay_images)
            real_loss = (F.cross_entropy(real_shape_logits, lesson_shapes.index_select(0, selected))
                         + F.cross_entropy(real_color_logits, lesson_colors.index_select(0, selected)))
            replay_loss = F.cross_entropy(replay_shape_logits, replay_shapes) + F.cross_entropy(replay_color_logits, replay_colors)
            loss = real_loss + replay_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        shape_after, color_after = evaluate_synthetic(model, device)
        real_after = evaluate_labeled_images(model, real_validation, device) if real_validation else None
        accepted = (shape_after >= shape_before - max_accuracy_drop
                    and color_after >= color_before - max_accuracy_drop
                    and (real_before is None or real_after is not None
                         and real_after[0] >= real_before[0] - max_accuracy_drop
                         and real_after[1] >= real_before[1] - max_accuracy_drop))
        if real_before is None:
            logger.info("real-image replay guard not active: need at least 5 distinct archived labeled images")
        else:
            logger.info("real-image replay accuracy | shape %.1f%%->%.1f%% | color %.1f%%->%.1f%%",
                        real_before[0] * 100, real_after[0] * 100,
                        real_before[1] * 100, real_after[1] * 100)
        if accepted:
            save_checkpoint(checkpoint, model.cpu())
            model.to(device)
        else:
            model.load_state_dict(original)
            model.to(device)
        return accepted, (shape_before, color_before), (shape_after, color_after), real_after
    except Exception:
        model.load_state_dict(original)
        model.to(device)
        raise
    finally:
        model.train(was_training)


def train_model(
    checkpoint: Path,
    steps: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device_name: str | None = None,
    seed: int = 42,
    max_accuracy_drop: float = 0.05,
) -> tuple[float, float]:
    if (steps < 1 or batch_size < 1 or learning_rate <= 0
            or not 0 <= max_accuracy_drop <= 1):
        raise ValueError("steps and batch_size must be positive; learning_rate must be > 0; "
                         "max_accuracy_drop must be in [0, 1]")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device_name)

    continuing = checkpoint.exists()
    if continuing:
        model = load_model(checkpoint, device)
        logger.info("resuming visual primitive weights from %s", checkpoint)
    else:
        model = PrimitiveVisionModel().to(device)
        logger.info("initializing visual primitive model from random weights on %s", device)
    original = ({key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                if continuing else None)
    shape_before, color_before = evaluate_synthetic(model, device) if continuing else (0.0, 0.0)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = random.Random(seed + 1)

    for step in range(1, steps + 1):
        images, shape_targets, color_targets = make_batch(batch_size, rng)
        shape_logits, color_logits = model(images.to(device))
        loss = F.cross_entropy(shape_logits, shape_targets.to(device)) + F.cross_entropy(
            color_logits, color_targets.to(device)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            logger.info("step %d/%d | synthetic loss %.4f", step, steps, float(loss.item()))

    model.eval()
    shape_acc, color_acc = evaluate_synthetic(model, device)
    if continuing and (
        shape_acc < shape_before - max_accuracy_drop
        or color_acc < color_before - max_accuracy_drop
    ):
        assert original is not None
        model.load_state_dict(original)
        logger.warning("visual checkpoint not saved: synthetic validation regression exceeds %.1f points; "
                       "previous checkpoint is unchanged", max_accuracy_drop * 100)
        logger.info("synthetic validation accuracy | shape %.1f%%->%.1f%% | color %.1f%%->%.1f%%",
                    shape_before * 100, shape_acc * 100, color_before * 100, color_acc * 100)
        return shape_acc, color_acc
    save_checkpoint(checkpoint, model.cpu())
    if continuing:
        logger.info("synthetic validation accuracy | shape %.1f%%->%.1f%% | color %.1f%%->%.1f%%",
                    shape_before * 100, shape_acc * 100, color_before * 100, color_acc * 100)
    else:
        logger.info("synthetic validation accuracy | shape %.1f%% | color %.1f%%",
                    shape_acc * 100, color_acc * 100)
    logger.info("visual primitive checkpoint saved to %s", checkpoint)
    return shape_acc, color_acc


@torch.no_grad()
def predict_image(model: PrimitiveVisionModel, image: Image.Image, device: torch.device) -> VisionPrediction:
    in_scope, reason = primitive_input_scope(image)
    if not in_scope:
        return VisionPrediction("unknown", "unknown", 0.0, 0.0, False, reason)
    fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR)
    arr = np.asarray(fitted, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    shape_logits, color_logits = model(tensor)
    shape_probs = shape_logits.softmax(-1)[0]
    color_probs = color_logits.softmax(-1)[0]
    shape_id = int(shape_probs.argmax().item())
    color_id = int(color_probs.argmax().item())
    return VisionPrediction(SHAPES[shape_id], COLORS[color_id], float(shape_probs[shape_id]), float(color_probs[color_id]))


def _train_command(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train_model(args.checkpoint, args.steps, args.batch_size, args.learning_rate,
                args.device, args.seed, args.max_accuracy_drop)
    return 0


def _predict_command(args: argparse.Namespace) -> int:
    device = choose_device(args.device)
    model = load_model(args.checkpoint, device)
    with Image.open(args.image) as image:
        prediction = predict_image(model, image, device)
    print(prediction.to_text())
    print("Scope: basic shape/color primitives only; this is not general object recognition.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/test KAIN's first visual primitive learner.")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="teach shape/color primitives from synthetic lessons")
    train_parser.add_argument("--checkpoint", type=Path, default=Path("phase0_vision.pt"))
    train_parser.add_argument("--steps", type=int, default=200)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-accuracy-drop", type=float, default=0.05,
                              help="when resuming, preserve the checkpoint if either validation score drops more")
    train_parser.set_defaults(func=_train_command)

    predict_parser = commands.add_parser("predict", help="classify shape/color in a still image")
    predict_parser.add_argument("--image", type=Path, required=True)
    predict_parser.add_argument("--checkpoint", type=Path, default=Path("phase0_vision.pt"))
    predict_parser.add_argument("--device", default=None)
    predict_parser.set_defaults(func=_predict_command)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
