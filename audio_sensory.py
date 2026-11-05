"""Small from-scratch speech-to-text learner for human-labeled local audio.

This is a character-level CTC prototype, not a general speech model. Training
clips and transcripts stay in the local ``audio_lessons`` folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from safety.mock_boundary import block_real_device_access

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "audio_lessons"
MANIFEST = DATA_DIR / "manifest.jsonl"
CHECKPOINT_VERSION = 1
SAMPLE_RATE = 16_000
N_FFT = 400
HOP = 160
ALPHABET = " abcdefghijklmnopqrstuvwxyz.,?!'"
BLANK = 0
CHAR_TO_ID = {char: index + 1 for index, char in enumerate(ALPHABET)}
ID_TO_CHAR = {index + 1: char for index, char in enumerate(ALPHABET)}
logger = logging.getLogger("kain.audio")


class CharacterSpeechModel(nn.Module):
    """Compact convolution + recurrent encoder with a CTC character head."""

    def __init__(self, classes: int = len(ALPHABET) + 1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=(2, 1), padding=1), nn.GELU(),
        )
        self.project = nn.Linear(48 * 26, 128)
        self.recurrent = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(256, classes)

    def forward(self, specs: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # specs: batch x 1 x 201 frequency bins x padded frames
        encoded = self.encoder(specs)
        batch, channels, freq, frames = encoded.shape
        sequence = self.project(encoded.permute(0, 3, 1, 2).reshape(batch, frames, channels * freq))
        sequence, _ = self.recurrent(sequence)
        logits = self.head(sequence).log_softmax(-1).transpose(0, 1)  # time x batch x class
        # Two stride-2 reductions on time, followed by one stride-1 layer.
        output_lengths = torch.div(lengths + 3, 4, rounding_mode="floor")
        return logits, output_lengths


def normalize_text(text: str) -> str:
    filtered = "".join(char for char in text.lower() if char in CHAR_TO_ID)
    return " ".join(filtered.split())


def encode_text(text: str) -> list[int]:
    return [CHAR_TO_ID[char] for char in normalize_text(text)]


def decode_ctc(ids: list[int]) -> str:
    out: list[str] = []
    previous = BLANK
    for token in ids:
        if token != BLANK and token != previous:
            out.append(ID_TO_CHAR[token])
        previous = token
    return "".join(out).strip()


def waveform_to_spec(waveform: np.ndarray | torch.Tensor) -> torch.Tensor:
    audio = torch.as_tensor(waveform, dtype=torch.float32).flatten()
    if audio.numel() < N_FFT:
        audio = F.pad(audio, (0, N_FFT - audio.numel()))
    spec = torch.stft(audio, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                      window=torch.hann_window(N_FFT), center=True, return_complex=True).abs()
    log_spec = torch.log1p(spec)
    mean = log_spec.mean()
    std = log_spec.std().clamp_min(1e-4)
    return ((log_spec - mean) / std).unsqueeze(0)  # 1 x frequency x frames


def choose_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
        raw = wav.readframes(frames)
    if channels < 1 or rate < 1 or frames < 1:
        raise ValueError("WAV must contain at least one audio frame and a valid sample rate")
    if frames / rate > 8.5:
        raise ValueError("audio clip exceeds the 8-second training limit")
    if width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported PCM width: {width} bytes")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        source_times = np.arange(len(audio), dtype=np.float64) / rate
        target_times = np.arange(round(len(audio) * SAMPLE_RATE / rate), dtype=np.float64) / SAMPLE_RATE
        audio = np.interp(target_times, source_times, audio).astype(np.float32)
    return audio


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    samples = np.clip(np.asarray(audio).reshape(-1), -1.0, 1.0)
    pcm = (samples * 32767).astype("<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)


def save_labeled_clip(
    waveform: np.ndarray,
    transcript: str,
    manifest: Path = MANIFEST,
) -> tuple[Path, str]:
    """Persist one explicitly human-labeled, local speech-training example."""
    normalized = normalize_text(transcript)
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    duration = samples.size / SAMPLE_RATE
    if not 0.5 <= duration <= 8:
        raise ValueError("speech lesson must contain audio lasting between 0.5 and 8 seconds")
    if not np.isfinite(samples).all():
        raise ValueError("audio contains NaN or infinite samples")
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if peak < 0.005 or rms < 0.001:
        raise ValueError("audio is silent or too quiet; record the phrase again at a clear level")
    if peak > 1.05:
        raise ValueError("audio exceeds the expected normalized PCM range [-1, 1]")
    if not normalized:
        raise ValueError("transcript contains no supported characters")
    targets = encode_text(normalized)
    # CTC needs a blank timestep between adjacent repeated labels (e.g. the two
    # l's in "hello"). Estimate the actual encoder time resolution before saving.
    # torch.stft(center=True) emits floor(samples / hop) + 1 frames.
    input_frames = samples.size // HOP + 1
    output_frames = (input_frames + 3) // 4
    repeated_neighbors = sum(left == right for left, right in zip(targets, targets[1:]))
    if len(targets) + repeated_neighbors > output_frames:
        raise ValueError("transcript is too long for the clip's CTC frame count; use a shorter phrase or longer clip")

    manifest = Path(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    filename = f"{__import__('uuid').uuid4().hex}.wav"
    audio_path = manifest.parent / filename
    write_wav(audio_path, samples)
    try:
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"file": filename, "text": normalized}, ensure_ascii=True) + "\n")
            stream.flush()
    except Exception:
        audio_path.unlink(missing_ok=True)
        raise
    return audio_path, normalized


def collect_lessons(count: int, seconds: float) -> None:
    if block_real_device_access("microphone lesson collection"):
        return
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(f"Microphone support unavailable: {exc}") from exc
    if count < 1 or not 0.5 <= seconds <= 8:
        raise ValueError("count must be positive and clip duration must be 0.5–8 seconds")
    consent = input(f"Record {count} microphone clips ({seconds:g}s each) and save them under {DATA_DIR}? [y/N] ").strip().lower()
    if consent not in {"y", "yes"}:
        print("Audio collection cancelled; no microphone opened.")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for index in range(1, count + 1):
        input(f"Clip {index}/{count}: press Enter, then say a short phrase clearly.")
        recording = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        transcript = normalize_text(input("Type exactly what was said: "))
        if not transcript:
            print("No supported transcript characters; clip discarded.")
            continue
        try:
            audio_path, transcript = save_labeled_clip(recording[:, 0], transcript, MANIFEST)
        except ValueError as exc:
            print(f"Clip discarded: {exc}")
            continue
        print(f"Saved labeled audio lesson {index}/{count}: {audio_path.name}")


def load_examples(manifest: Path | None = None) -> list[tuple[Path, str]]:
    manifest = manifest or MANIFEST
    if not manifest.exists():
        raise FileNotFoundError(f"no audio lesson manifest at {manifest}; collect labeled clips first")
    examples = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            path = manifest.parent / Path(row["file"]).name
            text = normalize_text(str(row["text"]))
            if path.is_file() and text:
                examples.append((path, text))
        except (ValueError, TypeError, KeyError):
            continue
    return examples


def collate(examples: list[tuple[Path, str]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    specs = [waveform_to_spec(read_wav(path)) for path, _ in examples]
    lengths = torch.tensor([spec.shape[-1] for spec in specs], dtype=torch.long)
    max_frames = int(lengths.max())
    batch = torch.zeros(len(specs), 1, 201, max_frames)
    for index, spec in enumerate(specs):
        batch[index, :, :, :spec.shape[-1]] = spec
    targets = [encode_text(text) for _, text in examples]
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    flat_targets = torch.tensor([token for target in targets for token in target], dtype=torch.long)
    return batch, lengths, flat_targets, target_lengths


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def character_error_rate(model: CharacterSpeechModel, examples: list[tuple[Path, str]], device: torch.device) -> float:
    total_errors, total_chars = 0, 0
    model.eval()
    with torch.no_grad():
        for example in examples:
            specs, lengths, _, _ = collate([example])
            logits, output_lengths = model(specs.to(device), lengths.to(device))
            predicted = decode_ctc(logits[:int(output_lengths[0]), 0].argmax(-1).cpu().tolist())
            target = normalize_text(example[1])
            total_errors += edit_distance(predicted, target)
            total_chars += max(1, len(target))
    return total_errors / total_chars


def split_by_transcript(
    examples: list[tuple[Path, str]], seed: int = 42,
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Keep every occurrence of a phrase on one side of the held-out split."""
    groups: dict[str, list[tuple[Path, str]]] = {}
    for example in examples:
        transcript = normalize_text(example[1])
        if transcript:
            groups.setdefault(transcript, []).append(example)
    if len(groups) < 2:
        raise ValueError("need at least 2 distinct transcripts so validation tests unseen phrases")

    ordered = sorted(groups, key=lambda text: hashlib.sha256(
        f"{seed}:{text}".encode("utf-8")).digest())
    validation_texts = {text for text in ordered if int.from_bytes(
        hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()[:4], "big") % 5 == 0}
    if not validation_texts:
        validation_texts.add(ordered[0])
    if len(validation_texts) == len(ordered):
        validation_texts.remove(ordered[-1])

    training = [example for text, rows in groups.items() if text not in validation_texts for example in rows]
    validation = [example for text, rows in groups.items() if text in validation_texts for example in rows]
    return training, validation


def validation_improved(before: float, after: float) -> bool:
    """Reject NaN/inf and regressions; a tie is not evidence of learning."""
    return bool(np.isfinite(before) and np.isfinite(after) and after < before)


def train(
    checkpoint: Path,
    epochs: int = 30,
    batch_size: int = 4,
    seed: int = 42,
    manifest: Path | None = None,
    device_name: str | None = None,
) -> tuple[float, float]:
    examples = load_examples(manifest)
    if len(examples) < 5:
        raise ValueError(f"need at least 5 labeled clips for a train/validation split; found {len(examples)}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    training, validation = split_by_transcript(examples, seed)
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device_name)
    model = CharacterSpeechModel()
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload.get("format_version") != CHECKPOINT_VERSION:
            raise ValueError("unsupported speech checkpoint version")
        model.load_state_dict(payload["model"])
    model.to(device)
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    before = character_error_rate(model, validation, device)
    for epoch in range(1, epochs + 1):
        rng.shuffle(training)
        model.train()
        losses = []
        for start in range(0, len(training), batch_size):
            batch = training[start:start + batch_size]
            specs, lengths, targets, target_lengths = collate(batch)
            logits, output_lengths = model(specs.to(device), lengths.to(device))
            if bool((target_lengths.to(output_lengths.device) > output_lengths).any()):
                logger.warning("skipping batch: a transcript is too long for its clip")
                continue
            loss = criterion(logits, targets.to(device), output_lengths, target_lengths)
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        if epoch == 1 or epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            logger.info("epoch %d/%d | CTC loss %.4f", epoch, epochs,
                        sum(losses) / max(1, len(losses)))
    after = character_error_rate(model, validation, device)
    logger.info("held-out character error rate %.1f%% -> %.1f%%", before * 100, after * 100)
    if not validation_improved(before, after):
        logger.warning("speech checkpoint not saved: held-out error did not improve; previous checkpoint is unchanged")
        return before, after
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp_checkpoint = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save({"format_version": CHECKPOINT_VERSION, "alphabet": ALPHABET,
                "model": model.cpu().state_dict()}, temp_checkpoint)
    os.replace(temp_checkpoint, checkpoint)
    logger.info("speech checkpoint saved to %s", checkpoint)
    return before, after


def load_model(checkpoint: Path, device: torch.device | None = None) -> tuple[CharacterSpeechModel, torch.device]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format_version") != CHECKPOINT_VERSION or payload.get("alphabet") != ALPHABET:
        raise ValueError("speech checkpoint metadata mismatch")
    model = CharacterSpeechModel()
    model.load_state_dict(payload["model"])
    device = device or choose_device()
    model.to(device).eval()
    return model, device


def transcribe_waveform(
    checkpoint: Path,
    waveform: np.ndarray,
    model: CharacterSpeechModel | None = None,
    device: torch.device | None = None,
) -> str:
    if model is None or device is None:
        model, device = load_model(checkpoint, device)
    assert device is not None
    spec = waveform_to_spec(waveform).unsqueeze(0)
    lengths = torch.tensor([spec.shape[-1]])
    with torch.no_grad():
        logits, output_lengths = model(spec.to(device), lengths.to(device))
    return decode_ctc(logits[:int(output_lengths[0]), 0].argmax(-1).cpu().tolist())


def transcribe_file(checkpoint: Path, audio_path: Path) -> str:
    return transcribe_waveform(checkpoint, read_wav(audio_path))


def listen(checkpoint: Path, seconds: float) -> None:
    if block_real_device_access("live microphone listening"):
        return
    import sounddevice as sd
    if not checkpoint.exists():
        raise FileNotFoundError(f"train a from-scratch speech model first: {checkpoint}")
    if input(f"Allow microphone recording for {seconds:g} seconds? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("Microphone session cancelled.")
        return
    print("Speak now.")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    print("KAIN heard:", transcribe_waveform(checkpoint, audio[:, 0]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect/train/test KAIN's from-scratch audio learner.")
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect", help="record clips and type human transcripts")
    collect_parser.add_argument("--count", type=int, default=10)
    collect_parser.add_argument("--seconds", type=float, default=4.0)
    train_parser = sub.add_parser("train", help="fit a CTC recognizer to labeled local audio")
    train_parser.add_argument("--checkpoint", type=Path, default=ROOT / "phase0_audio.pt")
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--manifest", type=Path, default=MANIFEST)
    train_parser.add_argument("--device", default=None, help="cpu / cuda / xpu (default: auto)")
    listen_parser = sub.add_parser("listen", help="transcribe a live microphone clip")
    listen_parser.add_argument("--checkpoint", type=Path, default=ROOT / "phase0_audio.pt")
    listen_parser.add_argument("--seconds", type=float, default=4.0)
    file_parser = sub.add_parser("transcribe", help="transcribe a WAV file")
    file_parser.add_argument("--checkpoint", type=Path, default=ROOT / "phase0_audio.pt")
    file_parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "collect":
        collect_lessons(args.count, args.seconds)
    elif args.command == "train":
        train(args.checkpoint, args.epochs, args.batch_size, manifest=args.manifest,
              device_name=args.device)
    elif args.command == "listen":
        listen(args.checkpoint, args.seconds)
    else:
        print("KAIN heard:", transcribe_file(args.checkpoint, args.audio))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
