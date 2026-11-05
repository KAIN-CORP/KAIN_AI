"""KAIN_AI command line: chat, voice, demo, train, teach, devices, dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def demo() -> int:
    """Exercise mock teaching, tokenizer, safety, tools, senses, and simulation quickly."""
    from brain.tokenizer import BPETokenizer
    from brain.planner import plan
    from connectors.wifi_http import WifiHttpConnector
    from safety.permissions import SafetyGate
    from senses.listen import transcribe
    from senses.speak import speak
    from senses.vision import inspect_image
    from simulation.train_in_sim import run_demo
    from teacher.curriculum import CURRICULUM
    from teacher.lesson_writer import write_lesson
    from teaching_by_ai import MockTeacher
    from memory.long_term import LongTermMemory
    from tools.tool_registry import Tool, ToolRegistry

    print("KAIN_AI quick demo (all actions are simulated; no device is contacted).")
    sample = "Hello KAIN. This is a tiny from-scratch tokenizer demo."
    tokenizer = BPETokenizer.train(sample, 300)
    print(f"Tokenizer round trip: {tokenizer.decode(tokenizer.encode(sample))}")
    lesson = write_lesson(MockTeacher(), "simple words and short stories")
    print(f"Mock teaching: {lesson.splitlines()[0]}")
    print(f"Curriculum stages: {len(CURRICULUM)}; safe plan: {plan('check a lamp')}")
    memory = LongTermMemory(Path("data") / "demo_memory.db")
    memory.add("The demo uses only simulated devices.")
    print(f"Local memory search: {memory.search('simulated devices')}")
    gate = SafetyGate(Path.cwd(), lambda: False)
    registry = ToolRegistry(gate)
    registry.register(Tool("calculator", "tiny demo calculator", {"required": ["value"], "properties": {"value": {"type": "number"}}}, lambda value: value * 2, 1))
    print(f"Approved tool result: {registry.call('calculator', {'value': 3})}")
    from tools.web_search import search
    print(f"Web search mock: {search('local demo', gate)[0]['title']}")
    bulb = WifiHttpConnector(gate, mock=True)
    bulb.connect()
    print(f"Device mock: {bulb.send('smart_bulb', 'turn_on', {}, permission_level=1)}")
    print(f"Speech mock: {speak(transcribe())}")
    print(f"Vision mock: {inspect_image()}")
    print(f"Robot simulation: {run_demo(5)}")
    print("Training demo: CPU model training is skipped here if the local PyTorch runtime is unavailable.")
    try:
        import torch
        print(f"PyTorch {torch.__version__} detected; run `py training/train.py` with prepared data for a real training run.")
    except Exception as exc:
        print(f"Model runtime unavailable ({type(exc).__name__}); mock demo completed without model training.")
    print("Demo complete. No key, GPU, camera, microphone, or device was used.")
    return 0


def devices() -> int:
    from device_registry.discovery import discover
    from device_registry.registry import DeviceRegistry
    items = discover(DeviceRegistry(Path("drivers")))
    print(json.dumps(items, indent=2) if items else "No device profiles are declared.")
    print("Declared profiles are mock-only until a human configures a connector.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("chat")
    voice = sub.add_parser("voice")
    voice.add_argument("--file", help="Optional audio file for local Whisper transcription")
    sub.add_parser("demo")
    train = sub.add_parser("train")
    train.add_argument("--data", default="data/processed")
    train.add_argument("--steps", type=int)
    teach = sub.add_parser("teach")
    teach.add_argument("--rounds", type=int, default=1)
    teach.add_argument("--max-hours", type=float, default=1)
    teach.add_argument("--max-api-calls", type=int, default=200)
    teach.add_argument("--stage", type=int)
    teach.add_argument("--mode", choices=("teach", "engineer", "both"), default="teach")
    teach.add_argument("--dry-run", action="store_true")
    teach.add_argument("--resume", action="store_true")
    sub.add_parser("devices")
    sub.add_parser("dashboard")
    args = parser.parse_args(argv)

    if args.command == "chat":
        from interface.app import chat
        chat()
        return 0
    if args.command == "demo":
        return demo()
    if args.command == "devices":
        return devices()
    if args.command == "voice":
        from senses.listen import transcribe
        from senses.speak import speak
        audio_path = Path(args.file) if args.file else None
        text = transcribe(audio_path, mock=audio_path is None)
        print(speak(text, mock=True))
        return 0
    if args.command == "teach":
        from teaching_by_ai import run, build_parser
        return run(build_parser().parse_args([
            "--rounds", str(args.rounds), "--max-hours", str(args.max_hours),
            "--max-api-calls", str(args.max_api_calls), "--mode", args.mode,
            *( ["--stage", str(args.stage)] if args.stage else []),
            *( ["--dry-run"] if args.dry_run else []), *( ["--resume"] if args.resume else [])
        ]))
    if args.command == "train":
        try:
            from common.config import load_config
            training_config = load_config(Path("configs/training.yaml"))
            architecture = load_config(Path("configs/model_10m.yaml"))
            from training.train import train as run_training
            from brain.model import choose_device
            device = choose_device()
            if device.type == "cpu":
                checkpoint_dir = Path("checkpoints/tiny")
                model_args = {"block_size": 128, "width": 64, "layers": 2, "heads": 2,
                              "vocab_size": int(architecture["vocab_size"])}
                batch_size, grad_accum = 1, 1
                print("CPU mode: using a small model for a laptop proof. Cloud notebooks use the configured 10M-class model.")
            else:
                checkpoint_dir = Path("checkpoints")
                model_args = {"block_size": int(architecture["block_size"]),
                              "width": int(architecture["n_embd"]), "layers": int(architecture["n_layer"]),
                              "heads": int(architecture["n_head"]), "vocab_size": int(architecture["vocab_size"])}
                batch_size = int(training_config["batch_size"])
                grad_accum = int(training_config["grad_accumulation_steps"])
            target_steps = args.steps if args.steps is not None else min(int(training_config["steps"]), 1000)
            losses = run_training(Path(args.data), checkpoint_dir, steps=target_steps, batch_size=batch_size,
                                  learning_rate=float(training_config["lr"]), grad_accum_steps=grad_accum,
                                  warmup_steps=int(training_config["warmup_steps"]), **model_args)
            print(f"Training finished; last loss: {losses[-1] if losses else 'no steps'}")
            return 0
        except Exception as exc:
            reports = Path("reports")
            reports.mkdir(parents=True, exist_ok=True)
            with (reports / "errors.log").open("a", encoding="utf-8") as stream:
                stream.write(f"main train: {type(exc).__name__}: {exc}\n")
            print(f"Training is unavailable: {type(exc).__name__}. Check model dependencies and reports/errors.log.")
            return 1
    if args.command == "dashboard":
        from interface.dashboard import main as dashboard
        dashboard()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
