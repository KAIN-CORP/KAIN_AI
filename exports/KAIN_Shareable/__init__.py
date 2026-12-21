"""Autonomous self-learning neural "Brain" (pure PyTorch, no external LLM services)."""

from .core import AutonomousBrain, FeedReport, StepMetrics
from .memory import (
    ContinualLRScheduler,
    IntakeBuffer,
    IntakeItem,
    LossEngine,
    RehearsalSampler,
    ReplayBuffer,
    TrainConfig,
    chunk_tokens,
    collate_windows,
)
from .network import PRESETS, BrainConfig, BrainNetwork
from .streaming import expand_paths, iter_file_segments, iter_text_segments
from .tokenizer import DynamicTokenizer

__all__ = [
    "AutonomousBrain",
    "BrainConfig",
    "BrainNetwork",
    "PRESETS",
    "ContinualLRScheduler",
    "DynamicTokenizer",
    "FeedReport",
    "IntakeBuffer",
    "IntakeItem",
    "LossEngine",
    "RehearsalSampler",
    "ReplayBuffer",
    "StepMetrics",
    "TrainConfig",
    "chunk_tokens",
    "collate_windows",
    "expand_paths",
    "iter_file_segments",
    "iter_text_segments",
]
