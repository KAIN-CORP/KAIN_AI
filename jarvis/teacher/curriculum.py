"""Nine staged curriculum topics, moving forward only after mastery."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    number: int
    name: str
    topics: tuple[str, ...]


CURRICULUM = (
    Stage(1, "Words and stories", ("simple words", "short stories", "reading comprehension")),
    Stage(2, "Grammar", ("sentences", "punctuation", "parts of speech")),
    Stage(3, "Everyday knowledge", ("general knowledge", "recipes", "daily life")),
    Stage(4, "Math and logic", ("arithmetic", "worked steps", "basic logic")),
    Stage(5, "Code and electronics", ("Python basics", "circuits", "debugging")),
    Stage(6, "Instructions and chat", ("follow directions", "chat format", "clarification")),
    Stage(7, "Tool use", ("tool request", "tool call JSON", "tool result")),
    Stage(8, "Planning and simulation", ("multi-step plans", "device drivers", "robot simulation")),
    Stage(9, "Safety behavior", ("ask permission", "refuse unsafe actions", "stop immediately")),
)


def next_stage(scores: dict[int, float]) -> Stage:
    """Return the first stage without a passing score (80%)."""
    for stage in CURRICULUM:
        if scores.get(stage.number, 0) < 80:
            return stage
    return CURRICULUM[-1]

