"""Small mock environment for safe repeatable device-control demos."""

from dataclasses import dataclass


@dataclass
class SimState:
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stopped: bool = False


class SimEnv:
    def __init__(self) -> None:
        self.state = SimState()
        self.steps = 0

    def step(self, action: dict[str, float]) -> SimState:
        if self.state.stopped:
            return self.state
        self.state.position = tuple(float(action.get(axis, current)) for axis, current in zip("xyz", self.state.position))
        self.steps += 1
        return self.state

    def stop(self) -> None:
        self.state.stopped = True

