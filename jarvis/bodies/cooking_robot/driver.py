"""Mock cooking robot driver; temperature and speed are clamped."""

from safety.permissions import SafetyGate


class CookingRobot:
    def __init__(self) -> None:
        self.stopped = False
        self.state = {"temperature_c": 20.0, "mixer_speed": 0.0}

    def execute(self, temperature_c: float = 20.0, mixer_speed: float = 0.0) -> dict:
        if self.stopped:
            return {"status": "stopped", **self.state}
        SafetyGate.check_range("temperature_c", temperature_c, 0, 100)
        SafetyGate.check_range("mixer_speed", mixer_speed, 0, 1)
        self.state.update(temperature_c=temperature_c, mixer_speed=mixer_speed)
        return {"status": "simulated", **self.state}

    def stop(self) -> None:
        self.stopped = True

