"""Smoke-run mock control policies without real devices."""

from simulation.sim_env import SimEnv


def run_demo(steps: int = 5) -> dict:
    env = SimEnv()
    for index in range(max(0, min(steps, 100))):
        env.step({"x": (index + 1) / 100, "y": 0.0, "z": 0.1})
    return {"steps": env.steps, "position": env.state.position, "mock": True}

