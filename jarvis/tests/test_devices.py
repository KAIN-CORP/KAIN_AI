import json
from pathlib import Path
import tempfile
import unittest

from device_registry.driver import DeviceDriver
from device_registry.registry import DeviceRegistry
from safety.permissions import SafetyDenied, SafetyGate
from simulation.train_in_sim import run_demo
from bodies.cube_solver.simulation import CubeSimulation


class DeviceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.gate = SafetyGate(self.root, lambda: False, confirm=lambda _message: True)

    def test_declared_bulb_driver_and_ranges(self) -> None:
        profile = DeviceRegistry(self.root / "drivers").get("smart_bulb")
        driver = DeviceDriver(profile, self.gate, mock=True)
        self.assertEqual(driver.execute("set_brightness", brightness=40)["status"], "dry_run")
        with self.assertRaises(Exception):
            driver.execute("set_brightness", brightness=150)

    def test_unknown_robot_needs_physical_approval(self) -> None:
        profile = DeviceRegistry(self.root / "drivers").get("robot_arm")
        driver = DeviceDriver(profile, self.gate, mock=True)
        with self.assertRaises(SafetyDenied):
            driver.execute("move", x=0.1, y=0.1, z=0.2, speed_mps=0.1, force_newtons=1.0)
        self.gate.confirm = lambda _message: True
        self.assertEqual(driver.execute("move", human_approved=True, physical_presence=True,
                                        x=0.1, y=0.1, z=0.2, speed_mps=0.1,
                                        force_newtons=1.0)["status"], "dry_run")

    def test_simulation_stays_mock(self) -> None:
        result = run_demo(4)
        self.assertEqual(result["steps"], 4)
        self.assertTrue(result["mock"])

    def test_controller_requires_explicit_fast_loop_rate_limit(self) -> None:
        from control.controller import Controller
        from safety.kill_switch import KillSwitch
        with self.assertRaises(ValueError):
            Controller(KillSwitch(self.root / "data" / "STOP"), self.gate, max_hz=100)

    def test_cube_scramble_can_be_solved_in_simulation(self) -> None:
        cube = CubeSimulation()
        cube.apply_moves(["R", "U", "F"])
        self.assertEqual(len(cube.facelets), 54)
        solution = cube.solve()
        cube.apply_moves(solution)
        self.assertEqual(cube.facelets, "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB")


if __name__ == "__main__":
    unittest.main()
