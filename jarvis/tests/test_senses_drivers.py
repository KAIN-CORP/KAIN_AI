import json
from pathlib import Path
import tempfile
import unittest

from driver_generator.approve import approve
from driver_generator.write_driver import write_driver
from senses.listen import transcribe
from senses.speak import speak
from senses.vision import inspect_image


class OptionalSenseAndDriverTests(unittest.TestCase):
    def test_senses_have_working_mock_modes(self) -> None:
        self.assertIn("mock", transcribe())
        self.assertEqual(speak("hello"), "hello")
        self.assertEqual(inspect_image()["status"], "mock")

    def test_generated_driver_stays_inactive_until_human_approves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft = write_driver("test_device", "wifi_http", {"on": {"parameters": {}}}, root / "generated")
            self.assertFalse(json.loads(draft.read_text(encoding="utf-8"))["active"])
            from device_registry.driver import DeviceDriver
            from safety.permissions import SafetyGate
            with self.assertRaises(PermissionError):
                DeviceDriver(json.loads(draft.read_text(encoding="utf-8")), SafetyGate(root, lambda: False))
            with self.assertRaises(PermissionError):
                approve(draft, root / "drivers", input_fn=lambda _message: "no")
            target = approve(draft, root / "drivers", input_fn=lambda _message: "ACTIVATE test_device")
            self.assertTrue(json.loads(target.read_text(encoding="utf-8"))["active"])


if __name__ == "__main__":
    unittest.main()
