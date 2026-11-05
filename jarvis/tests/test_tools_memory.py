from pathlib import Path
import tempfile
import unittest

from memory.long_term import LongTermMemory
from memory.short_term import ShortTermMemory
from safety.permissions import ActionRequest, SafetyGate, SafetyDenied
from tools.code_runner import UnsafeCodeError, run_code
from tools.tool_registry import Tool, ToolRegistry, UnknownToolError


class ToolAndMemoryTests(unittest.TestCase):
    def test_tool_allowlist_schema_and_permission_gate(self) -> None:
        gate = SafetyGate(Path.cwd(), lambda: False, confirm=lambda _message: True)
        registry = ToolRegistry(gate)
        registry.register(Tool("sum", "add", {"required": ["a"], "properties": {"a": {"type": "number"}}},
                               lambda a: a + 1, 1))
        self.assertEqual(registry.call("sum", {"a": 4}), 5)
        with self.assertRaises(UnknownToolError):
            registry.call("unknown", {})
        with self.assertRaises(ValueError):
            registry.call("sum", {"unexpected": 3})
        registry.register(Tool("status", "read status", {"properties": {}}, lambda: "ok", 0, action_type="read"))
        self.assertEqual(registry.call("status", {}), "ok")

    def test_memory_is_bounded_and_persistent(self) -> None:
        short = ShortTermMemory(2)
        for value in ("a", "b", "c"):
            short.add("user", value)
        self.assertEqual([item["text"] for item in short.get()], ["b", "c"])
        with tempfile.TemporaryDirectory() as tmp:
            memory = LongTermMemory(Path(tmp) / "memory.db")
            memory.add("the lamp is in the kitchen")
            self.assertIn("lamp", memory.search("lamp kitchen")[0])

    def test_code_runner_allows_small_print_and_rejects_import(self) -> None:
        self.assertEqual(run_code("print(2 + 3)"), "5")
        with self.assertRaises(UnsafeCodeError):
            run_code("import os")

    def test_file_tool_cannot_read_secrets_or_write_outside_its_output_folders(self) -> None:
        from tools.files import WorkspaceFiles
        from safety.permissions import SafetyDenied
        gate = SafetyGate(Path.cwd(), lambda: False, confirm=lambda _message: True)
        files = WorkspaceFiles(gate)
        with self.assertRaises(SafetyDenied):
            files.read_text(".env")
        with self.assertRaises(SafetyDenied):
            files.write_text("drivers/unsafe.yaml", "{}")

    def test_web_search_mock_is_safety_gated_without_network(self) -> None:
        from tools.web_search import search
        gate = SafetyGate(Path.cwd(), lambda: False)
        self.assertEqual(search("weather", gate)[0]["title"], "Search mock mode")


if __name__ == "__main__":
    unittest.main()
