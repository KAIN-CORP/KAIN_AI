"""Workspace-scoped file operations; paths cannot escape the project root."""

from pathlib import Path

from safety.permissions import ActionRequest, SafetyDenied, SafetyGate


class WorkspaceFiles:
    def __init__(self, gate: SafetyGate) -> None:
        self.gate = gate

    def read_text(self, relative_path: str, max_chars: int = 10000) -> str:
        self.gate.authorize(ActionRequest("workspace_files", "read", permission_level=0))
        path = self.gate.workspace_path(relative_path)
        parts = path.relative_to(self.gate.workspace).parts
        if path.name.lower() == ".env" or ".git" in parts or "checkpoints" in parts or "safety" in parts:
            raise SafetyDenied("This protected project file is not available to the file tool.")
        if path == self.gate.workspace / "data" / "STOP":
            raise SafetyDenied("The emergency stop flag is not available to the file tool.")
        if not path.is_file():
            raise FileNotFoundError("File does not exist in the workspace.")
        return path.read_text(encoding="utf-8", errors="replace")[:max(0, min(max_chars, 100000))]

    def write_text(self, relative_path: str, content: str) -> None:
        self.gate.authorize(ActionRequest("workspace_files", "write", permission_level=2))
        path = self.gate.workspace_path(relative_path)
        safety_root = (self.gate.workspace / "safety").resolve()
        if path == safety_root or safety_root in path.parents:
            raise SafetyDenied("Tools cannot write to safety policy files.")
        allowed_roots = [(self.gate.workspace / "data" / "agent_output").resolve(),
                         (self.gate.workspace / "reports" / "assistant_notes").resolve()]
        if not any(path == root or root in path.parents for root in allowed_roots):
            raise SafetyDenied("The file tool can write only to data/agent_output or reports/assistant_notes.")
        if path == self.gate.workspace / "data" / "STOP":
            raise SafetyDenied("The file tool cannot change the emergency stop flag.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content[:100000], encoding="utf-8")

