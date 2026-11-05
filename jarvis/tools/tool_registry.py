"""Strict allow-list for tool calls with schema and safety enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from safety.permissions import ActionRequest, SafetyGate


class UnknownToolError(KeyError):
    pass


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    function: Callable[..., Any]
    permission_level: int
    category: str = "ordinary"
    action_type: str = "execute"


class ToolRegistry:
    def __init__(self, gate: SafetyGate) -> None:
        self.gate = gate
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self.tools[tool.name] = tool

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        tool = self.tools.get(name)
        if tool is None:
            raise UnknownToolError(f"Unknown tool: {name}")
        required = tool.schema.get("required", [])
        properties = tool.schema.get("properties", {})
        if not isinstance(arguments, dict) or any(key not in arguments for key in required):
            raise ValueError("Tool arguments are missing required fields.")
        if any(key not in properties for key in arguments):
            raise ValueError("Tool arguments contain an unknown field.")
        for key, value in arguments.items():
            rule = properties[key]
            expected = rule.get("type")
            if expected == "string" and not isinstance(value, str):
                raise ValueError(f"{key} must be text.")
            if expected == "number" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
                raise ValueError(f"{key} must be a number.")
            if expected == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"{key} must be a whole number.")
            if expected == "boolean" and not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false.")
            if expected == "array" and not isinstance(value, list):
                raise ValueError(f"{key} must be a list.")
            if expected == "object" and not isinstance(value, dict):
                raise ValueError(f"{key} must be an object.")
            if expected in {"number", "integer"}:
                if "minimum" in rule and value < rule["minimum"]:
                    raise ValueError(f"{key} is below its minimum.")
                if "maximum" in rule and value > rule["maximum"]:
                    raise ValueError(f"{key} is above its maximum.")
            if "enum" in rule and value not in rule["enum"]:
                raise ValueError(f"{key} is not an allowed value.")
        self.gate.authorize(ActionRequest(tool.name, tool.action_type, tool.permission_level, tool.category))
        return tool.function(**arguments)

