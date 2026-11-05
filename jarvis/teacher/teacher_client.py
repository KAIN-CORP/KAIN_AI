"""OpenAI-compatible and Ollama teacher clients. Secrets are never logged."""

from __future__ import annotations

import json
import os
import time
from urllib.request import Request, urlopen


TEACHER_BASE_URL = ""  # Optional one-time local edit; .env takes priority.
TEACHER_API_KEY = ""  # Prefer TEACHER_API_KEY in .env.
TEACHER_MODEL = ""


class TeacherError(RuntimeError):
    pass


def load_env(path: str = ".env") -> dict[str, str]:
    """Load simple KEY=VALUE lines without printing their contents."""
    values: dict[str, str] = {}
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"\'')
    except FileNotFoundError:
        pass
    return values


class TeacherClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", backend: str = "openai_compatible",
                 timeout: int = 60, max_calls: int = 2000, requests_per_minute: int = 10,
                 max_cost: float = 0.0, cost_per_1k_tokens: float | None = None,
                 free_tier_only: bool = True) -> None:
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.backend, self.timeout, self.max_calls = backend, timeout, max_calls
        self.calls = 0
        self.requests_per_minute = max(1, requests_per_minute)
        self.call_times: list[float] = []
        self.max_cost, self.cost_per_1k_tokens = max_cost, cost_per_1k_tokens
        self.free_tier_only, self.estimated_cost = free_tier_only, 0.0
        if not self.base_url or not self.model:
            raise TeacherError("Set the teacher URL and model in configs/teacher.yaml or .env.")
        if backend != "ollama" and not api_key:
            raise TeacherError("Set TEACHER_API_KEY in .env for the hosted teacher.")
        if backend != "ollama" and cost_per_1k_tokens is None:
            raise TeacherError("Set a verified per-1,000-token cost in configs/teacher.yaml; use 0 only for a provider you verified is free.")
        if max_cost < 0 or (cost_per_1k_tokens is not None and cost_per_1k_tokens < 0):
            raise TeacherError("Cost limits cannot be negative.")

    def complete(self, prompt: str, temperature: float = 0.2) -> str:
        if self.calls >= self.max_calls:
            raise TeacherError("The configured teacher call limit has been reached.")
        now = time.monotonic()
        self.call_times = [stamp for stamp in self.call_times if now - stamp < 60]
        if len(self.call_times) >= self.requests_per_minute:
            time.sleep(max(0.0, 60 - (now - self.call_times[0])))
            self.call_times = [stamp for stamp in self.call_times if time.monotonic() - stamp < 60]
        if self.backend == "ollama":
            url = self.base_url + "/api/generate"
            payload = {"model": self.model, "prompt": prompt, "stream": False,
                       "options": {"temperature": temperature}}
            headers = {"Content-Type": "application/json"}
        else:
            if not self.free_tier_only and self.cost_per_1k_tokens is None:
                raise TeacherError("Set a cost estimate per 1,000 tokens before using a paid API provider.")
            if self.cost_per_1k_tokens is not None:
                estimated_request = ((len(prompt) / 4 + 512) / 1000) * self.cost_per_1k_tokens
                if self.estimated_cost + estimated_request > self.max_cost:
                    raise TeacherError("The configured Engineer API cost cap would be exceeded; no request was sent.")
            url = self.base_url + "/v1/chat/completions"
            payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": temperature, "max_tokens": 512}
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        self.calls += 1
        self.call_times.append(time.monotonic())
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            if self.backend != "ollama" and self.cost_per_1k_tokens is not None:
                usage = body.get("usage", {})
                token_count = usage.get("total_tokens", max(1, int(len(prompt) / 4 * 2)))
                self.estimated_cost += token_count / 1000 * self.cost_per_1k_tokens
                if self.estimated_cost > self.max_cost:
                    raise TeacherError("The reported usage exceeded the configured cost cap. Stop further requests.")
            return body["response"] if self.backend == "ollama" else body["choices"][0]["message"]["content"]
        except Exception as exc:
            raise TeacherError(f"Teacher request failed ({type(exc).__name__}). Check the URL, model, and connection.") from None


def configured_client(role: str, project_dir: str = ".", max_calls: int = 2000) -> TeacherClient:
    """Build the named teacher role from config plus .env and edit-once fallback."""
    from pathlib import Path
    from common.config import load_config

    config = load_config(Path(project_dir) / "configs" / "teacher.yaml")
    role_config = config[role]
    env = load_env(str(Path(project_dir) / ".env"))
    if role == "data_teacher":
        backend = role_config.get("backend", "ollama")
        if not config.get("allow_training_on_outputs", False) and backend != "ollama":
            raise TeacherError("Training data may only come from the open-weight local Ollama teacher unless allow_training_on_outputs is enabled.")
        url = role_config.get("base_url", "")
        model = role_config.get("model", "")
        key = ""
        if backend != "ollama":
            url = env.get("DATA_TEACHER_BASE_URL") or env.get("TEACHER_BASE_URL") or url
            model = env.get("DATA_TEACHER_MODEL") or env.get("TEACHER_MODEL") or model
            key = env.get("DATA_TEACHER_API_KEY") or env.get("TEACHER_API_KEY", "")
        return TeacherClient(url, model, key, backend=backend, max_calls=max_calls,
                             max_cost=config.get("max_cost", 0.0),
                             cost_per_1k_tokens=role_config.get("cost_per_1k_tokens"),
                             free_tier_only=role_config.get("free_tier_only", True))
    url = env.get("ENGINEER_BASE_URL") or env.get("TEACHER_BASE_URL") or role_config.get("base_url") or TEACHER_BASE_URL
    key = env.get("ENGINEER_API_KEY") or env.get("TEACHER_API_KEY") or os.getenv("TEACHER_API_KEY") or TEACHER_API_KEY
    model = env.get("ENGINEER_MODEL") or env.get("TEACHER_MODEL") or role_config.get("model") or TEACHER_MODEL
    return TeacherClient(url, model, key, role_config.get("backend", "openai_compatible"), max_calls=max_calls,
                         max_cost=config.get("max_cost", 0.0),
                         cost_per_1k_tokens=role_config.get("cost_per_1k_tokens"),
                         free_tier_only=role_config.get("free_tier_only", True))

