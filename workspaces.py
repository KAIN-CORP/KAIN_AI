"""PART 2: Internal Workspaces (Browser, Terminal, Code) + Tool Router.

All three workspaces run strictly inside KAIN without launching external
Chrome, CMD, or VS Code windows.
"""

from __future__ import annotations

import base64
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
SANDBOX_DIR = ROOT / "workspace_sandbox"
CODE_DIR = ROOT / "workspace"
SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
CODE_DIR.mkdir(parents=True, exist_ok=True)

# Dangerous shell patterns blocked unless explicitly confirmed by the user
DANGEROUS_CMD_RE = re.compile(
    r"(\bformat\s+[a-z]:|"
    r"\bdel\s+/[sqf].*(\\windows|\\system32|c:\\)|"
    r"\brd\s+/s.*(\\windows|\\system32|c:\\)|"
    r"\breg\s+(add|delete|import)\b|"
    r"\bshutdown\b|"
    r"\bbcdedit\b|"
    r"\bdiskpart\b)",
    re.IGNORECASE,
)


class BrowserPanel:
    """Embedded Playwright browser controlled by KAIN (no external Chrome)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pw = None
        self._browser = None
        self._page = None
        self.last_url = ""

    def _ensure_page(self):
        if self._page is not None:
            return self._page
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        self._page = self._browser.new_page(viewport={"width": 1024, "height": 680})
        return self._page

    def _snapshot(self, page) -> Dict[str, Any]:
        shot_bytes = page.screenshot(type="png")
        b64 = base64.b64encode(shot_bytes).decode("ascii")
        text = page.inner_text("body")[:4000] if page.locator("body").count() else ""
        return {
            "ok": True,
            "url": page.url,
            "title": page.title(),
            "text": text.strip(),
            "screenshot_b64": b64,
        }

    def open_url(self, url: str) -> Dict[str, Any]:
        with self._lock:
            try:
                page = self._ensure_page()
                target = url if re.match(r"^(https?|file)://|^data:", url, re.I) else f"https://{url}"
                page.goto(target, timeout=15000, wait_until="domcontentloaded")
                self.last_url = page.url
                return self._snapshot(page)
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def click(self, selector: str) -> Dict[str, Any]:
        with self._lock:
            try:
                page = self._ensure_page()
                page.click(selector, timeout=8000)
                return self._snapshot(page)
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def type_text(self, selector: str, text: str) -> Dict[str, Any]:
        with self._lock:
            try:
                page = self._ensure_page()
                page.fill(selector, text, timeout=8000)
                return self._snapshot(page)
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def scroll(self, dy: int = 500) -> Dict[str, Any]:
        with self._lock:
            try:
                page = self._ensure_page()
                page.mouse.wheel(0, dy)
                return self._snapshot(page)
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def read_text(self) -> Dict[str, Any]:
        with self._lock:
            try:
                page = self._ensure_page()
                return self._snapshot(page)
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def screenshot(self, save_path: Optional[Path] = None) -> Dict[str, Any]:
        with self._lock:
            try:
                page = self._ensure_page()
                res = self._snapshot(page)
                if save_path:
                    Path(save_path).write_bytes(base64.b64decode(res["screenshot_b64"]))
                    res["saved_to"] = str(save_path)
                return res
            except Exception as e:
                return {"ok": False, "error": str(e)}

    def close(self) -> None:
        with self._lock:
            try:
                if self._browser:
                    self._browser.close()
                if self._pw:
                    self._pw.stop()
            except Exception:
                pass
            self._page = None
            self._browser = None
            self._pw = None


class TerminalPanel:
    """Sandbox shell panel with live output streaming, history, and safety block."""

    def __init__(self, sandbox_dir: Path = SANDBOX_DIR) -> None:
        self.cwd = sandbox_dir.resolve()
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict[str, Any]] = []

    def is_dangerous(self, cmd: str) -> bool:
        return bool(DANGEROUS_CMD_RE.search(cmd))

    def run(
        self,
        cmd: str,
        confirmed: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
        timeout: int = 25,
    ) -> Dict[str, Any]:
        clean = cmd.strip()
        if not clean:
            return {"ok": True, "output": "", "cwd": str(self.cwd)}

        if self.is_dangerous(clean) and not confirmed:
            return {
                "ok": False,
                "blocked": True,
                "reason": "Dangerous command blocked; user confirmation required.",
                "output": f"[BLOCKED] Dangerous command requires confirmation: {clean}",
                "cwd": str(self.cwd),
            }

        # Keep cd inside sandbox
        if clean.lower().startswith("cd "):
            target = clean[3:].strip().strip('"').strip("'")
            cand = (self.cwd / target).resolve()
            if cand.exists() and cand.is_dir():
                self.cwd = cand
                self.history.append({"cmd": clean, "code": 0})
                return {"ok": True, "output": f"cwd -> {self.cwd}", "cwd": str(self.cwd)}
            return {"ok": False, "output": f"Directory not found: {cand}", "cwd": str(self.cwd)}

        lines: List[str] = []
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", clean],
                cwd=str(self.cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line.rstrip("\r\n"))
                if on_line:
                    on_line(line)
            proc.wait(timeout=timeout)
            out = "\n".join(lines).strip()
            self.history.append({"cmd": clean, "code": proc.returncode})
            return {"ok": proc.returncode == 0, "code": proc.returncode, "output": out or "(done)", "cwd": str(self.cwd)}
        except Exception as e:
            return {"ok": False, "output": f"Terminal error: {e}", "cwd": str(self.cwd)}


class CodeWorkspace:
    """Built-in code editor + runner restricted to workspace/ folder."""

    def __init__(self, workspace_dir: Path = CODE_DIR) -> None:
        self.root = workspace_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, rel_path: str) -> Path:
        p = (self.root / rel_path.strip().lstrip("\\/")).resolve()
        if not str(p).startswith(str(self.root)):
            raise ValueError("Path escapes workspace/ sandbox")
        return p

    def write_file(self, rel_path: str, content: str) -> Dict[str, Any]:
        try:
            p = self._safe_path(rel_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return {"ok": True, "path": str(p)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def edit_file(self, rel_path: str, old_text: str, new_text: str) -> Dict[str, Any]:
        try:
            p = self._safe_path(rel_path)
            txt = p.read_text(encoding="utf-8")
            if old_text not in txt:
                return {"ok": False, "error": "Target text not found"}
            p.write_text(txt.replace(old_text, new_text), encoding="utf-8")
            return {"ok": True, "path": str(p)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def read_file(self, rel_path: str) -> Dict[str, Any]:
        try:
            p = self._safe_path(rel_path)
            if not p.exists():
                return {"ok": False, "error": f"File not found: {rel_path}"}
            return {"ok": True, "path": str(p), "content": p.read_text(encoding="utf-8", errors="replace")}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def run_file(self, rel_path: str, content: Optional[str] = None) -> Dict[str, Any]:
        try:
            if content is not None:
                w = self.write_file(rel_path, content)
                if not w["ok"]:
                    return w
            p = self._safe_path(rel_path)
            if not p.exists():
                return {"ok": False, "error": f"File not found: {rel_path}"}
            res = subprocess.run(
                [sys.executable, str(p)],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=25,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            out = (res.stdout or "") + (res.stderr or "")
            return {"ok": res.returncode == 0, "code": res.returncode, "output": out.strip()}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def test_file(self, rel_path: str) -> Dict[str, Any]:
        try:
            p = self._safe_path(rel_path)
            res = subprocess.run(
                [sys.executable, "-m", "pytest", str(p), "-q"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            out = (res.stdout or "") + (res.stderr or "")
            return {"ok": res.returncode == 0, "code": res.returncode, "output": out.strip()}
        except Exception as e:
            return {"ok": False, "error": str(e)}


def route_task(prompt: str) -> str:
    """Route a task to the right internal panel: 'browser', 'terminal', 'code', or 'none'."""
    low = prompt.lower()
    if any(k in low for k in ["http://", "https://", "browse ", "open url", "website", "webpage", "click on page", "scroll page", "read page"]):
        return "browser"
    if any(k in low for k in ["run command", "terminal", "powershell", "shell ", "pip ", "dir ", "ls "]):
        return "terminal"
    if any(k in low for k in ["write code", "python script", "edit code", "run code", "pytest", "code workspace", "create script"]):
        return "code"
    return "none"
