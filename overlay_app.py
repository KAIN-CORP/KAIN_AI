"""PART 1: Transparent Always-on-Top Frameless Overlay Host for KAIN.

Hosts overlay_ui/ai-overlay.html in PyWebView with transparent desktop pass-through,
wiring Listening / Thinking / Responding / Training states to core.py,
workspaces.py, system_commands.py, training_loop.py, and sensory_control.py.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import webview

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import AutonomousBrain
from system_commands import execute_intent
from training_loop import TrainingLoop
from workspaces import BrowserPanel, CodeWorkspace, TerminalPanel, route_task
import sensory_control as sc

UI_PATH = ROOT / "overlay_ui" / "ai-overlay.html"
CHECKPOINT_PATH = ROOT / "kain_checkpoint.pt"


class OverlayController:
    """Connects the PyWebView overlay UI to KAIN's PyTorch brain and tools."""

    def __init__(self, load_brain: bool = True) -> None:
        self.window: Optional[webview.Window] = None
        self.browser = BrowserPanel()
        self.terminal = TerminalPanel()
        self.code_ws = CodeWorkspace()
        self.brain: Optional[AutonomousBrain] = None
        if load_brain:
            if CHECKPOINT_PATH.exists():
                self.brain = AutonomousBrain.from_checkpoint(str(CHECKPOINT_PATH))
            else:
                self.brain = AutonomousBrain.from_preset("tiny")

        self.trainer = TrainingLoop(
            brain=self.brain,
            browser=self.browser,
            code_ws=self.code_ws,
            on_state=self.set_state,
            on_log=lambda m: self.append_transcript(f"\n{m}"),
        )
        self._pending_permits: Dict[str, Callable[[], Dict[str, Any]]] = {}
        self._mic_active = False

    def _eval(self, js: str) -> None:
        if self.window:
            try:
                self.window.evaluate_js(js)
            except Exception:
                pass

    def set_state(self, state: str) -> None:
        self._eval(f"window.setOverlayState && window.setOverlayState({json.dumps(state)})")

    def set_transcript(self, text: str) -> None:
        self._eval(f"window.setTranscript && window.setTranscript({json.dumps(text)})")

    def append_transcript(self, chunk: str) -> None:
        self._eval(f"window.appendTranscript && window.appendTranscript({json.dumps(chunk)})")

    def request_permit(self, desc: str, fn: Callable[[], Dict[str, Any]]) -> None:
        pid = str(uuid.uuid4())[:8]
        self._pending_permits[pid] = fn
        self._eval(f"window.showPermit && window.showPermit({json.dumps(pid)}, {json.dumps(desc)})")

    def resolve_permit(self, pid: str, allowed: bool) -> Dict[str, Any]:
        fn = self._pending_permits.pop(pid, None)
        if not fn:
            return {"ok": False, "message": "No pending request."}
        if not allowed:
            self.append_transcript("Permission denied.")
            self.set_state("standby")
            return {"ok": False, "message": "Denied by user."}

        def _run():
            self.set_state("thinking")
            res = fn()
            self.set_state("responding")
            self.append_transcript(res.get("message", str(res)))
            self.set_state("standby")

        threading.Thread(target=_run, daemon=True).start()
        return {"ok": True}

    def handle_prompt(self, text: str, attached: str = "") -> Dict[str, Any]:
        clean = text.strip()
        low = clean.lower()

        # PART 4: Train / Stop Training
        if low == "train" or low.startswith("train "):
            topic = clean[5:].strip()
            if topic:
                self.trainer.add_interest(topic)
            res = self.trainer.start()
            self.append_transcript(res["message"])
            return res
        if low in {"stop training", "stop train"}:
            res = self.trainer.stop()
            self.append_transcript(res["message"])
            return res

        # Extra Sensory & Mouse/Keyboard Controls (always under permit)
        if "recognize my face" in low:
            self.request_permit("Use camera to recognize your face?", lambda: sc.recognize_face("boss", confirmed=True))
            return {"ok": True, "needs_permit": True}
        if "enroll my face" in low or "save my face" in low:
            self.request_permit("Capture and save your face profile?", lambda: sc.enroll_face("boss", confirmed=True))
            return {"ok": True, "needs_permit": True}
        if "take photo" in low or "capture photo" in low:
            self.request_permit("Access camera to take a photo?", lambda: sc.capture_photo(confirmed=True))
            return {"ok": True, "needs_permit": True}
        if "record video" in low:
            self.request_permit("Access camera to record video?", lambda: sc.record_camera_video(4.0, confirmed=True))
            return {"ok": True, "needs_permit": True}
        if "record my voice" in low or "record audio" in low:
            self.request_permit("Access microphone to record audio?", lambda: sc.record_audio(3.0, confirmed=True))
            return {"ok": True, "needs_permit": True}
        if "enroll my voice" in low or "save my voice" in low:
            self.request_permit("Record and save your voice profile?", lambda: sc.enroll_voice("boss", 3.0, confirmed=True))
            return {"ok": True, "needs_permit": True}
        if "recognize my voice" in low:
            self.request_permit("Use microphone to recognize your voice?", lambda: sc.recognize_voice("boss", 2.5, confirmed=True))
            return {"ok": True, "needs_permit": True}

        # PART 3: System Commands
        if "system status" in low:
            res = execute_intent("system_status")
            self.set_state("responding")
            self.append_transcript(res["message"])
            self.set_state("standby")
            return res
        if low.startswith("open "):
            target = clean[5:].strip()
            res = execute_intent("open_app", {"name": target})
            self.set_state("responding")
            self.append_transcript(res["message"])
            self.set_state("standby")
            return res
        if "volume" in low:
            nums = re.findall(r"\d+", low)
            lvl = int(nums[0]) if nums else (50 if "half" in low else 100)
            res = execute_intent("set_volume", {"level": lvl})
            self.set_state("responding")
            self.append_transcript(res["message"])
            self.set_state("standby")
            return res
        if "brightness" in low:
            nums = re.findall(r"\d+", low)
            lvl = int(nums[0]) if nums else 50
            res = execute_intent("set_brightness", {"level": lvl})
            self.set_state("responding")
            self.append_transcript(res["message"])
            self.set_state("standby")
            return res

        # PART 2: Internal Workspace Tool Router
        panel = route_task(clean)
        if panel != "none":
            self._eval(f"window.openWorkspaceTab && window.openWorkspaceTab({json.dumps(panel)})")
            if panel == "browser":
                m = re.search(r"https?://\S+", clean)
                url = m.group(0) if m else "https://example.com"
                res = self.browser.open_url(url)
                self.set_state("responding")
                self.append_transcript(f"Opened {url} in internal Browser panel.")
                self.set_state("standby")
                return res
            if panel == "terminal":
                cmd = re.sub(r"^(run command|terminal|shell)\s*", "", clean, flags=re.I).strip() or "dir"
                res = self.terminal.run(cmd)
                if res.get("blocked"):
                    self.request_permit(f"Run dangerous terminal command: {cmd}?", lambda: self.terminal.run(cmd, confirmed=True))
                    return res
                self.set_state("responding")
                self.append_transcript(res.get("output", ""))
                self.set_state("standby")
                return res
            if panel == "code":
                self.set_state("responding")
                self.append_transcript("Code Workspace opened inside KAIN.")
                self.set_state("standby")
                return {"ok": True, "panel": "code"}

        # PART 1: Core PyTorch Model Generation (streamed chunk-by-chunk)
        if not self.brain:
            self.append_transcript("Model not loaded.")
            self.set_state("standby")
            return {"ok": False}

        prompt = f"[Attachment: {attached}] {clean}" if attached else clean
        reply = self.brain.generate(prompt, max_new_tokens=64, temperature=0.7)
        self.set_state("responding")
        for word in reply.split(" "):
            self.append_transcript(word + " ")
            time.sleep(0.025)
        self.set_state("standby")
        return {"ok": True, "reply": reply}


class OverlayApi:
    """PyWebView JS bridge."""

    def __init__(self, ctrl: OverlayController) -> None:
        self.ctrl = ctrl

    def send_prompt(self, text: str, attached: str = "") -> Dict[str, Any]:
        threading.Thread(target=self.ctrl.handle_prompt, args=(text, attached), daemon=True).start()
        return {"ok": True}

    def toggle_mic(self) -> Dict[str, Any]:
        if self.ctrl._mic_active:
            return {"ok": True}
        self.ctrl._mic_active = True
        self.ctrl.set_state("listening")
        self.ctrl.set_transcript("Listening...")

        def _listen():
            try:
                import sounddevice as sd
                import speech_recognition as sr
                sr_rate = 16000
                audio_np = sd.rec(int(4.0 * sr_rate), samplerate=sr_rate, channels=1, dtype="int16")
                sd.wait()
                rec = sr.Recognizer()
                audio_data = sr.AudioData(audio_np.tobytes(), sr_rate, 2)
                text = rec.recognize_google(audio_data)
                self.ctrl.set_transcript(f"You: {text}\nKAIN: ")
                self.ctrl.set_state("thinking")
                self.ctrl.handle_prompt(text)
            except Exception as e:
                self.ctrl.set_transcript(f"Mic error: {e}")
                self.ctrl.set_state("standby")
            finally:
                self.ctrl._mic_active = False

        threading.Thread(target=_listen, daemon=True).start()
        return {"ok": True}

    def resolve_permit(self, pid: str, allowed: bool) -> Dict[str, Any]:
        return self.ctrl.resolve_permit(pid, allowed)

    def browser_action(self, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if action == "open":
            return self.ctrl.browser.open_url(params.get("url", "https://example.com"))
        if action == "scroll":
            return self.ctrl.browser.scroll(int(params.get("dy", 500)))
        if action == "click":
            return self.ctrl.browser.click(params.get("selector", "a"))
        if action == "type":
            return self.ctrl.browser.type_text(params.get("selector", "input"), params.get("text", ""))
        return self.ctrl.browser.read_text()

    def terminal_run(self, cmd: str) -> Dict[str, Any]:
        res = self.ctrl.terminal.run(cmd)
        if res.get("blocked"):
            self.ctrl.request_permit(f"Run dangerous command: {cmd}?", lambda: self.ctrl.terminal.run(cmd, confirmed=True))
        return res

    def code_action(self, action: str, rel_path: str, content: str) -> Dict[str, Any]:
        if action == "read":
            return self.ctrl.code_ws.read_file(rel_path)
        if action == "write":
            return self.ctrl.code_ws.write_file(rel_path, content)
        if action == "run":
            return self.ctrl.code_ws.run_file(rel_path, content)
        return {"ok": False, "error": "unknown code action"}

    def close_overlay(self) -> None:
        self.ctrl.trainer.stop()
        self.ctrl.browser.close()
        if self.ctrl.window:
            self.ctrl.window.destroy()


def main() -> None:
    ctrl = OverlayController(load_brain=True)
    api = OverlayApi(ctrl)
    ctrl.window = webview.create_window(
        title="KAIN Overlay",
        url=UI_PATH.as_uri(),
        js_api=api,
        width=980,
        height=720,
        frameless=True,
        transparent=True,
        on_top=True,
        easy_drag=False,
    )
    webview.start(debug=False)


if __name__ == "__main__":
    main()
