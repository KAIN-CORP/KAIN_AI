"""Permission-scoped desktop actions for one approved foreground window.

Draft mode can paste one human-approved draft into an already-focused input.
Click mode performs one parent-selected click after explicit confirmation.
Neither mode opens apps, switches windows, or runs generated action scripts.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from capability_policy import Capability, CapabilityPolicy
from safety.mock_boundary import block_real_device_access

ROOT = Path(__file__).resolve().parent
HIGH_IMPACT = re.compile(
    r"\b(send|submit|post|pay|purchase|buy|delete|remove|transfer|confirm|publish|share|forward|"
    r"upload|book|reserve|approve|accept|cancel|unsubscribe|install|uninstall)\b",
    re.I,
)


def high_impact_confirmation(action: str, target_label: str) -> str | None:
    """Return an exact confirmation phrase when either side-effect label is risky."""
    if not HIGH_IMPACT.search(f"{action} {target_label}"):
        return None
    return f"CONFIRM {action.upper()} ON {target_label.upper()}"


def _active_window(pygetwindow, allowed_title: str):
    window = pygetwindow.getActiveWindow()
    title = str(getattr(window, "title", "") or "")
    if not title or allowed_title.casefold() not in title.casefold():
        raise RuntimeError(f"foreground window {title!r} does not match approved title {allowed_title!r}")
    return window, title


def _wait_for_approved_window(pygetwindow, allowed_title: str, expected_title: str | None = None,
                              timeout: float = 20.0):
    """Wait for the parent to refocus the approved app after console prompts."""
    print(f"Switch to '{allowed_title}' now; waiting up to {timeout:g}s for it to become foreground.")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            window, title = _active_window(pygetwindow, allowed_title)
            if expected_title is None or title == expected_title:
                return window, title
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"approved foreground window did not appear within {timeout:g}s")


def parse_relative_point(value: str, width: int, height: int) -> tuple[int, int]:
    """Parse one parent-selected window-relative point and enforce window bounds."""
    match = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*", value)
    if not match:
        raise ValueError("enter coordinates as x,y using non-negative integers")
    x, y = int(match.group(1)), int(match.group(2))
    if width < 1 or height < 1 or x >= width or y >= height:
        raise ValueError(f"coordinates must be inside the approved window (0..{width - 1}, 0..{height - 1})")
    return x, y


def ocr_controls(data: dict) -> list[dict[str, object]]:
    """Keep OCR words with window-relative boxes usable for parent targeting."""
    controls = []
    texts = data.get("text", [])
    for index, raw_text in enumerate(texts):
        text = str(raw_text).strip()
        if not text:
            continue
        try:
            confidence = float(data.get("conf", [0] * len(texts))[index])
            left = int(data.get("left", [0] * len(texts))[index])
            top = int(data.get("top", [0] * len(texts))[index])
            width = int(data.get("width", [0] * len(texts))[index])
            height = int(data.get("height", [0] * len(texts))[index])
        except (IndexError, TypeError, ValueError):
            continue
        if confidence < 0 or width < 1 or height < 1:
            continue
        controls.append({"text": text[:100], "left": left, "top": top,
                         "width": width, "height": height})
        if len(controls) >= 120:
            break
    return controls


def parse_click_target(value: str, controls: list[dict[str, object]],
                       width: int, height: int) -> tuple[int, int, str]:
    """Resolve a numbered OCR word or an explicit window-relative x,y point."""
    match = re.fullmatch(r"\s*#(\d+)\s*", value)
    if match:
        number = int(match.group(1))
        if number < 1 or number > len(controls):
            raise ValueError(f"OCR target must be between #1 and #{len(controls)}")
        control = controls[number - 1]
        x = int(control["left"]) + int(control["width"]) // 2
        y = int(control["top"]) + int(control["height"]) // 2
        parse_relative_point(f"{x},{y}", width, height)
        return x, y, str(control["text"])
    x, y = parse_relative_point(value, width, height)
    return x, y, "manual coordinate"


def click_in_approved_window(allowed_title: str, results_path: Path) -> bool:
    """Perform one human-targeted click inside one approved foreground window.

    KAIN does not choose the target or coordinates. The parent sees local OCR,
    identifies one control, supplies its coordinates, and confirms the exact
    click. The foreground title and window bounds are checked again at action time.
    """
    if block_real_device_access("desktop clicking"):
        return False
    if not allowed_title.strip():
        raise ValueError("an approved window title is required")
    CapabilityPolicy().require(Capability.DESKTOP_CLICK, per_action_consent=True)
    try:
        import pyautogui
        import pygetwindow
        import pytesseract
    except ImportError as exc:
        print(f"Desktop action dependency unavailable: {exc}. Install requirements.txt.")
        return False

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.15
    print("This mode permits exactly one parent-targeted click in the approved foreground window.")
    print("KAIN will not choose a button, type, switch apps, or create further actions.")
    if input("Allow a local screenshot and OCR of this one window? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("Screen inspection cancelled; no screenshot taken.")
        return False
    try:
        window, title = _wait_for_approved_window(pygetwindow, allowed_title)
    except Exception as exc:
        print(f"Window scope check failed: {exc}")
        return False
    bounds = tuple(int(getattr(window, key, 0)) for key in ("left", "top", "width", "height"))
    left, top, width, height = bounds
    if left < 0 or top < 0 or width < 1 or height < 1 or width * height > 30_000_000:
        print("Active window bounds are invalid or too large; no screenshot was taken.")
        return False
    try:
        configured_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if configured_tesseract.exists():
            pytesseract.pytesseract.tesseract_cmd = str(configured_tesseract)
        screenshot = pyautogui.screenshot(region=bounds)
        ocr_data = pytesseract.image_to_data(screenshot, output_type=pytesseract.Output.DICT)
        controls = ocr_controls(ocr_data)
        visible_text = " ".join(str(control["text"]) for control in controls)
    except Exception as exc:
        print(f"Could not inspect the approved window: {type(exc).__name__}: {exc}")
        return False

    print(f"Approved active window: {title} ({width}x{height})")
    print("Visible OCR words and window-relative target boxes (local only):")
    if controls:
        for index, control in enumerate(controls[:80], start=1):
            left, top = int(control["left"]), int(control["top"])
            box_width, box_height = int(control["width"]), int(control["height"])
            center = (left + box_width // 2, top + box_height // 2)
            print(f"#{index} {control['text']!r} box=({left},{top},{box_width},{box_height}) center={center}")
    else:
        print("[no text recognized; use explicit x,y only if you can identify the point]")
    action = input("Name the exact control/action you want to click (blank cancels): ").strip()
    if not action or len(action) > 120 or any(ord(ch) < 32 for ch in action):
        print("Click cancelled; action label is empty or invalid.")
        return False
    try:
        x, y, target_label = parse_click_target(
            input("Parent: enter an OCR target such as #3, or an explicit x,y point: "),
            controls, width, height,
        )
    except ValueError as exc:
        print(f"Click cancelled: {exc}")
        return False

    print(f"Requested action: {action}\nOCR/manual target: {target_label}\nApproved window: {title}\n"
          f"Window-relative point: ({x}, {y})")
    required = high_impact_confirmation(action, target_label)
    if required is not None:
        if input(f"This may submit or change external data. Type exactly '{required}' to proceed: ").strip() != required:
            print("Click cancelled; no action was taken.")
            return False
    elif input("Approve this one click at the displayed point? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("Click cancelled; no action was taken.")
        return False

    try:
        current_window, current_title = _wait_for_approved_window(
            pygetwindow, allowed_title, expected_title=title
        )
        current_bounds = tuple(int(getattr(current_window, key, 0))
                               for key in ("left", "top", "width", "height"))
        if current_title != title or current_bounds != bounds:
            print("Foreground window or bounds changed after approval; click cancelled.")
            return False
        if x >= current_bounds[2] or y >= current_bounds[3]:
            print("Click cancelled; point no longer falls inside the approved window.")
            return False
        latest_data = pytesseract.image_to_data(
            pyautogui.screenshot(region=current_bounds), output_type=pytesseract.Output.DICT
        )
        latest_controls = ocr_controls(latest_data)
        latest_text = " ".join(str(control["text"]) for control in latest_controls)
        if " ".join(latest_text.split()) != " ".join(visible_text.split()):
            print("Visible window text changed after approval; click cancelled. Review it and retry.")
            return False
        pyautogui.click(left + x, top + y)
    except Exception as exc:
        print(f"Click failed: {type(exc).__name__}: {exc}")
        return False

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "window_title": title,
            "action": action,
            "window_relative_point": [x, y],
            "result": "one parent-approved click",
        }, ensure_ascii=False) + "\n")
    print("One approved click performed. Review the window before continuing.")
    return True


def draft_to_window(brain, task: str, allowed_title: str, results_path: Path) -> bool:
    """Ask KAIN for a draft, then inspect and paste only after scoped approval."""
    if block_real_device_access("desktop window interaction"):
        return False
    if not task.strip() or not allowed_title.strip():
        raise ValueError("task and allowed window title are required")
    CapabilityPolicy().require(Capability.DESKTOP_DRAFT, per_action_consent=True)
    try:
        import pyautogui
        import pygetwindow
        import pyperclip
        import pytesseract
    except ImportError as exc:
        print(f"Desktop action dependency unavailable: {exc}. Install requirements.txt.")
        return False

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.15
    print("This action is limited to one foreground window and one paste.")
    print("KAIN will not click, switch windows, press Send, or submit the message.")
    if input("Allow reading the active window title and screenshotting only that window for OCR? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("Screen inspection cancelled; no screenshot taken.")
        return False
    try:
        window, title = _wait_for_approved_window(pygetwindow, allowed_title)
    except Exception as exc:
        print(f"Window scope check failed: {exc}")
        return False
    left, top, width, height = (int(getattr(window, key, 0)) for key in ("left", "top", "width", "height"))
    if left < 0 or top < 0 or width < 1 or height < 1 or width * height > 30_000_000:
        print("Active window bounds are invalid or too large; no screenshot was taken.")
        return False
    try:
        configured_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if configured_tesseract.exists():
            pytesseract.pytesseract.tesseract_cmd = str(configured_tesseract)
        screenshot = pyautogui.screenshot(region=(left, top, width, height))
        visible_text = pytesseract.image_to_string(screenshot).strip()
    except Exception as exc:
        print(f"Could not inspect the approved window: {type(exc).__name__}: {exc}")
        return False
    print(f"Approved active window: {title}")
    print("Visible window text (OCR, local only):")
    print((visible_text or "[no text recognized]")[:1200])
    if input("Is this the intended conversation and is its message box focused? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("Draft cancelled; no keystrokes sent.")
        return False

    prompt = ("Draft a short, respectful message. Do not claim it was sent. "
              f"User's intent: {task.strip()}\nDraft:")
    generated = brain.generate(prompt, max_new_tokens=120, temperature=0.4, top_k=30).strip()
    draft = " ".join("".join(ch if ch.isprintable() else " " for ch in generated).split())[:1000]
    if not draft:
        print("KAIN generated an empty draft; nothing pasted.")
        return False
    print("\nKAIN's draft (not sent):")
    print(draft)
    choice = input("Approve exact draft [y], edit it [e], or cancel [N]? ").strip().lower()
    if choice == "e":
        draft = input("Enter the exact message to paste: ").strip()
    elif choice not in {"y", "yes"}:
        print("Draft cancelled; no keystrokes sent.")
        return False
    if not draft or len(draft) > 2000 or any(ord(ch) < 32 and ch not in "\t\n" for ch in draft):
        print("Draft is empty, too long, or contains unsupported control characters.")
        return False
    if input(f"Allow reading the clipboard briefly, replacing it with this approved draft, "
             f"pasting into the focused field in '{title}', then restoring the clipboard? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("Paste cancelled.")
        return False
    pasted = False
    clipboard_restore_failed = False
    try:
        current_window, current_title = _wait_for_approved_window(
            pygetwindow, allowed_title, expected_title=title
        )
        current_bounds = tuple(int(getattr(current_window, key, 0))
                               for key in ("left", "top", "width", "height"))
        if current_title != title or current_bounds != (left, top, width, height):
            print("Foreground window or bounds changed after approval; paste cancelled.")
            return False
        latest_text = pytesseract.image_to_string(
            pyautogui.screenshot(region=(left, top, width, height))
        ).strip()
        if " ".join(latest_text.split()) != " ".join(visible_text.split()):
            print("Visible window text changed after approval; paste cancelled. Review it and retry.")
            return False
        prior_clipboard = pyperclip.paste()
        clipboard_changed = False
        try:
            pyperclip.copy(draft)
            clipboard_changed = True
            pyautogui.hotkey("ctrl", "v")
            pasted = True
            time.sleep(0.3)
        finally:
            if clipboard_changed:
                try:
                    pyperclip.copy(prior_clipboard)
                except Exception:
                    clipboard_restore_failed = True
    except Exception as exc:
        print(f"Paste failed: {type(exc).__name__}: {exc}")
        return False

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "window_title": title,
            "task": task,
            "action": "pasted human-approved draft; not sent",
        }, ensure_ascii=False) + "\n")
    if clipboard_restore_failed:
        print("Draft was pasted, but restoring the previous clipboard failed.")
    print("Draft pasted. Review it in the app; KAIN did not send it.")
    return pasted
