"""
Phase 4: KAIN Eyes Interface (Camera, Screen, OCR)
==================================================
Extends vision_sensory.py with:
1. Screen capture (PIL.ImageGrab).
2. Webcam capture (OpenCV VideoCapture with graceful fallback).
3. OCR text extraction (pytesseract, auto-detecting Windows Tesseract path).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any, Optional

from PIL import Image, ImageGrab

ROOT = Path(__file__).resolve().parent
CAPTURE_DIR = ROOT / "KAIN_STATE" / "captures"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)


def _configure_tesseract() -> Optional[str]:
    """Locate tesseract.exe on Windows if not already in PATH."""
    import shutil
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


class EyesInterface:
    """Provides screen, camera, and OCR perception for KAIN."""

    def __init__(self) -> None:
        self.tesseract_cmd = _configure_tesseract()

    def capture_screen(self, out_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Take a screenshot of the primary display (ImageGrab with pyautogui fallback)."""
        dest = Path(out_path) if out_path else (CAPTURE_DIR / "screen_latest.png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        last_err = ""
        for method_name, fn in (
            ("ImageGrab", lambda: ImageGrab.grab()),
            ("ImageGrabAll", lambda: ImageGrab.grab(all_screens=True)),
        ):
            try:
                img = fn()
                img.save(str(dest))
                return {"ok": True, "path": str(dest), "size": list(img.size), "method": method_name}
            except Exception as e:
                last_err = str(e)
        try:
            import pyautogui
            img = pyautogui.screenshot()
            img.save(str(dest))
            return {"ok": True, "path": str(dest), "size": list(img.size), "method": "pyautogui"}
        except Exception as e:
            last_err = str(e)
        return {"ok": False, "error": last_err}

    def capture_camera(self, camera_index: int = 0, out_path: Optional[str | Path] = None) -> Dict[str, Any]:
        """Capture one frame from the local webcam."""
        try:
            import cv2
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                return {"ok": False, "error": f"Camera {camera_index} not available or in use"}
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                return {"ok": False, "error": "Failed to read frame from camera"}
            dest = Path(out_path) if out_path else (CAPTURE_DIR / "camera_latest.png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), frame)
            h, w = frame.shape[:2]
            return {"ok": True, "path": str(dest), "size": [w, h]}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def read_ocr(self, image_path: str | Path) -> Dict[str, Any]:
        """Extract text from an image using Tesseract OCR."""
        try:
            import pytesseract
            if self.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            img = Image.open(str(image_path))
            text = pytesseract.image_to_string(img).strip()
            return {"ok": True, "text": text, "chars": len(text)}
        except Exception as e:
            return {"ok": False, "error": str(e), "text": ""}

    def see_screen_and_read(self) -> Dict[str, Any]:
        """Capture the current screen and run OCR on it."""
        cap = self.capture_screen()
        if not cap.get("ok"):
            return cap
        ocr = self.read_ocr(cap["path"])
        return {
            "ok": ocr.get("ok", False),
            "image_path": cap["path"],
            "size": cap["size"],
            "text": ocr.get("text", ""),
            "error": ocr.get("error"),
        }
