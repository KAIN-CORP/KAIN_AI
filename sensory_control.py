"""Permission-gated Mouse, Keyboard, Camera (record & face recognition),
and Microphone (record & voice recognition) controls for KAIN.
"""

from __future__ import annotations

import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import pyautogui
import sounddevice as sd

ROOT = Path(__file__).resolve().parent
MEDIA_CAM = ROOT / "data" / "media" / "camera"
MEDIA_AUD = ROOT / "data" / "media" / "audio"
PROFILES_DIR = ROOT / "data" / "profiles"
for d in (MEDIA_CAM, MEDIA_AUD, PROFILES_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _permit_gate(action: str, detail: str, confirmed: bool) -> Optional[Dict[str, Any]]:
    if not confirmed:
        return {
            "ok": False,
            "needs_permit": True,
            "action": action,
            "message": f"Permission required to {detail}. Allow?",
        }
    return None


# ── Mouse & Keyboard Control (Permission-Gated) ──────────────────────
def mouse_move(x: int, y: int, confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("mouse_move", f"move mouse to ({x}, {y})", confirmed)
    if gate:
        return gate
    pyautogui.moveTo(int(x), int(y), duration=0.2)
    return {"ok": True, "message": f"Moved mouse to ({x}, {y})."}


def mouse_click(x: Optional[int] = None, y: Optional[int] = None, button: str = "left", confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("mouse_click", f"{button}-click mouse at ({x}, {y})", confirmed)
    if gate:
        return gate
    if x is not None and y is not None:
        pyautogui.click(int(x), int(y), button=button)
    else:
        pyautogui.click(button=button)
    return {"ok": True, "message": f"Performed {button} mouse click."}


def keyboard_type(text: str, confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("keyboard_type", f"type text ({len(text)} chars)", confirmed)
    if gate:
        return gate
    pyautogui.write(text, interval=0.02)
    return {"ok": True, "message": "Typed text on keyboard."}


def keyboard_hotkey(keys: str, confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("keyboard_hotkey", f"press hotkey '{keys}'", confirmed)
    if gate:
        return gate
    parts = [k.strip() for k in keys.split("+") if k.strip()]
    pyautogui.hotkey(*parts)
    return {"ok": True, "message": f"Pressed hotkey {keys}."}


# ── Camera: Record, Save & Face Recognition (Permission-Gated) ───────
def _detect_largest_face(bgr_frame: np.ndarray) -> Optional[np.ndarray]:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    clf = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return cv2.resize(gray[y : y + h, x : x + w], (128, 128))


def capture_photo(filename: str = "", confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("capture_photo", "access camera and save a photo", confirmed)
    if gate:
        return gate
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            return {"ok": False, "message": "failed, because camera could not be opened"}
        ok, frame = cap.read()
        if not ok:
            return {"ok": False, "message": "failed, because camera frame capture failed"}
        dest = MEDIA_CAM / (filename or f"photo_{int(time.time())}.jpg")
        cv2.imwrite(str(dest), frame)
        return {"ok": True, "path": str(dest), "message": f"Photo saved to {dest.name}"}
    finally:
        cap.release()


def record_camera_video(seconds: float = 4.0, filename: str = "", confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("record_camera_video", f"record {seconds}s video from camera", confirmed)
    if gate:
        return gate
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            return {"ok": False, "message": "failed, because camera could not be opened"}
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        dest = MEDIA_CAM / (filename or f"video_{int(time.time())}.avi")
        writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"XVID"), 20.0, (w, h))
        end_t = time.time() + max(1.0, float(seconds))
        while time.time() < end_t:
            ok, frame = cap.read()
            if ok:
                writer.write(frame)
        writer.release()
        return {"ok": True, "path": str(dest), "message": f"Camera video saved to {dest.name}"}
    finally:
        cap.release()


def enroll_face(name: str = "boss", confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("enroll_face", f"capture and save face profile for '{name}'", confirmed)
    if gate:
        return gate
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            return {"ok": False, "message": "failed, because camera could not be opened"}
        for _ in range(10):
            ok, frame = cap.read()
            if not ok:
                continue
            face = _detect_largest_face(frame)
            if face is not None:
                dest = PROFILES_DIR / f"{name.lower()}_face.png"
                cv2.imwrite(str(dest), face)
                return {"ok": True, "path": str(dest), "message": f"Face profile saved for {name}."}
        return {"ok": False, "message": "failed, because no face was detected in camera frame"}
    finally:
        cap.release()


def compare_face_images(face_a: np.ndarray, face_b: np.ndarray) -> float:
    """Return normalized histogram + correlation similarity in [0, 1]."""
    ha = cv2.calcHist([face_a], [0], None, [64], [0, 256])
    hb = cv2.calcHist([face_b], [0], None, [64], [0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    sim = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, sim))


def recognize_face(name: str = "boss", confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("recognize_face", f"use camera to recognize '{name}'", confirmed)
    if gate:
        return gate
    profile = PROFILES_DIR / f"{name.lower()}_face.png"
    if not profile.exists():
        return {"ok": False, "message": f"No saved face profile for '{name}'. Enroll first."}
    ref = cv2.imread(str(profile), cv2.IMREAD_GRAYSCALE)
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            return {"ok": False, "message": "failed, because camera could not be opened"}
        for _ in range(8):
            ok, frame = cap.read()
            if not ok:
                continue
            face = _detect_largest_face(frame)
            if face is not None:
                score = compare_face_images(ref, face)
                matched = score >= 0.65
                return {
                    "ok": True,
                    "recognized": matched,
                    "confidence": round(score, 3),
                    "message": f"Face {'recognized' if matched else 'not matched'} ({score:.2f}).",
                }
        return {"ok": False, "message": "failed, because no face appeared in front of camera"}
    finally:
        cap.release()


# ── Microphone: Record, Save & Voice Recognition (Permission-Gated) ──
def _extract_voice_signature(samples: np.ndarray) -> np.ndarray:
    flat = samples.astype(np.float32).flatten()
    if flat.size == 0:
        return np.zeros(64, dtype=np.float32)
    spec = np.abs(np.fft.rfft(flat))
    bins = np.array_split(spec[: min(len(spec), 2048)], 64)
    vec = np.array([float(np.mean(b)) if len(b) else 0.0 for b in bins], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def record_audio(seconds: float = 3.0, filename: str = "", confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("record_audio", f"record {seconds}s audio from microphone", confirmed)
    if gate:
        return gate
    sr = 16000
    audio = sd.rec(int(float(seconds) * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    dest = MEDIA_AUD / (filename or f"voice_{int(time.time())}.wav")
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())
    return {"ok": True, "path": str(dest), "message": f"Audio saved to {dest.name}"}


def enroll_voice(name: str = "boss", seconds: float = 3.0, confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("enroll_voice", f"record and save voice profile for '{name}'", confirmed)
    if gate:
        return gate
    sr = 16000
    audio = sd.rec(int(float(seconds) * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    sig = _extract_voice_signature(audio)
    dest = PROFILES_DIR / f"{name.lower()}_voice.npz"
    np.savez(str(dest), signature=sig)
    return {"ok": True, "path": str(dest), "message": f"Voice profile saved for {name}."}


def recognize_voice(name: str = "boss", seconds: float = 2.5, confirmed: bool = False) -> Dict[str, Any]:
    gate = _permit_gate("recognize_voice", f"use microphone to recognize '{name}'", confirmed)
    if gate:
        return gate
    profile = PROFILES_DIR / f"{name.lower()}_voice.npz"
    if not profile.exists():
        return {"ok": False, "message": f"No saved voice profile for '{name}'. Enroll first."}
    ref = np.load(str(profile))["signature"]
    sr = 16000
    audio = sd.rec(int(float(seconds) * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    sig = _extract_voice_signature(audio)
    sim = float(np.dot(ref, sig))
    matched = sim >= 0.78
    return {
        "ok": True,
        "recognized": matched,
        "confidence": round(sim, 3),
        "message": f"Voice {'recognized' if matched else 'not matched'} ({sim:.2f}).",
    }
