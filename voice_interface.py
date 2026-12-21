"""
Phase 3: KAIN Ears & Voice Interface
====================================
Extends audio_sensory.py with:
1. Wake-word detection ("KAIN") and command extraction.
2. Offline Text-to-Speech (pyttsx3) for speaking responses aloud.
3. Microphone / WAV Speech-to-Text (sounddevice + SpeechRecognition).
4. Sphere state tracking ("idle", "listening", "speaking") for Phase 9 UI.
"""

from __future__ import annotations

import re
import time
import wave
from pathlib import Path
from typing import Callable, Optional, Dict, Any

import numpy as np

ROOT = Path(__file__).resolve().parent
WAKE_WORD = "kain"


class VoiceInterface:
    """Manages KAIN's ears (wake word + STT) and voice (TTS)."""

    def __init__(self, wake_word: str = WAKE_WORD, on_state: Optional[Callable[[str], None]] = None):
        self.wake_word = wake_word.lower().strip()
        self.on_state = on_state
        self.state = "idle"

    def _set_state(self, new_state: str) -> None:
        self.state = new_state
        if self.on_state:
            try:
                self.on_state(new_state)
            except Exception:
                pass

    def detect_wake_word(self, text: str) -> bool:
        """Return True if the wake word 'KAIN' appears as a word in text."""
        if not text:
            return False
        return bool(re.search(rf"\b{re.escape(self.wake_word)}\b", text.lower()))

    def extract_command(self, text: str) -> str:
        """Strip the wake word prefix (e.g. 'Hey KAIN, what time is it?') -> 'what time is it?'."""
        if not text:
            return ""
        pattern = rf"^(?:hey\s+|ok\s+|hi\s+|hello\s+)?{re.escape(self.wake_word)}[\s,:;-]*"
        cleaned = re.sub(pattern, "", text.strip(), flags=re.IGNORECASE).strip()
        return cleaned

    def speak(self, text: str, save_wav: Optional[str | Path] = None) -> Dict[str, Any]:
        """Speak text aloud using offline Windows SAPI5 (pyttsx3)."""
        self._set_state("speaking")
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            if save_wav:
                engine.save_to_file(text, str(save_wav))
                engine.runAndWait()
            else:
                engine.say(text)
                engine.runAndWait()
            return {"ok": True, "spoken": text, "saved_wav": str(save_wav) if save_wav else None}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            self._set_state("idle")

    def listen_wav(self, wav_path: str | Path) -> Dict[str, Any]:
        """Transcribe a local WAV audio file using SpeechRecognition."""
        self._set_state("listening")
        try:
            import speech_recognition as sr
            rec = sr.Recognizer()
            with sr.AudioFile(str(wav_path)) as source:
                audio = rec.record(source)
            try:
                text = rec.recognize_google(audio)
                return {"ok": True, "text": text, "wake_detected": self.detect_wake_word(text)}
            except sr.UnknownValueError:
                return {"ok": True, "text": "", "wake_detected": False}
            except Exception as e:
                return {"ok": False, "error": str(e), "text": ""}
        finally:
            self._set_state("idle")

    def record_mic(self, duration_sec: float = 3.0, out_wav: str | Path = ROOT / "KAIN_STATE" / "mic_capture.wav") -> Dict[str, Any]:
        """Record audio from the default microphone using sounddevice."""
        self._set_state("listening")
        try:
            import sounddevice as sd
            sr_rate = 16000
            frames = int(duration_sec * sr_rate)
            recording = sd.rec(frames, samplerate=sr_rate, channels=1, dtype="int16")
            sd.wait()
            out_path = Path(out_wav)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr_rate)
                wf.writeframes(recording.tobytes())
            return {"ok": True, "wav": str(out_path), "duration_sec": duration_sec}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            self._set_state("idle")

    def status(self) -> Dict[str, Any]:
        """Report available audio hardware and libraries."""
        devices = []
        try:
            import sounddevice as sd
            devices = [d["name"] for d in sd.query_devices() if d.get("max_input_channels", 0) > 0]
        except Exception:
            pass
        return {
            "wake_word": self.wake_word.upper(),
            "state": self.state,
            "input_devices": devices[:5],
            "tts_available": True,
        }
