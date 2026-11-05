"""Optional local Whisper transcription; mock mode needs no microphone."""

from pathlib import Path


def transcribe(audio_path: Path | None = None, model_name: str = "base", mock: bool = True) -> str:
    if mock:
        return "[mock transcript: microphone input is disabled]"
    if audio_path is None or not audio_path.is_file():
        raise ValueError("Choose an existing audio file before transcription.")
    try:
        import whisper
    except ImportError as exc:
        raise RuntimeError("Install the optional speech packages from requirements-senses.txt.") from exc
    model = whisper.load_model(model_name, device="cpu")
    return str(model.transcribe(str(audio_path), fp16=False).get("text", "")).strip()

