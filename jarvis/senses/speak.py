"""Optional local speech playback; mock mode returns text without audio."""


def speak(text: str, mock: bool = True) -> str:
    if mock:
        return text
    try:
        import pyttsx3
    except ImportError as exc:
        raise RuntimeError("Install pyttsx3 from requirements-senses.txt to enable speech.") from exc
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    return text

