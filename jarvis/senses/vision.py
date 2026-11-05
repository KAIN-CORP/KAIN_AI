"""Optional OpenCV image inspection; mock mode is deterministic and local."""

from pathlib import Path


def inspect_image(image_path: Path | None = None, mock: bool = True) -> dict[str, object]:
    if mock:
        return {"status": "mock", "objects": [], "note": "Camera is not connected in mock mode."}
    if image_path is None or not image_path.is_file():
        raise ValueError("Choose an existing image file.")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install opencv-python from requirements-senses.txt to enable image loading.") from exc
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("The image file could not be read.")
    height, width = image.shape[:2]
    return {"status": "loaded", "width": width, "height": height, "objects": []}

