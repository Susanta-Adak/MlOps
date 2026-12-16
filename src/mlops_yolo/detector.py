"""Shared YOLO inference for the CLI and API."""

from pathlib import Path
from threading import Lock

from PIL import Image
from ultralytics import YOLO


class Detector:
    def __init__(self) -> None:
        self.model = YOLO("yolo11n.pt")
        self._lock = Lock()

    def predict(self, image: Path | Image.Image):
        # Ultralytics keeps mutable predictor state on the model.
        with self._lock:
            return self.model.predict(image, device="cpu", conf=0.25, verbose=False)[0]
