"""Run via docker compose exec -T api python - < tests/smoke_inference.py."""

from collections import Counter
from importlib.resources import files

import requests

BASE_URL = "http://127.0.0.1:8000"


def main():
    health = requests.get(f"{BASE_URL}/health", timeout=5)
    health.raise_for_status()
    assert health.json() == {"status": "ok"}

    sample = files("ultralytics").joinpath("assets", "bus.jpg")
    response = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("bus.jpg", sample.read_bytes(), "image/jpeg")},
        timeout=60,
    )
    response.raise_for_status()
    counts = Counter(item["name"] for item in response.json())
    assert counts["bus"] and counts["person"], counts

    invalid = requests.post(
        f"{BASE_URL}/predict",
        files={"file": ("invalid.jpg", b"invalid", "image/jpeg")},
        timeout=5,
    )
    assert invalid.status_code == 400, invalid.text
    print(f"Passed: healthy API, detections {dict(counts)}, invalid upload rejected")


if __name__ == "__main__":
    main()
