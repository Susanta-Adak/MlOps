"""Run YOLO11 Nano on one local image."""

import argparse
import json
from pathlib import Path

from ultralytics.utils import ASSETS

from mlops_yolo.detector import Detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=ASSETS / "bus.jpg")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    result = Detector().predict(args.image)

    output = Path("runs") / "predict"
    output.mkdir(parents=True, exist_ok=True)
    annotated = output / f"{args.image.stem}_annotated.jpg"
    report = output / f"{args.image.stem}.json"
    result.save(filename=str(annotated))
    detections = result.summary()
    report.write_text(json.dumps(detections, indent=2) + "\n", encoding="utf-8")

    print(f"Detected {len(detections)} objects")
    for item in detections:
        print(f"{item['name']} {item['confidence']:.1%}")
    print(f"Saved {annotated} and {report}")


if __name__ == "__main__":
    main()
