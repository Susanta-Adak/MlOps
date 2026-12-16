import json
from unittest.mock import patch

from mlops_yolo import predict


def test_cli_writes_report_and_requests_annotation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image = tmp_path / "sample.jpg"
    image.touch()
    monkeypatch.setattr("sys.argv", ["predict", str(image)])
    detections = [{"name": "bus", "confidence": 0.92}]

    with patch.object(predict, "Detector") as detector:
        result = detector.return_value.predict.return_value
        result.summary.return_value = detections
        predict.main()

    detector.return_value.predict.assert_called_once_with(image)
    result.save.assert_called_once_with(filename="runs/predict/sample_annotated.jpg")
    report = tmp_path / "runs/predict/sample.json"
    assert json.loads(report.read_text()) == detections
