from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from mlops_yolo.detector import Detector


@pytest.mark.parametrize("image", [Path("sample.jpg"), Image.new("RGB", (8, 8))])
def test_predict_uses_cpu_and_returns_single_result(image):
    with patch("mlops_yolo.detector.YOLO") as load:
        result = object()
        load.return_value.predict.return_value = [result]
        detector = Detector()

        assert detector.predict(image) is result
        load.assert_called_once_with("yolo11n.pt")
        load.return_value.predict.assert_called_once_with(
            image, device="cpu", conf=0.25, verbose=False
        )
