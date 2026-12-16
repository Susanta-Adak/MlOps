from io import BytesIO
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from ultralytics.utils import ASSETS

from mlops_yolo import api


@pytest.fixture
def client():
    with patch.object(api, "Detector") as load:
        with TestClient(api.app) as http:
            yield http, load


@pytest.fixture
def png():
    buffer = BytesIO()
    Image.new("RGBA", (12, 8)).save(buffer, format="PNG")
    return ("sample.png", buffer.getvalue(), "image/png")


def test_health(client):
    http, _ = client
    response = http.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_empty_predictions_and_model_reuse(client, png):
    http, load = client
    predict = load.return_value.predict
    predict.return_value.summary.return_value = []
    for _ in range(2):
        response = http.post("/predict", files={"file": png})
        assert response.status_code == 200
        assert response.json() == []
    load.assert_called_once_with()
    assert predict.call_count == 2
    image = predict.call_args.args[0]
    assert image.mode == "RGB"
    assert image.size == (12, 8)


@pytest.mark.parametrize("files, status", [
    ({}, 422),
    ({"file": ("empty.png", b"", "image/png")}, 400),
    ({"file": ("fake.jpg", b"invalid", "image/jpeg")}, 400),
    ({"file": ("broken.jpg", b"\xff\xd8\xff", "image/jpeg")}, 400),
    ({"file": ("broken.png", b"\x89PNG\r\n\x1a\n", "image/png")}, 400),
])
def test_bad_upload_skips_inference(client, files, status):
    http, load = client
    response = http.post("/predict", files=files)
    assert response.status_code == status
    load.return_value.predict.assert_not_called()


@pytest.mark.parametrize("limit", ["MAX_BYTES", "MAX_PIXELS"])
def test_oversized_image(client, png, monkeypatch, limit):
    http, load = client
    monkeypatch.setattr(api, limit, 1)
    response = http.post("/predict", files={"file": png})
    assert response.status_code == 413
    load.return_value.predict.assert_not_called()


def test_real_yolo_on_bus_sample():
    sample = ASSETS / "bus.jpg"
    with Image.open(sample) as image:
        width, height = image.size
    with TestClient(api.app) as http:
        response = http.post(
            "/predict", files={"file": ("bus.jpg", sample.read_bytes(), "image/jpeg")}
        )
    assert response.status_code == 200
    detections = response.json()
    assert {"bus", "person"} <= {item["name"] for item in detections}
    for item in detections:
        assert isinstance(item["class"], int)
        assert 0.25 <= item["confidence"] <= 1
        box = item["box"]
        assert 0 <= box["x1"] < box["x2"] <= width
        assert 0 <= box["y1"] < box["y2"] <= height
