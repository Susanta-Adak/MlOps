"""Local HTTP interface for YOLO object detection."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from PIL import Image, ImageOps
from PIL.JpegImagePlugin import JpegImageFile
from PIL.PngImagePlugin import PngImageFile
from pydantic import BaseModel, Field

from mlops_yolo.detector import Detector

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    name: str
    class_id: int = Field(alias="class")
    confidence: float
    box: Box


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = Detector()
    yield
    del app.state.detector


app = FastAPI(title="YOLO11 Object Detection", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=list[Detection])
def predict(request: Request, file: UploadFile):
    """Detect objects in a JPEG or PNG and return bounding boxes in pixels."""
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MiB.")
    try:
        # Use Pillow's decoders directly. Ultralytics patches Image.open to
        # attempt a HEIF plugin installation on unrecognized uploads.
        header = file.file.read(8)
        file.file.seek(0)
        if header.startswith(b"\xff\xd8\xff"):
            decoder = JpegImageFile
        elif header == b"\x89PNG\r\n\x1a\n":
            decoder = PngImageFile
        else:
            raise HTTPException(400, "Upload a valid JPEG or PNG image.")
        with decoder(file.file) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 20 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds 20 megapixels.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Upload a valid JPEG or PNG image.") from exc

    return request.app.state.detector.predict(image).summary()
