import asyncio
from collections.abc import Iterator
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image

from backend.app.computer_vision import (
    MAX_IMAGE_SIZE_BYTES,
    BoundingBox,
    Detection,
    YoloDetector,
)
from backend.app.main import app


def image_bytes(image_format: str) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 6), color="white").save(buffer, format=image_format)
    return buffer.getvalue()


def request(
    method: str,
    path: str,
    *,
    application: FastAPI = app,
    **kwargs: object,
) -> httpx.Response:
    async def send_request() -> httpx.Response:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send_request())


class FakeDetector:
    def __init__(self) -> None:
        self.called = False

    def detect(self, image: Image.Image) -> list[Detection]:
        self.called = True
        assert image.mode == "RGB"
        return [
            Detection(
                label="person",
                confidence=0.92,
                bounding_box=BoundingBox(
                    x_min=1,
                    y_min=2,
                    x_max=7,
                    y_max=5,
                ),
            ),
            Detection(
                label="person",
                confidence=0.81,
                bounding_box=BoundingBox(
                    x_min=0,
                    y_min=1,
                    x_max=4,
                    y_max=6,
                ),
            ),
        ]


class FakeSummaryGenerator:
    def __init__(self) -> None:
        self.called = False

    async def summarize(self, detections: list[Detection]) -> str:
        self.called = True
        assert detections[0].label == "person"
        return "The detector reported two people."


@pytest.fixture
def fake_detector() -> Iterator[FakeDetector]:
    previous_detector = app.state.detector
    detector = FakeDetector()
    app.state.detector = detector
    try:
        yield detector
    finally:
        app.state.detector = previous_detector


@pytest.fixture
def fake_summary_generator() -> Iterator[FakeSummaryGenerator]:
    previous_client = app.state.ollama_client
    client = FakeSummaryGenerator()
    app.state.ollama_client = client
    try:
        yield client
    finally:
        app.state.ollama_client = previous_client


@pytest.mark.parametrize(
    ("filename", "image_format", "content_type"),
    [
        ("warehouse.png", "PNG", "image/png"),
        ("warehouse.jpg", "JPEG", "image/jpeg"),
    ],
)
def test_upload_returns_detections_counts_and_image_dimensions(
    fake_detector: FakeDetector,
    fake_summary_generator: FakeSummaryGenerator,
    filename: str,
    image_format: str,
    content_type: str,
) -> None:
    response = request(
        "POST",
        "/analyses",
        files={
            "file": (
                filename,
                image_bytes(image_format),
                content_type,
            )
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image"] == {"width": 8, "height": 6}
    assert result["object_counts"] == {"person": 2}
    assert result["detections"][0] == {
        "label": "person",
        "confidence": 0.92,
        "bounding_box": {
            "x_min": 1,
            "y_min": 2,
            "x_max": 7,
            "y_max": 5,
        },
    }
    assert result["processing_time_ms"] >= 0
    assert result["id"]
    assert fake_detector.called
    assert result["summary"] == "The detector reported two people."
    assert fake_summary_generator.called


def test_upload_rejects_unsupported_extension() -> None:
    response = request(
        "POST",
        "/analyses",
        files={"file": ("image.gif", b"not an image", "image/gif")},
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Upload a JPG or PNG image."


def test_upload_rejects_non_image_content_even_with_jpg_extension() -> None:
    response = request(
        "POST",
        "/analyses",
        files={"file": ("image.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 422


def test_upload_rejects_image_content_that_does_not_match_extension() -> None:
    response = request(
        "POST",
        "/analyses",
        files={"file": ("image.jpg", image_bytes("PNG"), "image/jpeg")},
    )

    assert response.status_code == 415


def test_upload_rejects_files_over_size_limit() -> None:
    response = request(
        "POST",
        "/analyses",
        files={"file": ("image.png", b"x" * (MAX_IMAGE_SIZE_BYTES + 1), "image/png")},
    )

    assert response.status_code == 413


def test_valid_image_reports_missing_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_AI_YOLO_MODEL", "missing-model.pt")
    previous_detector = app.state.detector
    app.state.detector = None
    try:
        response = request(
            "POST",
            "/analyses",
            files={"file": ("image.png", image_bytes("PNG"), "image/png")},
        )
    finally:
        app.state.detector = previous_detector

    assert response.status_code == 503
    assert "YOLO model weights are not configured" in response.json()["detail"]


def test_yolo_detector_maps_model_output_to_api_detections() -> None:
    boxes = SimpleNamespace(
        xyxy=SimpleNamespace(tolist=lambda: [[1.0, 2.0, 7.0, 5.0]]),
        cls=SimpleNamespace(tolist=lambda: [0.0]),
        conf=SimpleNamespace(tolist=lambda: [0.95]),
    )

    class FakeModel:
        def predict(
            self,
            *,
            source: Image.Image,
            verbose: bool,
        ) -> list[SimpleNamespace]:
            assert source.mode == "RGB"
            assert verbose is False
            return [SimpleNamespace(boxes=boxes, names={0: "person"})]

    detector = YoloDetector(FakeModel())
    result = detector.detect(Image.new("RGB", (8, 6)))

    assert result == [
        Detection(
            label="person",
            confidence=0.95,
            bounding_box=BoundingBox(
                x_min=1,
                y_min=2,
                x_max=7,
                y_max=5,
            ),
        )
    ]
