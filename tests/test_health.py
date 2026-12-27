import asyncio

import httpx
import pytest

from backend.app.main import app


class FakeOllamaClient:
    async def status(self) -> str:
        return "not_configured"


def health_response() -> httpx.Response:
    async def request_health() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            return await client.get("/health")

    return asyncio.run(request_health())


def test_health_reports_api_ready_and_models_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_AI_YOLO_MODEL", "missing-model.pt")
    monkeypatch.setattr(app.state, "ollama_client", FakeOllamaClient())
    previous_detector = app.state.detector
    app.state.detector = None
    try:
        response = health_response()
    finally:
        app.state.detector = previous_detector

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "services": {
            "api": "ready",
            "computer_vision": "not_configured",
            "llm": "not_configured",
        },
    }


def test_health_reports_model_configured_before_first_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    model_file = tmp_path / "local-model.pt"
    model_file.write_bytes(b"local weights")
    monkeypatch.setenv("LOCAL_AI_YOLO_MODEL", str(model_file))
    monkeypatch.setattr(app.state, "ollama_client", FakeOllamaClient())
    previous_detector = app.state.detector
    app.state.detector = None
    try:
        response = health_response()
    finally:
        app.state.detector = previous_detector

    assert response.status_code == 200
    assert response.json()["services"]["computer_vision"] == "configured"
