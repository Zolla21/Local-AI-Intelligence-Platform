import asyncio
import json
from collections.abc import Callable

import httpx
import pytest

from backend.app.computer_vision import BoundingBox, Detection
from backend.app.llm import OllamaClient, OllamaError


def example_detection() -> Detection:
    return Detection(
        label="person",
        confidence=0.92,
        bounding_box=BoundingBox(
            x_min=1,
            y_min=2,
            x_max=7,
            y_max=5,
        ),
    )


def client_for(
    handler: Callable[[httpx.Request], httpx.Response],
) -> OllamaClient:
    return OllamaClient(transport=httpx.MockTransport(handler))


def test_summary_uses_structured_detections_and_returns_model_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/api/chat"
        assert body["model"] == "qwen2.5:1.5b"
        assert body["stream"] is False
        prompt = body["messages"][1]["content"]
        assert '"label":"person"' in prompt
        assert "image" not in prompt.lower()
        assert "Do not add objects" in body["messages"][0]["content"]
        return httpx.Response(
            200,
            json={"message": {"content": "  The detector reported one person.  "}},
        )

    summary = asyncio.run(client_for(handler).summarize([example_detection()]))

    assert summary == "The detector reported one person."


def test_empty_detections_return_grounded_summary_without_calling_ollama() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Ollama should not be called without detections.")

    summary = asyncio.run(client_for(handler).summarize([]))

    assert summary == "The detector did not identify any supported objects in this image."


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ([{"name": "qwen2.5:1.5b"}], "ready"),
        ([{"name": "other-model:latest"}], "not_configured"),
    ],
)
def test_status_reports_whether_the_configured_model_is_available(
    models: list[dict[str, str]],
    expected: str,
) -> None:
    client = client_for(
        lambda request: httpx.Response(200, json={"models": models})
    )

    assert asyncio.run(client.status()) == expected


def test_status_reports_unavailable_when_ollama_cannot_be_reached() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    assert asyncio.run(client_for(handler).status()) == "unavailable"


def test_missing_model_error_includes_pull_command() -> None:
    client = client_for(
        lambda request: httpx.Response(404, json={"error": "model not found"})
    )

    with pytest.raises(OllamaError, match="ollama pull qwen2.5:1.5b"):
        asyncio.run(client.summarize([example_detection()]))
