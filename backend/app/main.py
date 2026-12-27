import os
from collections import Counter
from threading import Lock
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.app.computer_vision import (
    Detection,
    get_detector,
    model_path,
    read_image_upload,
    suppress_duplicate_detections,
)
from backend.app.history import AnalysisHistory
from backend.app.llm import (
    OllamaClient,
    OllamaError,
    OllamaStatus,
    SummaryGenerator,
    format_detection_summary,
)


class HealthResponse(BaseModel):
    status: Literal["degraded", "ready"]
    services: dict[
        str,
        Literal["ready", "configured", "not_configured", "unavailable"],
    ]
    models: dict[str, str | None]


class ImageDimensions(BaseModel):
    width: int
    height: int


class AnalysisResponse(BaseModel):
    id: str
    image: ImageDimensions
    detections: list[Detection]
    object_counts: dict[str, int]
    summary: str
    summary_note: str | None = None
    processing_time_ms: float


class StoredAnalysisResponse(AnalysisResponse):
    created_at: str


class AnalysisListResponse(BaseModel):
    items: list[StoredAnalysisResponse]
    total: int
    limit: int
    offset: int


class MetricsResponse(BaseModel):
    total_analyses: int
    average_processing_time_ms: float | None
    max_processing_time_ms: float | None


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class QuestionTurnResponse(BaseModel):
    id: int
    analysis_id: str
    created_at: str
    question: str
    answer: str


def detector_summary(detections: list[Detection]) -> str:
    """Build a useful summary from local detector output when Ollama is offline."""
    return format_detection_summary(detections)


def normalize_saved_analysis(result: dict) -> dict:
    """Clean legacy duplicates when returning saved results to the dashboard."""
    detections = [Detection.model_validate(item) for item in result.get("detections", [])]
    clean_detections = suppress_duplicate_detections(detections)
    old_summary = result.get("summary", "")
    has_box_dump = any(
        marker in old_summary.casefold()
        for marker in ("bounding box", "coordinates", "top-left corner")
    )
    if len(clean_detections) == len(detections) and not has_box_dump:
        return result

    counts = Counter(detection.label for detection in clean_detections)
    return {
        **result,
        "detections": [detection.model_dump() for detection in clean_detections],
        "object_counts": dict(sorted(counts.items())),
        "summary": detector_summary(clean_detections),
    }


app = FastAPI(
    title="Local AI Intelligence Platform API",
    description="Local-first image analysis and decision support.",
    version="0.1.0",
)
cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "LOCAL_AI_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.state.detector = None
app.state.detector_lock = Lock()
app.state.ollama_client = None
app.state.analysis_history = None


def get_analysis_history(application: FastAPI) -> AnalysisHistory:
    history = application.state.analysis_history
    if history is None:
        history = AnalysisHistory()
        application.state.analysis_history = history
    return history


def get_ollama_client(application: FastAPI) -> OllamaClient:
    client = application.state.ollama_client
    if client is None:
        client = OllamaClient.from_environment()
        application.state.ollama_client = client
    return client


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health(request: Request) -> HealthResponse:
    detector = request.app.state.detector
    vision_status: Literal["ready", "configured", "not_configured"]
    if detector is not None:
        vision_status = "ready"
    elif model_path().is_file():
        vision_status = "configured"
    else:
        vision_status = "not_configured"

    ollama_client = get_ollama_client(request.app)
    llm_status: OllamaStatus = await ollama_client.status()
    services: dict[
        str,
        Literal["ready", "configured", "not_configured", "unavailable"],
    ] = {
        "api": "ready",
        "computer_vision": vision_status,
        "llm": llm_status,
    }
    return HealthResponse(
        status="ready" if all(value == "ready" for value in services.values()) else "degraded",
        services=services,
        models={
            "computer_vision": model_path().name if model_path().is_file() else None,
            "llm": ollama_client.model,
        },
    )


@app.post("/analyses", response_model=StoredAnalysisResponse, tags=["analyses"])
async def create_analysis(
    request: Request,
    file: UploadFile = File(...),
) -> StoredAnalysisResponse:
    started_at = perf_counter()
    image = await read_image_upload(file.filename, file)
    detector = await run_in_threadpool(get_detector, request)
    try:
        detections = await run_in_threadpool(detector.detect, image)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Object detection failed: {exc}",
        ) from exc

    summary_note = None
    try:
        summary = await get_ollama_client(request.app).summarize(detections)
    except OllamaError as exc:
        if not detections:
            summary = "The detector did not identify any supported objects in this image."
        else:
            summary = detector_summary(detections)
        summary_note = f"Language model unavailable; showing a detector-only summary. {exc}"

    counts = Counter(detection.label for detection in detections)
    result = AnalysisResponse(
        id=str(uuid4()),
        image=ImageDimensions(width=image.width, height=image.height),
        detections=detections,
        object_counts=dict(sorted(counts.items())),
        summary=summary,
        summary_note=summary_note,
        processing_time_ms=(perf_counter() - started_at) * 1000,
    )
    history = get_analysis_history(request.app)
    return StoredAnalysisResponse(
        **await run_in_threadpool(history.save, result.model_dump()),
    )


@app.get("/analyses", response_model=AnalysisListResponse, tags=["analyses"])
async def list_analyses(
    request: Request,
    limit: int = 20,
    offset: int = 0,
) -> AnalysisListResponse:
    if not 1 <= limit <= 100 or offset < 0:
        raise HTTPException(
            status_code=422,
            detail="limit must be 1–100 and offset must be non-negative.",
        )
    items, total = await run_in_threadpool(
        get_analysis_history(request.app).list, limit, offset
    )
    return AnalysisListResponse(
        items=[normalize_saved_analysis(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@app.get(
    "/analyses/{analysis_id}",
    response_model=StoredAnalysisResponse,
    tags=["analyses"],
)
async def get_analysis(request: Request, analysis_id: str) -> StoredAnalysisResponse:
    result = await run_in_threadpool(get_analysis_history(request.app).get, analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return StoredAnalysisResponse(**normalize_saved_analysis(result))


@app.get("/metrics", response_model=MetricsResponse, tags=["metrics"])
async def metrics(request: Request) -> MetricsResponse:
    values = await run_in_threadpool(get_analysis_history(request.app).metrics)
    return MetricsResponse(**values)


@app.get(
    "/analyses/{analysis_id}/questions",
    response_model=list[QuestionTurnResponse],
    tags=["questions"],
)
async def list_analysis_questions(
    request: Request,
    analysis_id: str,
) -> list[QuestionTurnResponse]:
    history = get_analysis_history(request.app)
    analysis = await run_in_threadpool(history.get, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    turns = await run_in_threadpool(history.list_questions, analysis_id)
    return [QuestionTurnResponse(**turn) for turn in turns]


@app.post(
    "/analyses/{analysis_id}/questions",
    response_model=QuestionTurnResponse,
    tags=["questions"],
)
async def ask_analysis_question(
    request: Request,
    analysis_id: str,
    payload: QuestionRequest,
) -> QuestionTurnResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    history = get_analysis_history(request.app)
    analysis = await run_in_threadpool(history.get, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")

    detections = [Detection.model_validate(item) for item in analysis["detections"]]
    previous = await run_in_threadpool(history.list_questions, analysis_id)
    previous_turns = [
        {"question": turn["question"], "answer": turn["answer"]}
        for turn in previous[-6:]
    ]
    try:
        answer = await get_ollama_client(request.app).answer(
            question,
            detections,
            previous_turns,
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    saved = await run_in_threadpool(
        history.save_question,
        analysis_id,
        question,
        answer,
    )
    return QuestionTurnResponse(**saved)
