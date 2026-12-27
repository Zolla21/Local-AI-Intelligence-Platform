import io
import inspect
import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from fastapi import HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field


MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_YOLO_IMAGE_SIZE = 960
DEFAULT_YOLO_CONFIDENCE = 0.18
DEFAULT_YOLO_IOU = 0.70
DEFAULT_YOLO_MAX_DETECTIONS = 300
PERSON_DUPLICATE_IOU = 0.35
PERSON_DUPLICATE_CONFIDENCE_RATIO = 0.65
ANIMAL_LABELS = frozenset(
    {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
)
UPLOAD_CHUNK_SIZE = 64 * 1024
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_IMAGE_SUFFIXES = {
    "JPEG": frozenset({".jpg", ".jpeg"}),
    "PNG": frozenset({".png"}),
}


class BoundingBox(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    bounding_box: BoundingBox


def _box_iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(
        0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min)
    )
    intersection_height = max(
        0.0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min)
    )
    intersection = intersection_width * intersection_height
    left_area = (left.x_max - left.x_min) * (left.y_max - left.y_min)
    right_area = (right.x_max - right.x_min) * (right.y_max - right.y_min)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def suppress_duplicate_detections(detections: list[Detection]) -> list[Detection]:
    """Suppress broad person duplicates and conflicting labels for one animal."""
    if not detections:
        return []
    scene_width = max(item.bounding_box.x_max for item in detections)
    scene_height = max(item.bounding_box.y_max for item in detections)
    broad_box_area = scene_width * scene_height * 0.25
    candidates = sorted(
        enumerate(detections), key=lambda item: item[1].confidence, reverse=True
    )
    kept: list[tuple[int, Detection]] = []
    suppressed: set[int] = set()
    for index, candidate in candidates:
        if candidate.label.casefold() != "person":
            kept.append((index, candidate))
            continue
        candidate_box = candidate.bounding_box
        candidate_center = (
            (candidate_box.x_min + candidate_box.x_max) / 2,
            (candidate_box.y_min + candidate_box.y_max) / 2,
        )
        for _, stronger in kept:
            if stronger.label.casefold() != "person":
                continue
            stronger_box = stronger.bounding_box
            stronger_center = (
                (stronger_box.x_min + stronger_box.x_max) / 2,
                (stronger_box.y_min + stronger_box.y_max) / 2,
            )
            candidate_area = (candidate_box.x_max - candidate_box.x_min) * (
                candidate_box.y_max - candidate_box.y_min
            )
            stronger_area = (stronger_box.x_max - stronger_box.x_min) * (
                stronger_box.y_max - stronger_box.y_min
            )
            overlap = _box_iou(candidate_box, stronger_box)
            centers_are_nested = (
                stronger_box.x_min <= candidate_center[0] <= stronger_box.x_max
                and stronger_box.y_min <= candidate_center[1] <= stronger_box.y_max
                and candidate_box.x_min <= stronger_center[0] <= candidate_box.x_max
                and candidate_box.y_min <= stronger_center[1] <= candidate_box.y_max
            )
            if (
                overlap >= PERSON_DUPLICATE_IOU
                and candidate_area >= broad_box_area
                and stronger_area >= broad_box_area
                and centers_are_nested
                and candidate.confidence
                <= stronger.confidence * PERSON_DUPLICATE_CONFIDENCE_RATIO
            ):
                suppressed.add(index)
                break
        if index not in suppressed:
            kept.append((index, candidate))

    person_filtered = [
        detection for index, detection in enumerate(detections) if index not in suppressed
    ]
    animal_conflicts: set[int] = set()
    for index, candidate in enumerate(person_filtered):
        candidate_label = candidate.label.casefold()
        if candidate_label not in ANIMAL_LABELS:
            continue
        for other_index, other in enumerate(person_filtered):
            other_label = other.label.casefold()
            if (
                index == other_index
                or other_label not in ANIMAL_LABELS
                or other_label == candidate_label
                or _box_iou(candidate.bounding_box, other.bounding_box) < 0.90
            ):
                continue

            has_separate_stronger_instance = any(
                instance_index not in {index, other_index}
                and instance.label.casefold() == candidate_label
                and instance.confidence > candidate.confidence
                and _box_iou(instance.bounding_box, other.bounding_box) < 0.50
                for instance_index, instance in enumerate(person_filtered)
            )
            if has_separate_stronger_instance:
                animal_conflicts.add(index)
                break

    return [
        detection
        for index, detection in enumerate(person_filtered)
        if index not in animal_conflicts
    ]


class Detector(Protocol):
    def detect(self, image: Image.Image) -> list[Detection]: ...


class CoordinateTensor(Protocol):
    def tolist(self) -> list[list[float]]: ...


class ValueTensor(Protocol):
    def tolist(self) -> list[float]: ...


class YoloBoxes(Protocol):
    xyxy: CoordinateTensor
    cls: ValueTensor
    conf: ValueTensor


class YoloResult(Protocol):
    boxes: YoloBoxes | None
    names: Mapping[int, str] | list[str]


class YoloModel(Protocol):
    def predict(
        self,
        *,
        source: Image.Image,
        verbose: bool,
        **settings: object,
    ) -> list[YoloResult]: ...


class DetectorUnavailableError(Exception):
    pass


class YoloDetector:
    def __init__(
        self,
        model: YoloModel,
        image_size: int = DEFAULT_YOLO_IMAGE_SIZE,
        confidence: float = DEFAULT_YOLO_CONFIDENCE,
        iou: float = DEFAULT_YOLO_IOU,
        max_detections: int = DEFAULT_YOLO_MAX_DETECTIONS,
    ) -> None:
        self._model = model
        self._image_size = image_size
        self._confidence = confidence
        self._iou = iou
        self._max_detections = max_detections
        try:
            self._supports_settings = any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in inspect.signature(model.predict).parameters.values()
            )
        except (TypeError, ValueError):
            self._supports_settings = True

    def detect(self, image: Image.Image) -> list[Detection]:
        options: dict[str, object] = {"source": image, "verbose": False}
        if self._supports_settings:
            options.update(
                imgsz=self._image_size,
                conf=self._confidence,
                iou=self._iou,
                max_det=self._max_detections,
            )
        results = self._model.predict(**options)
        result = results[0]
        boxes = result.boxes
        if boxes is None:
            return []

        names: Mapping[int, str] | list[str] = result.names
        detections = []
        for coordinates, class_id, confidence in zip(
            boxes.xyxy.tolist(),
            boxes.cls.tolist(),
            boxes.conf.tolist(),
            strict=True,
        ):
            detections.append(
                Detection(
                    label=names[int(class_id)],
                    confidence=float(confidence),
                    bounding_box=BoundingBox(
                        x_min=float(coordinates[0]),
                        y_min=float(coordinates[1]),
                        x_max=float(coordinates[2]),
                        y_max=float(coordinates[3]),
                    ),
                )
            )
        return suppress_duplicate_detections(detections)


def model_path() -> Path:
    configured_path = os.getenv("LOCAL_AI_YOLO_MODEL")
    path = Path(configured_path).expanduser() if configured_path else Path(
        "models/yolo11n.pt"
    )
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_detector(path: Path) -> Detector:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise DetectorUnavailableError(
            "YOLO dependencies are unavailable. Install the project requirements to "
            "enable object detection."
        ) from exc

    try:
        image_size = _setting_int(
            "LOCAL_AI_YOLO_IMAGE_SIZE", DEFAULT_YOLO_IMAGE_SIZE, minimum=320
        )
        max_detections = _setting_int(
            "LOCAL_AI_YOLO_MAX_DETECTIONS", DEFAULT_YOLO_MAX_DETECTIONS, minimum=1
        )
        confidence = _setting_float(
            "LOCAL_AI_YOLO_CONFIDENCE", DEFAULT_YOLO_CONFIDENCE
        )
        iou = _setting_float("LOCAL_AI_YOLO_IOU", DEFAULT_YOLO_IOU)
        if not 0 < confidence < 1:
            raise DetectorUnavailableError(
                "LOCAL_AI_YOLO_CONFIDENCE must be greater than 0 and less than 1."
            )
        if not 0 < iou < 1:
            raise DetectorUnavailableError(
                "LOCAL_AI_YOLO_IOU must be greater than 0 and less than 1."
            )
        return YoloDetector(
            YOLO(str(path)),
            image_size=image_size,
            confidence=confidence,
            iou=iou,
            max_detections=max_detections,
        )
    except DetectorUnavailableError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise DetectorUnavailableError(
            f"Could not load the YOLO model at '{path}': {exc}"
        ) from exc


def _setting_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise DetectorUnavailableError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise DetectorUnavailableError(f"{name} must be at least {minimum}.")
    return value


def _setting_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise DetectorUnavailableError(f"{name} must be a number.") from exc


def get_detector(request: Request) -> Detector:
    detector = request.app.state.detector
    if detector is not None:
        return detector

    path = model_path()
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                "YOLO model weights are not configured. Set "
                "LOCAL_AI_YOLO_MODEL to a local model file."
            ),
        )

    with request.app.state.detector_lock:
        detector = request.app.state.detector
        if detector is None:
            try:
                detector = create_detector(path)
            except DetectorUnavailableError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            request.app.state.detector = detector
    return detector


async def read_image_upload(filename: str | None, upload: UploadFile) -> Image.Image:
    suffix = Path(filename).suffix.lower() if filename else ""
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG or PNG image.",
        )

    content = bytearray()
    while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
        content.extend(chunk)
        if len(content) > MAX_IMAGE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB upload limit.",
            )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                supported_suffixes = SUPPORTED_IMAGE_SUFFIXES.get(image.format or "")
                if supported_suffixes is None or suffix not in supported_suffixes:
                    raise HTTPException(
                        status_code=415,
                        detail="The file extension does not match a supported image format.",
                    )
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image dimensions exceed the 40-megapixel limit.",
                    )
                image.load()
                with ImageOps.exif_transpose(image) as corrected:
                    return corrected.convert("RGB")
    except Image.DecompressionBombWarning as exc:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the 40-megapixel limit.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is not a valid readable image.",
        ) from exc
