from __future__ import annotations

import argparse
import json
import math
import mimetypes
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def evaluate(image_dir: Path, base_url: str, timeout: float) -> dict[str, Any]:
    images = sorted(
        path for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    cases: list[dict[str, Any]] = []
    successful_latencies: list[float] = []

    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        for image_path in images:
            content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
            started = time.perf_counter()
            try:
                with image_path.open("rb") as image_file:
                    response = client.post(
                        "/analyses",
                        files={"file": (image_path.name, image_file, content_type)},
                    )
                elapsed_ms = (time.perf_counter() - started) * 1000
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
                case: dict[str, Any] = {
                    "file": image_path.relative_to(image_dir).as_posix(),
                    "http_status": response.status_code,
                    "elapsed_ms": round(elapsed_ms, 2),
                }
                if response.is_success:
                    detections = payload.get("detections", [])
                    case.update(
                        analysis_id=payload.get("id"),
                        detections=len(detections),
                        object_counts=payload.get("object_counts", {}),
                        summary=payload.get("summary", ""),
                        server_processing_time_ms=payload.get("processing_time_ms"),
                    )
                    successful_latencies.append(elapsed_ms)
                else:
                    case["error"] = payload.get("detail", response.text[:500])
                cases.append(case)
            except (OSError, httpx.HTTPError) as exc:
                cases.append(
                    {
                        "file": image_path.relative_to(image_dir).as_posix(),
                        "http_status": None,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                        "error": str(exc),
                    }
                )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "api_base_url": base_url.rstrip("/"),
        "image_directory": str(image_dir.resolve()),
        "evaluation_type": "operational API check; no ground-truth accuracy labels",
        "total_images": len(images),
        "successful": len(successful_latencies),
        "failed": len(images) - len(successful_latencies),
        "latency_ms": {
            "average": round(statistics.mean(successful_latencies), 2) if successful_latencies else None,
            "p50": round(percentile(successful_latencies, 0.50), 2) if successful_latencies else None,
            "p95": round(percentile(successful_latencies, 0.95), 2) if successful_latencies else None,
            "maximum": round(max(successful_latencies), 2) if successful_latencies else None,
        },
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run local image uploads through the API and write a JSON report."
    )
    parser.add_argument("image_dir", type=Path, help="Directory containing JPG or PNG evaluation images")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Local API base URL")
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-image request timeout in seconds")
    parser.add_argument("--output", type=Path, default=Path("reports/api-evaluation.json"))
    args = parser.parse_args()

    if not args.image_dir.is_dir():
        parser.error(f"Image directory does not exist: {args.image_dir}")
    report = evaluate(args.image_dir, args.api, args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluated {report['total_images']} images: {report['successful']} succeeded, {report['failed']} failed")
    print(f"Report: {args.output.resolve()}")
    return 0 if report["total_images"] > 0 and report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
