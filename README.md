# Local AI Intelligence Platform

A local-first image analysis platform that combines object detection with a locally hosted language model. Uploaded images and analysis results are intended to remain on the local machine.

The MVP will accept JPG and PNG images, report detector outputs separately from generated explanations, answer follow-up questions from those outputs, and expose performance measurements. It is a technical demonstration and decision-support aid, not a certified safety or compliance system.

## Build progress

1. **Backend foundation** — FastAPI application and `/health` contract.
2. **Image upload and object detection** — JPG/PNG validation, bounded uploads, and YOLO results with counts and pixel-coordinate boxes. Requires local YOLO weights.
3. **Detection-grounded summaries** — Ollama chat integration uses detector results only; configure a local model to generate summaries.
4. **Persistent analysis history and metrics** — SQLite-backed results, history endpoints, and aggregate processing-time metrics.
5. **Next.js dashboard** — local upload, service status, history, and metrics.
6. **Local deployment and operational evaluation** — Docker Compose and a repeatable API evaluation report.

## Run the API

Python 3.11 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.app.main:app --reload
```

The YOLO11n weights are installed locally at `models\yolo11n.pt` in this working copy. They are excluded from source control. For a fresh checkout, place a compatible local YOLO weights file at that path, or set `LOCAL_AI_YOLO_MODEL` before starting the API:

```powershell
$env:LOCAL_AI_YOLO_MODEL = "C:\path\to\your\yolo11n.pt"
python -m uvicorn backend.app.main:app --reload
```

Model weights are not bundled or downloaded by the application. The first detection request loads the local weights; inference then runs locally. `/health` reports computer vision as `configured` when a weights file exists and `ready` after it has loaded. Without weights it reports `not_configured`, and `POST /analyses` returns a clear `503` response.

The default detector settings use a 960-pixel inference size, a 0.18 confidence threshold, a 0.70 NMS IoU threshold, and a 300-detection cap. Override them with `LOCAL_AI_YOLO_IMAGE_SIZE`, `LOCAL_AI_YOLO_CONFIDENCE`, `LOCAL_AI_YOLO_IOU`, and `LOCAL_AI_YOLO_MAX_DETECTIONS`. Lower confidence can recover missed people and can also add false detections, so counts remain model estimates.

## Local language model

Install Ollama for Windows, then download the compact Qwen instruct model:

```powershell
ollama pull qwen2.5:1.5b
```

Ollama is optional for detection and history, and is required for language-model summaries and follow-up answers. The default connection is `http://127.0.0.1:11434` with model `qwen2.5:1.5b`; override them with `LOCAL_AI_OLLAMA_URL` and `LOCAL_AI_OLLAMA_MODEL` if needed.

`POST /analyses` adds a short summary generated only from the detector's structured results. The original image is not sent to Ollama. If Ollama or its configured model is unavailable, detection and history still complete with a transparent detector-only summary; the response includes `summary_note` to explain the fallback. Images with no detected objects receive a deterministic explanation without calling the LLM. `/health` reports the Ollama/model status. Follow-up questions still require Ollama.

Open `http://127.0.0.1:8000/health` for service status or `http://127.0.0.1:8000/docs` for interactive API docs. Uploads are limited to 10 MB and 40 megapixels. The API validates both the filename extension and decoded image format.

## Analysis history and metrics

Successful analyses are stored locally in SQLite at `data/analyses.sqlite3`. Set `LOCAL_AI_DATABASE_PATH` to choose another database file. The database stores detector results, generated summaries, image dimensions, and timing metadata; it does not store uploaded image contents.

- `GET /analyses?limit=20&offset=0` returns paginated history (limit 1–100).
- `GET /analyses/{id}` returns one saved result.
- `GET /analyses/{id}/questions` returns saved follow-up turns for an analysis.
- `POST /analyses/{id}/questions` answers and saves a question (up to 1,000 characters).
- `GET /metrics` reports the number of saved analyses and their average and maximum processing time.

Follow-up answers use detector labels, confidence values, bounding boxes, and the previous six turns for reference. Count questions and unsupported scene-context questions receive deterministic answers; the image is not sent to Ollama. Previous answers are not treated as evidence. If the detector found no supported objects, the API returns a deterministic response without calling the model.

## Dashboard

From the project root, start the dashboard:

```powershell
npm.cmd --prefix frontend ci
npm.cmd run dev
```

The root npm scripts forward `dev`, `build`, `start`, and `lint` to the frontend package, so these commands also work from the project root.

Open `http://localhost:3000`. The dashboard connects to `http://127.0.0.1:8000` by default. Set `NEXT_PUBLIC_API_BASE_URL` before starting Next.js to use another API address. The backend allows browser requests from the two local port 3000 origins by default; set `LOCAL_AI_CORS_ORIGINS` to a comma-separated list when using another dashboard origin. The dashboard uses local system fonts and does not load external assets.

## Local deployment

With Docker Desktop running, keep the YOLO weights at `models/yolo11n.pt`, then build and start the stack:

```powershell
docker compose up --build
```

The dashboard is at `http://localhost:3000`, and the API is at `http://localhost:8000`. Both ports bind to loopback. Analysis history stays in the named `analysis-data` volume. YOLO weights mount read-only from `models/` and are not copied into the image. The API expects Ollama on the Windows host, reachable by Docker at `host.docker.internal:11434`, with `qwen2.5:1.5b` pulled. If Ollama is unavailable, image detection still completes and the dashboard labels the detector-only summary; follow-up questions need Ollama. To stop the stack, press Ctrl+C and run `docker compose down`.

## Operational evaluation

Use a directory of JPG/PNG images to exercise the full local upload, detection, summary, and persistence path and save a JSON report:

```powershell
python scripts/evaluate_api.py .\evaluation-images --output .\reports\api-evaluation.json
```

The report includes per-image status, object counts, summaries, server timing, and end-to-end latency percentiles. This measures API operation and performance; it does not measure detector accuracy because the image set has no ground-truth labels. Evaluation images and report files are not bundled with the project.

## Run tests

```powershell
python -m pytest
```

## Current limitations

- A labeled detector accuracy benchmark is not implemented yet.
- Model weights are not committed. Review the selected model and dataset licences before redistribution.
- The initial detector can only recognize classes supported by its selected pretrained weights.
- YOLO11n can still miss small or overlapping people in crowded images. The higher-resolution, lower-confidence defaults improve recall but cannot guarantee an exact headcount; review the boxes and detections for critical counts.
- A duplicate filter only considers very large person boxes covering at least a quarter of the detected scene, and resolves near-identical conflicting animal labels when a separate stronger detection supports one of those labels. Counts can still be wrong when objects overlap or the classifier confuses similar animals.
- The current PyTorch installation is CPU-only; the Intel Arc GPU is not enabled for inference.
