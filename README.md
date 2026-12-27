<img width="930" height="458" alt="image" src="https://github.com/user-attachments/assets/aaa09a97-376e-42fd-95f5-ef37d3f15772" /># Local AI Intelligence Platform

**An AI powered computer vision and natural language analysis platform.**

Local AI Intelligence Platform combines computer vision and large language models to detect objects in images, summarize detection results, and answer questions through an interactive web dashboard.

The platform uses YOLO11 for object detection and Qwen2.5 through Ollama for natural language generation. Its backend is built with FastAPI, while the frontend uses Next.js.



## 1. Project Overview

Computer vision systems can identify objects in images, but their outputs are often technical and difficult for nontechnical users to interpret.

This project addresses that challenge by combining object detection with natural language generation. Users can upload images, inspect detected objects, read AI generated summaries, and ask follow up questions about the detection results.

The platform is designed to run locally, providing an accessible environment for AI powered image analysis without depending on a paid cloud inference service.

## 2. Key Features

1. **Image Object Detection:** Detects objects using the YOLO11 computer vision model.
2. **AI Generated Summaries:** Converts structured detection results into readable natural language summaries using Qwen2.5.
3. **Interactive Question Answering:** Allows users to ask questions about detected objects.
4. **Visual Detection Results:** Displays annotated images and detected object information.
5. **Object Statistics:** Presents detection counts and image analysis information.
6. **Analysis History:** Stores previous analyses using SQLite.
7. **Interactive Dashboard:** Provides a web based interface for image analysis and results exploration.
8. **Containerized Deployment:** Uses Docker and Docker Compose to simplify application setup.

## 3. System Architecture

The platform follows a modular architecture that separates the frontend, backend, computer vision model, and language model.

```mermaid
flowchart TD
    A[User] --> B[Next.js Dashboard]
    B --> C[FastAPI Backend]
    C --> D[YOLO11 Object Detection]
    D --> E[Structured Detection Results]
    E --> F[Qwen2.5 via Ollama]
    F --> G[Natural Language Insights]
    C --> H[SQLite Database]
    G --> B
    E --> B
```

### AI Processing Workflow

1. The user uploads an image through the dashboard.
2. FastAPI receives and processes the image.
3. YOLO11 identifies objects and generates detection results.
4. The backend organizes the results into structured information.
5. Qwen2.5 receives the structured detection information and generates a natural language summary.
6. Users can ask follow up questions based on the available detection results.
7. The dashboard presents the results and analysis history.

**Important:** Qwen2.5 does not directly process the original image in this architecture. YOLO11 performs visual detection, and Qwen2.5 interprets the structured detection information.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Frontend | Next.js |
| Backend | Python, FastAPI |
| Computer Vision | YOLO11 |
| Large Language Model | Qwen2.5 1.5B |
| Local Model Runtime | Ollama |
| Database | SQLite |
| Containerization | Docker, Docker Compose |
| Programming Languages | Python, TypeScript, JavaScript |

## 5. Project Structure

```text
Local-AI-Intelligence-Platform/
│
├── backend/
│   ├── app/
│   └── Dockerfile
│
├── frontend/
│   ├── app/
│   └── Dockerfile
│
├── models/
├── data/
├── scripts/
├── tests/
│
├── compose.yaml
├── requirements.txt
├── requirements-runtime.txt
├── package.json
├── README.md
└── .gitignore
```

## 6. Getting Started

### Prerequisites

Install the following software:

1. Python
2. Docker Desktop
3. Ollama
4. Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/Zolla21/Local-AI-Intelligence-Platform.git

cd Local-AI-Intelligence-Platform
```

### Step 2: Download the Language Model

Install and start Ollama, then download the Qwen2.5 model:

```bash
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running locally before starting the application.

### Step 3: Configure the YOLO Model

Place the YOLO11 model weights in the project's `models` directory.

The expected model path is:

```text
models/yolo11n.pt
```

### Step 4: Start the Application

Build and start the application using Docker Compose:

```bash
docker compose up --build
```

### Step 5: Access the Application

| Service | URL |
|---|---|
| Web Dashboard | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |

**Note:** The current Docker Compose configuration is intended for local access. Public deployment requires additional configuration for networking, security, and model availability.

## 7. Example Use Cases

1. Image based object identification.
2. Visual scene analysis.
3. Object counting and statistical reporting.
4. Natural language interpretation of computer vision results.
5. Educational demonstrations of computer vision and LLM integration.

## 8. Current Limitations

1. Object detection results depend on the YOLO11 model and image quality.
2. Small, partially hidden, and overlapping objects may be missed.
3. False detections may occur.
4. Language model responses are limited to the structured information supplied by the detection system.
5. Inference performance depends on the available hardware and model configuration.

## 9. Future Improvements

1. Support additional computer vision models.
2. Introduce more advanced visual analytics.
3. Improve detection evaluation and performance monitoring.
4. Add exportable analysis reports.
5. Explore more advanced multimodal AI capabilities.
6. Develop a publicly accessible demonstration environment.

## 10. Project Status

**Initial release published on GitHub.**

The project is under active development, with future improvements focused on usability, model performance, deployment, and advanced AI capabilities.

## 11. Author

**Zelalem Fissiha Demssie**

Software Developer | AI and Machine Learning Researcher | Lecturer

GitHub: https://github.com/Zolla21

Portfolio: https://zolla21.github.io/

## 12. License

Add an appropriate open source license before redistributing the project. Until a license is added, the repository should not be treated as granting general permission to reuse or redistribute its code.
