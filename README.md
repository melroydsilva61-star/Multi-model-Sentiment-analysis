# Multimodal Sentiment & Emotion Intelligence System

Local-first foundation for analysing sentiment and emotion in text, images, audio, video, and documents. This stage provides the project structure, Python backend, React frontend, SQLite storage, and a minimal working interface. AI analysis pipelines are not implemented yet.

## Prerequisites

- Python 3.11+
- Node.js 20+
- Git

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r backend/requirements.txt
cd frontend && npm install && cd ..
```

## Running locally

Terminal 1 (backend):

```bash
# Windows
set PYTHONPATH=%CD%\backend
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 (frontend):

```bash
cd frontend
npm run dev
```

Open http://localhost:5173. The Vite dev server proxies `/api` requests to the backend.

## API

- `GET /api/health` — backend health check.
- `POST /api/analyses` — create a placeholder analysis record.
- `GET /api/analyses` — list stored analysis records.

## Storage and assets

- SQLite database: `data/sentiment.db` (created automatically, ignored by Git).
- Datasets: `datasets/` (contents ignored by Git).
- Models: `models/` (contents ignored by Git).

## Notes

- No AI models or datasets are downloaded in this stage.
- The frontend currently displays foundation status and planned modalities; it is not an analysis interface yet.
