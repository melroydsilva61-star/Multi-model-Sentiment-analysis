# Multimodal Sentiment & Emotion Intelligence System

Local-first system for analysing sentiment and emotion in text, images, audio, video, and documents. Text analysis is implemented with local pretrained models; other modalities remain planned.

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
- `POST /api/text/analyze` — analyse text for sentiment, emotions, confidence, mixed sentiment, evidence and context cues.

## Storage and assets

- SQLite database: `data/sentiment.db` (created automatically, ignored by Git).
- Datasets: `datasets/` (contents ignored by Git).
- Models: `models/` (contents ignored by Git).

## Text models

- Sentiment: `cardiffnlp/twitter-roberta-base-sentiment-latest` (negative/neutral/positive, CC-BY-4.0).
- Emotion: `j-hartmann/emotion-english-distilroberta-base` (anger, disgust, fear, joy, neutral, sadness, surprise).
- Models download on first text analysis and cache in `models/huggingface/` (ignored by Git). CPU is used unless CUDA is available.

## Notes

- Sarcasm and mixed-sentiment detection are heuristic and not perfect.
- Image, audio, video and document analysis are not implemented yet.
