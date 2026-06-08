# Arabic Social Media Sentiment & Trend Predictor

Arabic NLP pipeline: ingest → preprocess → classify → forecast → alert.

## Architecture

```
[Twitter/Reddit/YouTube] → [PostgreSQL/TimescaleDB]
                                    ↓
                        [Arabic Preprocessor (CAMeL)]
                                    ↓
                    [Dialect Detector] → [Sentiment Classifier]
                                    ↓
                        [Trend Detector (Prophet)]
                                    ↓
                    [FastAPI] ← → [React Dashboard]
```

## Quick Start

```bash
# 1. Clone + env
cp .env.example .env
# Fill in API keys

# 2. Docker (recommended)
cd deployment/docker
docker-compose up --build

# 3. Or local
pip install -e ".[dev]"
uvicorn src.api.app:app --reload
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/predict` | Classify Arabic text sentiment |
| POST | `/api/v1/predict/batch` | Batch classification |
| GET | `/api/v1/trends` | Sentiment trend data + forecast |
| GET | `/api/v1/sentiment/summary` | Topic sentiment summary |
| GET | `/api/v1/dialects/breakdown` | Dialect distribution |
| POST | `/api/v1/ingest` | Trigger data ingestion |
| GET | `/api/v1/alerts` | List sentiment shift alerts |
| POST | `/api/v1/alerts/subscribe` | Subscribe to alerts |

## Models

- **Sentiment**: CAMeL-BERT-base (fine-tuned on ArSentD-LEV + AraSenti + SemEval-2017)
- **Dialect**: MARBERT / CAMeL-BERT-Mix (MSA, Gulf, Egyptian, Levantine, Maghrebi)
- **Labels**: Positive / Negative / Neutral (3-class, threshold ≥ 0.72)

## Frontend

```bash
cd frontend
npm install
npm run dev
```

Stack: React + TypeScript + Vite + Recharts + Tailwind RTL

## Testing

```bash
pytest --cov=src --cov-report=term-missing
```

## MVP Milestones

- [x] Project scaffold + DB models
- [x] Ingestion pipeline (Twitter, Reddit, YouTube)
- [x] Arabic preprocessor (CAMeL Tools)
- [x] Dialect detector
- [x] Sentiment classifier
- [x] Trend detection + Prophet forecasting
- [x] Alert system (email + webhook)
- [x] FastAPI endpoints
- [x] React dashboard scaffold
- [ ] Docker deployment on Railway/Render
- [ ] Model fine-tuning on ArSentD-LEV
- [ ] WebSocket real-time feed
- [ ] Human evaluation pipeline
