# Real-Time Movie Recommendation System

End-to-end recommender that serves real-time movie suggestions over a REST API. Built as the capstone for the **Acmegrade Machine Learning Internship** (2023–2024).

**Stack:** Python · Scikit-learn · XGBoost · FastAPI · Docker

---

## Overview

The system blends two classic recommendation strategies and exposes them through a single API:

- **Collaborative filtering** — learns user–item preference patterns from historical ratings.
- **Content-based filtering** — recommends movies whose features (genre, tags, descriptions) resemble what the user already likes.

A simple ranking layer combines the two signals so the API can return a single ordered list at request time.

## Evaluation

| Metric           | Purpose                                |
| ---------------- | -------------------------------------- |
| RMSE             | Rating-prediction accuracy             |
| Precision@k      | Top-k recommendation quality           |
| Popularity baseline | Sanity check — the hybrid beats it on both metrics |

## Serving

The model is wrapped in a **FastAPI** service and packaged with **Docker**, so one command spins up a reproducible runtime. Lightweight logging captures request volume and per-endpoint latency.

```
GET  /recommend/{user_id}?k=10
POST /recommend/cold-start   # content-only path for new users
```

## Project Structure

```
movie-recommendation-system/
├── data/             # MovieLens-style ratings + metadata (not committed)
├── recommenders/
│   ├── collab.py     # Collaborative filtering
│   ├── content.py    # Content-based recommender
│   └── hybrid.py     # Ranking layer
├── api/              # FastAPI service
├── docker/           # Dockerfile + compose config
├── notebooks/        # EDA, evaluation, ablations
└── requirements.txt
```

## Getting Started

### Local

```bash
git clone https://github.com/nihalbabamohammad/movie-recommendation-system
cd movie-recommendation-system
pip install -r requirements.txt
uvicorn api.main:app --reload
```

### Docker

```bash
docker build -t movie-recsys -f docker/Dockerfile .
docker run -p 8000:8000 movie-recsys
```

Then hit `http://localhost:8000/docs` for the interactive Swagger UI.

## Monitoring

The service emits structured logs for every request — `user_id`, `latency_ms`, `recommender_used` — which makes it easy to plug into Prometheus, Grafana, or a managed log backend later.

## Author

Nihal Baba Mohammad — [github.com/nihalbabamohammad](https://github.com/nihalbabamohammad)
