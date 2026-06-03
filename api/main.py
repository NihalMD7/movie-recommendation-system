"""FastAPI service for the trained hybrid movie recommender.

Loads `artifacts/hybrid.joblib` at startup. Endpoints:

    GET  /health
    GET  /recommend/{user_id}?k=10
    POST /recommend/cold-start          # content-only path for new users
    GET  /similar/{movie_id}?k=10

Run:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from recommenders.hybrid import HybridRecommender

PROJECT = Path(__file__).resolve().parents[1]
ART = PROJECT / "artifacts"
MODEL_PATH = ART / "hybrid.joblib"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("movie-recsys")

app = FastAPI(title="Movie Recommendation API", version="1.0")
_state: dict = {}


class ColdStart(BaseModel):
    query: Optional[str] = Field(None, description="free-text seed, e.g. 'space adventure'")
    liked_movie_ids: List[int] = Field(default_factory=list)
    k: int = 10


@app.on_event("startup")
def _load() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"model not found at {MODEL_PATH}; run `python -m recommenders.train` first")
    _state["model"] = HybridRecommender.load(MODEL_PATH)
    log.info("loaded hybrid model from %s", MODEL_PATH)


@app.middleware("http")
async def _timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    log.info("path=%s status=%s latency_ms=%.1f", request.url.path, response.status_code, latency_ms)
    response.headers["X-Latency-Ms"] = f"{latency_ms:.1f}"
    return response


@app.get("/health")
def health() -> dict:
    m: HybridRecommender = _state["model"]
    return {"status": "ok", "n_users": len(m.collab.user_index), "n_items": len(m.content.movie_ids)}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 10) -> dict:
    if k <= 0 or k > 100:
        raise HTTPException(400, "k must be 1..100")
    recs = _state["model"].recommend(user_id, k=k)
    used = "hybrid" if recs and recs[0]["cf_score"] == recs[0]["cf_score"] else "content_only"
    return {"user_id": user_id, "recommender_used": used, "results": recs}


@app.post("/recommend/cold-start")
def cold_start(body: ColdStart) -> dict:
    recs = _state["model"].cold_start(body.query, body.liked_movie_ids, k=body.k)
    return {"recommender_used": "content", "results": recs}


@app.get("/similar/{movie_id}")
def similar(movie_id: int, k: int = 10) -> dict:
    sims = _state["model"].content.similar_to_movie(movie_id, k=k)
    return {
        "movie_id": movie_id,
        "results": [
            {"movie_id": m, "title": _state["model"].content.titles.get(m, ""), "score": s}
            for m, s in sims
        ],
    }
