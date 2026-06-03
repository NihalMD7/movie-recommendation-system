"""Fit the hybrid recommender on MovieLens data and persist artifacts.

Run from the project root:

    python -m recommenders.train --sample-users 8000

Outputs:
    artifacts/hybrid.joblib    # full HybridRecommender
    artifacts/metrics.json     # RMSE + Precision@k vs popularity baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .hybrid import HybridRecommender

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
ART = PROJECT / "artifacts"


def _rmse(model: HybridRecommender, test: pd.DataFrame) -> float:
    sample = test.sample(min(20000, len(test)), random_state=0)
    preds, actuals = [], []
    by_user = sample.groupby("userId")
    for u, grp in by_user:
        scored = model.collab.score(int(u), grp["movieId"].astype(int).tolist())
        for m, r in zip(grp["movieId"], grp["rating"]):
            p = scored.get(int(m))
            if p is None or not np.isfinite(p):
                continue
            preds.append(p)
            actuals.append(float(r))
    if not preds:
        return float("nan")
    return float(np.sqrt(np.mean((np.array(preds) - np.array(actuals)) ** 2)))


def _precision_at_k(model: HybridRecommender, test: pd.DataFrame, k: int = 10) -> dict[str, float]:
    known = set(model.collab.user_index)
    liked = (
        test[test["rating"] >= 4.0]
        .loc[lambda d: d["userId"].isin(known)]
        .groupby("userId")["movieId"]
        .apply(set)
    )
    if liked.empty:
        return {"hybrid_precision@k": 0.0, "popularity_precision@k": 0.0, "k": k, "users_evaluated": 0}
    users = liked.sample(min(150, len(liked)), random_state=0).index
    pop = test["movieId"].value_counts().index.tolist()[:k]
    hybrid_hits, pop_hits, denom = 0, 0, 0
    for u in users:
        truth = liked.loc[u]
        if not truth:
            continue
        recs = [r["movie_id"] for r in model.recommend(int(u), k=k)]
        if not recs:
            continue
        hybrid_hits += len(set(recs) & truth) / k
        pop_hits += len(set(pop) & truth) / k
        denom += 1
    return {
        "hybrid_precision@k": hybrid_hits / max(denom, 1),
        "popularity_precision@k": pop_hits / max(denom, 1),
        "k": k,
        "users_evaluated": denom,
    }


def main(sample_users: int, alpha: float) -> None:
    ART.mkdir(exist_ok=True)
    ratings = pd.read_csv(DATA / "rating.csv")
    movies = pd.read_csv(DATA / "movie.csv")
    try:
        tags = pd.read_csv(DATA / "tag.csv")
    except FileNotFoundError:
        tags = None

    train, test = train_test_split(ratings, test_size=0.1, random_state=42)
    print(f"train={len(train):,} test={len(test):,}")

    model = HybridRecommender.fit(train, movies, tags=tags, alpha=alpha, sample_users=sample_users)
    model.save(ART / "hybrid.joblib")

    metrics = {"rmse": _rmse(model, test), **_precision_at_k(model, test, k=10)}
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample-users", type=int, default=8000)
    p.add_argument("--alpha", type=float, default=0.6)
    args = p.parse_args()
    main(args.sample_users, args.alpha)
