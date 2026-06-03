"""Hybrid ranking layer combining collaborative and content scores.

The hybrid produces a single ordered list per request by blending normalized
collaborative-filtering scores with normalized content similarity to the
user's recent likes. For cold-start users (no ratings), it falls back to a
pure content recommendation seeded from a query string or a list of liked
titles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .collab import CollaborativeRecommender
from .content import ContentRecommender


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


@dataclass
class HybridRecommender:
    collab: CollaborativeRecommender
    content: ContentRecommender
    alpha: float = 0.6
    user_history: dict[int, list[int]] | None = None

    def recommend(self, user_id: int, k: int = 10, candidate_pool: int = 200) -> list[dict]:
        cf_top = self.collab.recommend(user_id, k=candidate_pool)
        if not cf_top:
            return self.cold_start(query=None, liked_movie_ids=[], k=k)

        cand_ids = [m for m, _ in cf_top]
        cf_scores = np.array([s for _, s in cf_top], dtype="float32")

        liked = (self.user_history or {}).get(user_id, [])
        if liked:
            content_pool = dict(self.content.profile_recommend(liked, k=candidate_pool * 2))
        else:
            content_pool = {}
        content_scores = np.array([content_pool.get(m, 0.0) for m in cand_ids], dtype="float32")

        blended = self.alpha * _minmax(cf_scores) + (1 - self.alpha) * _minmax(content_scores)
        order = np.argsort(-blended)[:k]
        return [
            {
                "movie_id": int(cand_ids[i]),
                "title": self.content.titles.get(int(cand_ids[i]), ""),
                "score": float(blended[i]),
                "cf_score": float(cf_scores[i]),
                "content_score": float(content_scores[i]),
            }
            for i in order
        ]

    def cold_start(
        self, query: str | None, liked_movie_ids: list[int] | None, k: int = 10
    ) -> list[dict]:
        if liked_movie_ids:
            picks = self.content.profile_recommend(liked_movie_ids, k=k)
        elif query:
            picks = self.content.similar_to_query(query, k=k)
        else:
            picks = []
        return [
            {
                "movie_id": int(m),
                "title": self.content.titles.get(int(m), ""),
                "score": float(s),
                "cf_score": float("nan"),
                "content_score": float(s),
            }
            for m, s in picks
        ]

    @classmethod
    def fit(
        cls,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        tags: pd.DataFrame | None = None,
        alpha: float = 0.6,
        sample_users: int | None = 20000,
        history_top_n: int = 10,
    ) -> "HybridRecommender":
        collab = CollaborativeRecommender.fit(ratings, sample_users=sample_users)
        content = ContentRecommender.fit(movies, tags=tags)
        top = (
            ratings.sort_values("rating", ascending=False)
            .groupby("userId")
            .head(history_top_n)
            .groupby("userId")["movieId"]
            .apply(list)
            .to_dict()
        )
        return cls(collab=collab, content=content, alpha=alpha, user_history=top)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "HybridRecommender":
        return joblib.load(path)
