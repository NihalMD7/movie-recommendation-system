"""Content-based recommender over MovieLens movie metadata.

Treats each movie's genres and (optionally) user-supplied tags as a bag of
words, builds a TF-IDF matrix over the corpus, and ranks candidates by
cosine similarity to a user's previously liked movies. Works for cold-start
users too: callers can pass a seed movie or a free-text query.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def _movie_text(movies: pd.DataFrame, tags: pd.DataFrame | None) -> pd.Series:
    base = movies.set_index("movieId")["genres"].fillna("").str.replace("|", " ", regex=False)
    if tags is not None and not tags.empty:
        t = tags[["movieId", "tag"]].dropna()
        t["tag"] = t["tag"].astype(str).str.lower()
        agg = t.groupby("movieId")["tag"].apply(" ".join)
        base = base.add(" " + agg.reindex(base.index).fillna(""), fill_value="")
    return base


@dataclass
class ContentRecommender:
    movie_ids: np.ndarray
    titles: dict[int, str]
    vectorizer: TfidfVectorizer
    matrix: sparse.csr_matrix

    @classmethod
    def fit(cls, movies: pd.DataFrame, tags: pd.DataFrame | None = None) -> "ContentRecommender":
        text = _movie_text(movies, tags)
        vec = TfidfVectorizer(min_df=2, ngram_range=(1, 1), sublinear_tf=True)
        mat = vec.fit_transform(text.values.astype(str))
        return cls(
            movie_ids=text.index.to_numpy(),
            titles=movies.set_index("movieId")["title"].to_dict(),
            vectorizer=vec,
            matrix=mat,
        )

    def _idx(self, movie_id: int) -> int | None:
        i = np.searchsorted(self.movie_ids, movie_id)
        if i >= self.movie_ids.size or self.movie_ids[i] != movie_id:
            return None
        return int(i)

    def similar_to_movie(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        i = self._idx(movie_id)
        if i is None:
            return []
        sims = linear_kernel(self.matrix[i], self.matrix).ravel()
        sims[i] = -np.inf
        top = np.argpartition(-sims, kth=min(k, sims.size - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(self.movie_ids[j]), float(sims[j])) for j in top]

    def similar_to_query(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.vectorizer.transform([query])
        sims = linear_kernel(q, self.matrix).ravel()
        top = np.argpartition(-sims, kth=min(k, sims.size - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(self.movie_ids[j]), float(sims[j])) for j in top]

    def profile_recommend(
        self, liked_movie_ids: list[int], k: int = 10, exclude: set[int] | None = None
    ) -> list[tuple[int, float]]:
        idxs = [i for i in (self._idx(m) for m in liked_movie_ids) if i is not None]
        if not idxs:
            return []
        profile = self.matrix[idxs].mean(axis=0)
        profile = sparse.csr_matrix(profile)
        sims = linear_kernel(profile, self.matrix).ravel()
        excl = set(idxs) | {self._idx(m) for m in (exclude or set()) if self._idx(m) is not None}
        sims[list(excl)] = -np.inf
        top = np.argpartition(-sims, kth=min(k, sims.size - 1))[:k]
        top = top[np.argsort(-sims[top])]
        return [(int(self.movie_ids[j]), float(sims[j])) for j in top]

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "ContentRecommender":
        return joblib.load(path)
