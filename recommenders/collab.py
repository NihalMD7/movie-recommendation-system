"""Item-item collaborative filtering on the MovieLens ratings matrix.

Builds a sparse user x item matrix, mean-centers each user, then computes
item-item cosine similarity. At inference time, the score for an unrated
movie is the similarity-weighted average of the user's existing ratings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class CollaborativeRecommender:
    user_index: dict[int, int]
    item_index: dict[int, int]
    item_ids: np.ndarray
    item_sim: np.ndarray
    user_means: np.ndarray
    user_item: sparse.csr_matrix

    @classmethod
    def fit(
        cls,
        ratings: pd.DataFrame,
        min_user_ratings: int = 20,
        min_item_ratings: int = 50,
        sample_users: int | None = 20000,
        seed: int = 42,
    ) -> "CollaborativeRecommender":
        df = ratings[["userId", "movieId", "rating"]].copy()

        ucounts = df.groupby("userId").size()
        icounts = df.groupby("movieId").size()
        df = df[df["userId"].isin(ucounts[ucounts >= min_user_ratings].index)]
        df = df[df["movieId"].isin(icounts[icounts >= min_item_ratings].index)]

        if sample_users is not None and df["userId"].nunique() > sample_users:
            keep = df["userId"].drop_duplicates().sample(sample_users, random_state=seed)
            df = df[df["userId"].isin(keep)]

        users = np.sort(df["userId"].unique())
        items = np.sort(df["movieId"].unique())
        u_idx = {int(u): i for i, u in enumerate(users)}
        i_idx = {int(m): i for i, m in enumerate(items)}

        rows = df["userId"].map(u_idx).values
        cols = df["movieId"].map(i_idx).values
        vals = df["rating"].astype("float32").values

        ui = sparse.csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))

        sums = np.asarray(ui.sum(axis=1)).ravel()
        counts = np.diff(ui.indptr)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)

        row_idx = np.repeat(np.arange(ui.shape[0]), counts)
        centered = ui.copy()
        centered.data = (ui.data - means[row_idx]).astype("float32")

        item_sim = cosine_similarity(centered.T, dense_output=True).astype("float32")
        np.fill_diagonal(item_sim, 0.0)

        return cls(u_idx, i_idx, items, item_sim, means.astype("float32"), ui)

    def recommend(self, user_id: int, k: int = 10) -> list[tuple[int, float]]:
        if user_id not in self.user_index:
            return []
        u = self.user_index[user_id]
        rated_idx = self.user_item.indices[self.user_item.indptr[u] : self.user_item.indptr[u + 1]]
        rated_vals = self.user_item.data[self.user_item.indptr[u] : self.user_item.indptr[u + 1]]
        if rated_idx.size == 0:
            return []

        sim_block = self.item_sim[:, rated_idx]
        centered = rated_vals - self.user_means[u]
        num = sim_block @ centered
        den = np.abs(sim_block).sum(axis=1) + 1e-8
        scores = self.user_means[u] + num / den

        scores[rated_idx] = -np.inf
        top = np.argpartition(-scores, kth=min(k, scores.size - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.item_ids[i]), float(scores[i])) for i in top]

    def score(self, user_id: int, movie_ids: list[int]) -> dict[int, float]:
        if user_id not in self.user_index:
            return {m: float("nan") for m in movie_ids}
        u = self.user_index[user_id]
        rated_idx = self.user_item.indices[self.user_item.indptr[u] : self.user_item.indptr[u + 1]]
        rated_vals = self.user_item.data[self.user_item.indptr[u] : self.user_item.indptr[u + 1]]
        centered = rated_vals - self.user_means[u]
        out: dict[int, float] = {}
        for m in movie_ids:
            if m not in self.item_index or rated_idx.size == 0:
                out[m] = float("nan")
                continue
            j = self.item_index[m]
            sims = self.item_sim[j, rated_idx]
            den = np.abs(sims).sum() + 1e-8
            out[m] = float(self.user_means[u] + (sims @ centered) / den)
        return out

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "CollaborativeRecommender":
        return joblib.load(path)
