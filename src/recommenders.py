"""Shared recommender interface plus a first working baseline.

Every model (Roles 2, 3, 4) must subclass BaseRecommender so the evaluator and the
app can use them interchangeably. Use ORIGINAL MovieLens IDs outside the classes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    name = "base"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "BaseRecommender":
        """Learn from train (columns: user_id, movie_id, rating, timestamp)."""

    @abstractmethod
    def predict(self, user_id: int, movie_id: int) -> float:
        """Predicted rating, clipped to [1, 5]."""

    @abstractmethod
    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        """Top-k DataFrame with columns [movie_id, score] for an existing user."""

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        """Top-k for a NEW user described as {movie_id: rating}. Powers the app and What-If."""
        raise NotImplementedError(f"{self.name} does not support new-user profiles yet")


class PopularityRecommender(BaseRecommender):
    """Bayesian weighted rating: WR = v/(v+m)*R + m/(v+m)*C  (Role 3 tunes m)."""

    name = "popularity"

    def __init__(self, m: float = 25.0):
        self.m = m

    def fit(self, train: pd.DataFrame) -> "PopularityRecommender":
        self.global_mean_ = float(train["rating"].mean())
        stats = train.groupby("movie_id")["rating"].agg(count="count", mean="mean")
        v, r, c = stats["count"], stats["mean"], self.global_mean_
        stats["score"] = v / (v + self.m) * r + self.m / (v + self.m) * c
        # Explicit tie-break (score desc, count desc, movie_id asc) so rankings never depend
        # on sort internals or on the row order of the training data.
        stats = stats.reset_index().sort_values(
            ["score", "count", "movie_id"], ascending=[False, False, True]
        )
        self.item_stats_ = stats.set_index("movie_id")
        self.seen_ = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        if movie_id in self.item_stats_.index:
            return float(np.clip(self.item_stats_.at[movie_id, "mean"], 1, 5))
        return self.global_mean_

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        seen = self.seen_.get(user_id, set()) if exclude_seen else set()
        return self._top_k(seen, k)

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        return self._top_k(set(ratings), k)

    def _top_k(self, seen: set, k: int) -> pd.DataFrame:
        mask = ~self.item_stats_.index.isin(list(seen))
        top = self.item_stats_.loc[mask, "score"].head(k)
        return top.rename("score").rename_axis("movie_id").reset_index()
