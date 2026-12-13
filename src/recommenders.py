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
        self.item_stats_ = stats.sort_values("score", ascending=False)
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


# =====================================================================
# ROLE 2: rating baselines (GlobalMean, UserMean, ItemMean, BiasBaseline)
# =====================================================================
RATING_MIN, RATING_MAX = 1.0, 5.0


def _clip(x: float) -> float:
    return float(np.clip(x, RATING_MIN, RATING_MAX))


class _RatingBaseline(BaseRecommender):
    """Common plumbing for the rating baselines (not used directly).

    Subclasses implement predict(), _score_all() and _score_profile().
    """

    def fit(self, train: pd.DataFrame) -> "_RatingBaseline":
        self.mu = float(train["rating"].mean())
        counts = train.groupby("movie_id").size()
        self.movie_ids = np.sort(counts.index.to_numpy())
        self.item_count = counts.reindex(self.movie_ids).to_numpy()  # for tie-breaks
        self._movie_pos = {m: i for i, m in enumerate(self.movie_ids)}
        self._seen = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        return self

    def _score_all(self, user_id: int) -> np.ndarray:
        return np.array([self.predict(user_id, m) for m in self.movie_ids])

    def _score_profile(self, ratings: dict) -> np.ndarray:
        raise NotImplementedError

    def _rank(self, scores, k: int, exclude: set) -> pd.DataFrame:
        scores = np.asarray(scores, dtype=float).copy()
        idx = [self._movie_pos[m] for m in exclude if m in self._movie_pos]
        scores[idx] = -np.inf
        order = np.lexsort((-self.item_count, -scores))[:k]  # ties -> most popular
        order = order[np.isfinite(scores[order])]
        return pd.DataFrame({"movie_id": self.movie_ids[order], "score": scores[order]})

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        exclude = self._seen.get(user_id, set()) if exclude_seen else set()
        return self._rank(self._score_all(user_id), k, exclude)

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        return self._rank(self._score_profile(ratings), k, set(ratings))


class GlobalMean(_RatingBaseline):
    """Everybody gives every movie the global average."""

    name = "global_mean"

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.mu)

    def _score_all(self, user_id):
        return np.full(len(self.movie_ids), self.mu)

    def _score_profile(self, ratings):
        return np.full(len(self.movie_ids), self.mu)


class UserMean(_RatingBaseline):
    """A generous user rates everything high."""

    name = "user_mean"

    def fit(self, train: pd.DataFrame) -> "UserMean":
        super().fit(train)
        self.user_mean = train.groupby("user_id")["rating"].mean().to_dict()
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.user_mean.get(user_id, self.mu))

    def _score_all(self, user_id):
        return np.full(len(self.movie_ids), self.user_mean.get(user_id, self.mu))

    def _score_profile(self, ratings):
        m = float(np.mean(list(ratings.values()))) if ratings else self.mu
        return np.full(len(self.movie_ids), m)


class ItemMean(_RatingBaseline):
    """A good movie gets high ratings from everybody."""

    name = "item_mean"

    def fit(self, train: pd.DataFrame) -> "ItemMean":
        super().fit(train)
        self.item_mean = train.groupby("movie_id")["rating"].mean().to_dict()
        self._item_mean_arr = np.array([self.item_mean[m] for m in self.movie_ids])
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.item_mean.get(movie_id, self.mu))

    def _score_all(self, user_id):
        return self._item_mean_arr

    def _score_profile(self, ratings):
        return self._item_mean_arr


class BiasBaseline(_RatingBaseline):
    """r_hat(u, i) = mu + b_u + b_i, with shrinkage.

    b_i = sum(r - mu - b_u) / (lam_item + n_i)
    b_u = sum(r - mu - b_i) / (lam_user + n_u)
    The lambda pulls biases of users/movies with few ratings toward 0.
    """

    name = "bias_baseline"

    def __init__(self, lam_item: float = 10.0, lam_user: float = 15.0, n_iter: int = 10):
        self.lam_item = lam_item
        self.lam_user = lam_user
        self.n_iter = n_iter

    def fit(self, train: pd.DataFrame) -> "BiasBaseline":
        super().fit(train)
        df = train[["user_id", "movie_id", "rating"]].copy()
        df["r0"] = df["rating"] - self.mu
        b_u = pd.Series(0.0, index=df["user_id"].unique())
        b_i = pd.Series(0.0, index=self.movie_ids)
        for _ in range(self.n_iter):  # alternate between the two biases
            g = (df["r0"] - df["user_id"].map(b_u)).groupby(df["movie_id"])
            b_i = g.sum() / (self.lam_item + g.size())
            g = (df["r0"] - df["movie_id"].map(b_i)).groupby(df["user_id"])
            b_u = g.sum() / (self.lam_user + g.size())
        self.b_u = b_u.to_dict()
        self.b_i = b_i.to_dict()
        self._b_i_arr = np.array([self.b_i[m] for m in self.movie_ids])
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        # unknown user / movie -> bias 0 (falls back to the global mean)
        return _clip(self.mu + self.b_u.get(user_id, 0.0) + self.b_i.get(movie_id, 0.0))

    def _score_all(self, user_id):
        return np.clip(self.mu + self.b_u.get(user_id, 0.0) + self._b_i_arr,
                       RATING_MIN, RATING_MAX)

    def _score_profile(self, ratings):
        known = {m: r for m, r in ratings.items() if m in self.b_i}
        if known:
            resid = [r - self.mu - self.b_i[m] for m, r in known.items()]
            b_u = sum(resid) / (self.lam_user + len(resid))
        else:
            b_u = 0.0
        return np.clip(self.mu + b_u + self._b_i_arr, RATING_MIN, RATING_MAX)
