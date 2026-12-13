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


# =====================================================================
# ROLE 2: rating baselines (GlobalMean, UserMean, ItemMean, BiasBaseline)
# =====================================================================
RATING_MIN, RATING_MAX = 1.0, 5.0


def _clip(x: float) -> float:
    return float(np.clip(x, RATING_MIN, RATING_MAX))


class _RatingBaseline(BaseRecommender):
    """Common plumbing for rating baselines and collaborative filtering models.

    Subclasses implement predict(), _score_all(), and _score_profile().
    """

    def fit(self, train: pd.DataFrame) -> "_RatingBaseline":
        self.mu = float(train["rating"].mean())
        counts = train.groupby("movie_id").size()
        self.movie_ids = np.sort(counts.index.to_numpy())
        self.item_count = counts.reindex(self.movie_ids).to_numpy()  # for tie-breaks
        self._movie_pos = {int(m): i for i, m in enumerate(self.movie_ids)}
        self.seen_ = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        self._seen = self.seen_
        return self

    def _score_all(self, user_id: int) -> np.ndarray:
        return np.array([self.predict(user_id, int(m)) for m in self.movie_ids], dtype=float)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        raise NotImplementedError

    def _rank(
        self,
        scores,
        k: int,
        exclude: set,
        explain_fn=None,
    ) -> pd.DataFrame:
        scores = np.clip(np.asarray(scores, dtype=float), RATING_MIN, RATING_MAX)
        idx = [self._movie_pos[int(m)] for m in exclude if int(m) in self._movie_pos]
        if idx:
            scores[idx] = -np.inf
        # Deterministic tie-break: score desc, item_count desc, movie_id asc
        order = np.lexsort((self.movie_ids, -self.item_count, -scores))
        order = order[np.isfinite(scores[order])][:k]
        out = pd.DataFrame({
            "movie_id": self.movie_ids[order],
            "score": scores[order],
        })
        if explain_fn is not None and not out.empty:
            out["explanation"] = [explain_fn(int(mid)) for mid in out["movie_id"]]
        return out

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        exclude = self.seen_.get(user_id, set()) if exclude_seen else set()
        return self._rank(self._score_all(user_id), k, exclude)

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        return self._rank(self._score_profile(ratings), k, set(ratings))


class GlobalMean(_RatingBaseline):
    """Everybody gives every movie the global average."""

    name = "global_mean"

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.mu)

    def _score_all(self, user_id: int) -> np.ndarray:
        return np.full(len(self.movie_ids), _clip(self.mu), dtype=float)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        return np.full(len(self.movie_ids), _clip(self.mu), dtype=float)


class UserMean(_RatingBaseline):
    """A generous user rates everything high."""

    name = "user_mean"

    def fit(self, train: pd.DataFrame) -> "UserMean":
        super().fit(train)
        self.user_mean = train.groupby("user_id")["rating"].mean().to_dict()
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.user_mean.get(user_id, self.mu))

    def _score_all(self, user_id: int) -> np.ndarray:
        return np.full(len(self.movie_ids), _clip(self.user_mean.get(user_id, self.mu)), dtype=float)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        m = float(np.mean(list(ratings.values()))) if ratings else self.mu
        return np.full(len(self.movie_ids), _clip(m), dtype=float)


class ItemMean(_RatingBaseline):
    """A good movie gets high ratings from everybody."""

    name = "item_mean"

    def fit(self, train: pd.DataFrame) -> "ItemMean":
        super().fit(train)
        self.item_mean = train.groupby("movie_id")["rating"].mean().to_dict()
        self._item_mean_arr = np.clip(
            np.array([self.item_mean[int(m)] for m in self.movie_ids], dtype=float),
            RATING_MIN,
            RATING_MAX,
        )
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.item_mean.get(movie_id, self.mu))

    def _score_all(self, user_id: int) -> np.ndarray:
        return self._item_mean_arr

    def _score_profile(self, ratings: dict) -> np.ndarray:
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
        for _ in range(self.n_iter):
            g = (df["r0"] - df["user_id"].map(b_u)).groupby(df["movie_id"])
            b_i = g.sum() / (self.lam_item + g.size())
            g = (df["r0"] - df["movie_id"].map(b_i)).groupby(df["user_id"])
            b_u = g.sum() / (self.lam_user + g.size())
        self.b_u = {int(k): float(v) for k, v in b_u.to_dict().items()}
        self.b_i = {int(k): float(v) for k, v in b_i.to_dict().items()}
        self._b_i_arr = np.array([self.b_i[int(m)] for m in self.movie_ids], dtype=float)
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.mu + self.b_u.get(int(user_id), 0.0) + self.b_i.get(int(movie_id), 0.0))

    def _score_all(self, user_id: int) -> np.ndarray:
        return np.clip(self.mu + self.b_u.get(int(user_id), 0.0) + self._b_i_arr, RATING_MIN, RATING_MAX)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        known = {int(m): float(r) for m, r in ratings.items() if int(m) in self.b_i}
        if known:
            resid = [r - self.mu - self.b_i[m] for m, r in known.items()]
            b_u = sum(resid) / (self.lam_user + len(resid))
        else:
            b_u = 0.0
        return np.clip(self.mu + b_u + self._b_i_arr, RATING_MIN, RATING_MAX)
