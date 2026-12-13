"""Item-based collaborative filtering (Role 2).

Idea: to predict what user u will rate movie i, look at the k movies MOST
SIMILAR to i that u has already rated, and average u's own ratings of them,
weighted by similarity.

    r_hat(u, i) = sum_j sim(i,j) * r(u,j) / sum_j |sim(i,j)|     (j in k nearest rated by u)

Similarity = ADJUSTED cosine: ratings are centered by each USER's mean first
(removes "this user is generous / harsh"), then cosine between movie columns,
then shrunk by  n_common / (n_common + lam)  (n_common = users who rated both).

Why item-based is cheap here: there are only 1,682 movies, so the item-item
matrix is 1,682 x 1,682 (about 11 MB in float32) and can be precomputed once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.recommenders import RATING_MAX, RATING_MIN, BiasBaseline, _RatingBaseline


def _shrink_factor(n_common, lam):
    """n / (n + lam), safe when n = 0 and lam = 0 (gives 0 instead of NaN)."""
    n_common = np.asarray(n_common, dtype=np.float64)
    return np.divide(n_common, n_common + lam, out=np.zeros_like(n_common),
                     where=(n_common + lam) > 0)


class ItemKNN(_RatingBaseline):
    name = "item_knn"

    def __init__(self, k: int = 40, shrinkage: float = 10.0):
        self.k = k
        self.shrinkage = shrinkage

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "ItemKNN":
        super().fit(train)  # mu, movie_ids, item_count, _seen
        self.user_ids = np.sort(train["user_id"].unique())
        self._user_pos = {u: i for i, u in enumerate(self.user_ids)}
        n_u, n_i = len(self.user_ids), len(self.movie_ids)

        u_idx = train["user_id"].map(self._user_pos).to_numpy()
        i_idx = train["movie_id"].map(self._movie_pos).to_numpy()

        R = np.zeros((n_u, n_i), dtype=np.float32)
        R[u_idx, i_idx] = train["rating"].to_numpy(dtype=np.float32)
        M = np.zeros((n_u, n_i), dtype=np.float32)
        M[u_idx, i_idx] = 1.0
        self.R, self.M = R, M

        user_mean = R.sum(axis=1) / np.maximum(M.sum(axis=1), 1)
        C = (R - user_mean[:, None].astype(np.float32)) * M   # center by USER mean

        norms = np.linalg.norm(C, axis=0)                      # one norm per movie
        dots = C.T @ C                                         # (n_i x n_i)
        denom = np.outer(norms, norms)
        sim = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        sim = sim * _shrink_factor(M.T @ M, self.shrinkage)
        np.fill_diagonal(sim, 0.0)
        self.sim = sim.astype(np.float32)                      # ~11 MB for 1,682 movies

        self.bias_ = BiasBaseline().fit(train)                 # fallback
        return self

    # --------------------------------------------------------- core scoring
    def _knn_scores(self, rated_idx: np.ndarray, rated_vals: np.ndarray, items=None):
        """Predict for all movies (or the movie indices `items`), given the
        user's rated movie indices and their ratings."""
        S = self.sim if items is None else self.sim[items]
        W = np.maximum(S[:, rated_idx], 0.0)           # (n_items, n_rated), positive sims only
        k = min(self.k, W.shape[1])
        top = np.argpartition(-W, k - 1, axis=1)[:, :k]  # k nearest rated movies per item
        W_top = np.take_along_axis(W, top, axis=1)
        r_top = rated_vals[top]

        den = W_top.sum(axis=1)
        num = (W_top * r_top).sum(axis=1)
        has = den > 0
        pred = np.full(W.shape[0], np.nan, dtype=np.float64)
        pred[has] = num[has] / den[has]
        return np.clip(pred, RATING_MIN, RATING_MAX), has

    def _user_ratings(self, user_id: int):
        u = self._user_pos[user_id]
        idx = np.flatnonzero(self.M[u])
        return idx, self.R[u, idx]

    # -------------------------------------------------------------- predict
    def predict(self, user_id: int, movie_id: int) -> float:
        i = self._movie_pos.get(movie_id)
        if user_id not in self._user_pos or i is None:
            return self.bias_.predict(user_id, movie_id)
        idx, vals = self._user_ratings(user_id)
        pred, has = self._knn_scores(idx, vals, items=[i])
        return float(pred[0]) if has[0] else self.bias_.predict(user_id, movie_id)

    def _score_all(self, user_id: int) -> np.ndarray:
        if user_id not in self._user_pos:
            return self.bias_._score_all(user_id)
        idx, vals = self._user_ratings(user_id)
        pred, has = self._knn_scores(idx, vals)
        return np.where(has, pred, self.bias_._score_all(user_id))

    # ------------------------------------------------- brand-new user (app)
    def _score_profile(self, ratings: dict) -> np.ndarray:
        known = {m: r for m, r in ratings.items() if m in self._movie_pos}
        if not known:
            return self.bias_._score_profile(ratings)
        idx = np.array([self._movie_pos[m] for m in known])
        vals = np.array(list(known.values()), dtype=np.float32)
        pred, has = self._knn_scores(idx, vals)
        return np.where(has, pred, self.bias_._score_profile(ratings))

    # ---------------------------------------------------------- explanation
    def explain(self, movie_id: int, user_id: int | None = None, ratings: dict | None = None,
                n: int = 3) -> dict:
        """Why was this movie predicted? Lists the movies the user rated that pushed the
        prediction most ("because you rated X"), with their rating, similarity to the
        target movie and share of the prediction weight. Pass user_id or ratings={movie_id: rating}."""
        i = self._movie_pos.get(movie_id)
        if ratings is not None:
            known = {m: r for m, r in ratings.items() if m in self._movie_pos}
            idx = np.array([self._movie_pos[m] for m in known], dtype=int)
            vals = np.array(list(known.values()), dtype=np.float32)
            predicted = float(self._score_profile(ratings)[i]) if i is not None else self.mu
        else:
            predicted = self.predict(user_id, movie_id)
            if user_id in self._user_pos:
                idx, vals = self._user_ratings(user_id)
            else:
                idx, vals = np.array([], dtype=int), np.array([], dtype=np.float32)

        result = {"model": self.name, "movie_id": movie_id, "predicted": predicted, "fallback": True,
                  "because_you_rated": pd.DataFrame(columns=["movie_id", "user_rating", "similarity", "weight_share"])}
        if i is None or len(idx) == 0:
            return result
        w = np.maximum(self.sim[i, idx], 0.0)
        k = min(self.k, len(w))
        top = np.argpartition(-w, k - 1)[:k]
        top = top[w[top] > 0]
        if len(top) == 0:
            return result
        table = pd.DataFrame({
            "movie_id": self.movie_ids[idx[top]],
            "user_rating": vals[top],
            "similarity": w[top],
            "weight_share": w[top] / w[top].sum(),
        }).sort_values("weight_share", ascending=False).head(n).reset_index(drop=True)
        result.update({"fallback": False, "because_you_rated": table})
        return result
