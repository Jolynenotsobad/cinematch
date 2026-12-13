"""User-based collaborative filtering (Role 2).

Idea: to predict what user u will rate movie i, look at the k users most
similar to u who DID rate i, and average their opinions (after removing each
user's personal rating level, i.e. mean-centering).

    r_hat(u, i) = mean(u) + sum_v sim(u,v) * (r(v,i) - mean(v)) / sum_v |sim(u,v)|

Similarity = cosine on mean-centered ratings, multiplied by a shrinkage
factor  n_common / (n_common + lam)  so that two users who share only 2-3
movies do not get a huge similarity by luck.

If no neighbour exists (new movie, nobody similar rated it), we fall back to
the BiasBaseline prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.recommenders import RATING_MAX, RATING_MIN, BiasBaseline, _RatingBaseline


class UserKNN(_RatingBaseline):
    name = "user_knn"

    def __init__(self, k: int = 40, shrinkage: float = 10.0,
                 similarity: str = "centered_cosine"):
        if similarity not in ("centered_cosine", "cosine"):
            raise ValueError("similarity must be 'centered_cosine' or 'cosine'")
        self.k = k
        self.shrinkage = shrinkage
        self.similarity = similarity

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "UserKNN":
        super().fit(train)  # mu, movie_ids, item_count, _seen
        self.user_ids = np.sort(train["user_id"].unique())
        self._user_pos = {u: i for i, u in enumerate(self.user_ids)}
        n_u, n_i = len(self.user_ids), len(self.movie_ids)

        u_idx = train["user_id"].map(self._user_pos).to_numpy()
        i_idx = train["movie_id"].map(self._movie_pos).to_numpy()

        R = np.zeros((n_u, n_i), dtype=np.float32)   # raw ratings (0 = missing)
        R[u_idx, i_idx] = train["rating"].to_numpy(dtype=np.float32)
        M = np.zeros((n_u, n_i), dtype=np.float32)   # 1 where rated
        M[u_idx, i_idx] = 1.0

        n_rated = M.sum(axis=1)
        self.user_mean_arr = (R.sum(axis=1) / np.maximum(n_rated, 1)).astype(np.float32)
        C = (R - self.user_mean_arr[:, None]) * M     # mean-centered, 0 if missing

        self.M, self.C = M, C
        # vectors used for similarity (centered or raw)
        self._sim_base = C if self.similarity == "centered_cosine" else R
        self._norms = np.linalg.norm(self._sim_base, axis=1).astype(np.float32)

        # user-user similarity with shrinkage (943 x 943 -> tiny)
        dots = self._sim_base @ self._sim_base.T
        denom = np.outer(self._norms, self._norms)
        sim = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        n_common = M @ M.T
        sim *= n_common / (n_common + self.shrinkage)
        np.fill_diagonal(sim, 0.0)  # a user is not his own neighbour
        self.sim = sim.astype(np.float32)

        self.bias_ = BiasBaseline().fit(train)  # fallback model
        return self

    # --------------------------------------------------------- core scoring
    def _knn_scores(self, s: np.ndarray, mean_u: float, cols=None):
        """Predict ratings for all items (or the item columns `cols`) given a
        similarity vector `s` between the target user and every train user.

        Returns (scores, has_neighbour_mask)."""
        M = self.M if cols is None else self.M[:, cols]
        C = self.C if cols is None else self.C[:, cols]

        pos = np.maximum(s, 0.0)[:, None]              # only positively similar users
        W = pos * M                                    # weight of v for item i (0 if v didn't rate i)
        k = min(self.k, W.shape[0])
        top = np.argpartition(-W, k - 1, axis=0)[:k]   # k best neighbours per item
        W_top = np.take_along_axis(W, top, axis=0)
        C_top = np.take_along_axis(C, top, axis=0)

        den = W_top.sum(axis=0)
        num = (W_top * C_top).sum(axis=0)
        has = den > 0
        pred = np.full(W.shape[1], np.nan, dtype=np.float64)
        pred[has] = mean_u + num[has] / den[has]
        return np.clip(pred, RATING_MIN, RATING_MAX), has

    # -------------------------------------------------------------- predict
    def predict(self, user_id: int, movie_id: int) -> float:
        u = self._user_pos.get(user_id)
        i = self._movie_pos.get(movie_id)
        if u is None or i is None:
            return self.bias_.predict(user_id, movie_id)
        pred, has = self._knn_scores(self.sim[u], float(self.user_mean_arr[u]), cols=[i])
        return float(pred[0]) if has[0] else self.bias_.predict(user_id, movie_id)

    def _score_all(self, user_id: int) -> np.ndarray:
        u = self._user_pos.get(user_id)
        if u is None:
            return self.bias_._score_all(user_id)
        pred, has = self._knn_scores(self.sim[u], float(self.user_mean_arr[u]))
        return np.where(has, pred, self.bias_._score_all(user_id))

    # ------------------------------------------------- brand-new user (app)
    def _score_profile(self, ratings: dict) -> np.ndarray:
        known = {m: r for m, r in ratings.items() if m in self._movie_pos}
        if not known:
            return self.bias_._score_profile(ratings)
        idx = np.array([self._movie_pos[m] for m in known])
        vals = np.array(list(known.values()), dtype=np.float32)
        mean_u = float(vals.mean())

        r = np.zeros(len(self.movie_ids), dtype=np.float32)
        mask = np.zeros_like(r)
        r[idx], mask[idx] = vals, 1.0
        vec = (r - mean_u) * mask if self.similarity == "centered_cosine" else r

        norm = float(np.linalg.norm(vec))
        if norm == 0:  # e.g. every rating identical -> centered vector is all zeros
            return self.bias_._score_profile(ratings)
        sim = (self._sim_base @ vec) / np.where(self._norms > 0, self._norms, np.inf) / norm
        n_common = self.M @ mask
        sim = sim * n_common / (n_common + self.shrinkage)

        pred, has = self._knn_scores(sim.astype(np.float32), mean_u)
        return np.where(has, pred, self.bias_._score_profile(ratings))
