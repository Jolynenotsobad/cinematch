"""Item-based collaborative filtering (Role 2).

Uses adjusted cosine similarity (subtracting each user's mean rating before
computing cosine between movie columns) with shrinkage n_common / (n_common + lam).

By default (`use_residuals=True`), predicts baseline + similarity-weighted
average of the user's residuals from BiasBaseline:

    r_hat(u, i) = b_ui + sum_j sim(i, j) * (r(u, j) - b_uj) / sum_j |sim(i, j)|

Subtracting baseline biases b_uj removes global movie quality and user generosity
skew before transferring opinions across movies, preventing ItemKNN from losing
to BiasBaseline. Setting `use_residuals=False` reproduces raw-rating averaging
for ablation comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.recommenders import RATING_MAX, RATING_MIN, BiasBaseline, _RatingBaseline


def _shrink_factor(n_common, lam):
    """n / (n + lam), safe when n = 0 and lam = 0 (gives 0 instead of NaN)."""
    n_common = np.asarray(n_common, dtype=np.float64)
    return np.divide(n_common, n_common + lam, out=np.zeros_like(n_common), where=(n_common + lam) > 0)


class ItemKNN(_RatingBaseline):
    name = "item_knn"

    def __init__(self, k: int = 40, shrinkage: float = 10.0, use_residuals: bool = True):
        self.k = k
        self.shrinkage = shrinkage
        self.use_residuals = use_residuals

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "ItemKNN":
        super().fit(train)
        self.user_ids = np.sort(train["user_id"].unique())
        self._user_pos = {int(u): i for i, u in enumerate(self.user_ids)}
        n_u, n_i = len(self.user_ids), len(self.movie_ids)

        u_idx = train["user_id"].map(self._user_pos).to_numpy()
        i_idx = train["movie_id"].map(self._movie_pos).to_numpy()

        R = np.zeros((n_u, n_i), dtype=np.float32)
        R[u_idx, i_idx] = train["rating"].to_numpy(dtype=np.float32)
        M = np.zeros((n_u, n_i), dtype=np.float32)
        M[u_idx, i_idx] = 1.0
        self.R, self.M = R, M

        user_mean = R.sum(axis=1) / np.maximum(M.sum(axis=1), 1)
        C = (R - user_mean[:, None].astype(np.float32)) * M  # adjusted by user mean

        norms = np.linalg.norm(C, axis=0)
        dots = C.T @ C
        denom = np.outer(norms, norms)
        sim = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        sim = sim * _shrink_factor(M.T @ M, self.shrinkage)
        np.fill_diagonal(sim, 0.0)
        self.sim = sim.astype(np.float32)  # ~11 MB for 1,682 movies

        self.bias_ = BiasBaseline().fit(train)
        return self

    # --------------------------------------------------------- core scoring
    def _knn_scores(
        self,
        rated_idx: np.ndarray,
        rated_vals: np.ndarray,
        base_all: np.ndarray,
        base_rated: np.ndarray,
        items=None,
    ):
        """Predict for all movies (or indices `items`) given rated indices/values."""
        S = self.sim if items is None else self.sim[items]
        W = np.maximum(S[:, rated_idx], 0.0)
        k = min(self.k, W.shape[1])
        top = np.argpartition(-W, k - 1, axis=1)[:, :k]
        W_top = np.take_along_axis(W, top, axis=1)

        if self.use_residuals:
            signal_rated = rated_vals - base_rated
        else:
            signal_rated = rated_vals
        r_top = signal_rated[top]

        den = W_top.sum(axis=1)
        num = (W_top * r_top).sum(axis=1)
        has = den > 0
        target_base = base_all if items is None else base_all[items]
        pred = np.full(W.shape[0], np.nan, dtype=np.float64)
        if self.use_residuals:
            pred[has] = target_base[has] + num[has] / den[has]
        else:
            pred[has] = num[has] / den[has]
        return np.clip(pred, RATING_MIN, RATING_MAX), has

    def _user_ratings_and_base(self, user_id: int):
        u = self._user_pos[int(user_id)]
        idx = np.flatnonzero(self.M[u])
        vals = self.R[u, idx].astype(np.float64)
        base_all = self.mu + self.bias_.b_u.get(int(user_id), 0.0) + self.bias_._b_i_arr
        return idx, vals, base_all, base_all[idx]

    def _profile_ratings_and_base(self, ratings: dict):
        known = {int(m): float(r) for m, r in ratings.items() if int(m) in self._movie_pos}
        if not known:
            return None, None, self.bias_._score_profile(ratings), None
        idx = np.array([self._movie_pos[m] for m in known], dtype=np.int64)
        vals = np.array(list(known.values()), dtype=np.float64)
        resid = [r - self.mu - self.bias_.b_i[m] for m, r in known.items()]
        b_u = sum(resid) / (self.bias_.lam_user + len(resid))
        base_all = self.mu + b_u + self.bias_._b_i_arr
        return idx, vals, base_all, base_all[idx]

    def _explain_with_rated(self, rated_idx: np.ndarray | None, rated_vals: np.ndarray | None, movie_id: int) -> str:
        """Cite the top contributing liked movies from the user's rated history."""
        col = self._movie_pos.get(int(movie_id))
        if rated_idx is None or len(rated_idx) == 0 or col is None:
            return "Bias baseline fallback (no similar rated movies)."
        sims = np.maximum(self.sim[col, rated_idx], 0.0)
        # Prefer liked movies (>=4), falling back to neutral (>=3); never cite disliked (<3) movies.
        liked = np.flatnonzero((sims > 0) & (rated_vals >= 4.0))
        if len(liked) == 0:
            liked = np.flatnonzero((sims > 0) & (rated_vals >= 3.0))
        if len(liked) == 0:
            if (rated_vals < 3.0).all():
                return "Bias baseline fallback (no liked matches; avoids movies similar to your low ratings)."
            return "Bias baseline fallback (no similar liked movies)."
        contrib = sims * np.maximum(rated_vals - 2.5, 0.5)
        best_local = liked[np.argsort(-contrib[liked])[:2]]
        parts = [f"Movie #{int(self.movie_ids[rated_idx[p]])} (rated {rated_vals[p]:.0f}/5)" for p in best_local]
        return "Because you rated " + " and ".join(parts) + "."

    def explain_recommendation(self, user_or_profile: int | dict, movie_id: int) -> str:
        """Human-readable item-similarity explanation for a single (user/profile, movie) pair."""
        if isinstance(user_or_profile, dict):
            idx, vals, _, _ = self._profile_ratings_and_base(user_or_profile)
            return self._explain_with_rated(idx, vals, movie_id)
        if int(user_or_profile) not in self._user_pos:
            return "Bias baseline fallback (unknown user)."
        idx, vals, _, _ = self._user_ratings_and_base(int(user_or_profile))
        return self._explain_with_rated(idx, vals, movie_id)

    # -------------------------------------------------------------- predict
    def predict(self, user_id: int, movie_id: int) -> float:
        i = self._movie_pos.get(int(movie_id))
        if int(user_id) not in self._user_pos or i is None:
            return self.bias_.predict(user_id, movie_id)
        idx, vals, base_all, base_rated = self._user_ratings_and_base(int(user_id))
        if len(idx) == 0:
            return self.bias_.predict(user_id, movie_id)
        pred, has = self._knn_scores(idx, vals, base_all, base_rated, items=[i])
        return float(pred[0]) if has[0] else self.bias_.predict(user_id, movie_id)

    def _score_all(self, user_id: int) -> np.ndarray:
        if int(user_id) not in self._user_pos:
            return self.bias_._score_all(user_id)
        idx, vals, base_all, base_rated = self._user_ratings_and_base(int(user_id))
        if len(idx) == 0:
            return self.bias_._score_all(user_id)
        pred, has = self._knn_scores(idx, vals, base_all, base_rated)
        return np.where(has, pred, self.bias_._score_all(user_id))

    def _score_profile(self, ratings: dict) -> np.ndarray:
        idx, vals, base_all, base_rated = self._profile_ratings_and_base(ratings)
        if idx is None:
            return base_all
        pred, has = self._knn_scores(idx, vals, base_all, base_rated)
        return np.where(has, pred, np.clip(base_all, RATING_MIN, RATING_MAX))

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        exclude = self.seen_.get(int(user_id), set()) if exclude_seen else set()
        if int(user_id) in self._user_pos:
            idx, vals, _, _ = self._user_ratings_and_base(int(user_id))
        else:
            idx, vals = None, None
        return self._rank(
            self._score_all(user_id),
            k,
            exclude,
            explain_fn=lambda mid: self._explain_with_rated(idx, vals, mid),
        )

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        idx, vals, _, _ = self._profile_ratings_and_base(ratings)
        return self._rank(
            self._score_profile(ratings),
            k,
            set(ratings),
            explain_fn=lambda mid: self._explain_with_rated(idx, vals, mid),
        )
