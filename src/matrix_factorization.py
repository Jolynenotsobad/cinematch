"""Matrix Factorization (Biased FunkSVD via SGD) & TruncatedSVD sanity check (Role 2).

Implements:
- `MatrixFactorization`: biased latent-factor model
      r_hat(u, i) = mu + b_u + b_i + p_u . q_i
  trained with regularized mini-batch SGD in pure NumPy/SciPy (fast, zero
  C-extension dependency issues on Python 3.11+).
- `TruncatedSVDBaseline`: scikit-learn TruncatedSVD on the mean-centered
  user-item matrix as a fast linear algebra sanity check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from src import config
from src.recommenders import RATING_MAX, RATING_MIN, BiasBaseline, _RatingBaseline, _clip


class MatrixFactorization(_RatingBaseline):
    """Biased Matrix Factorization (FunkSVD-style) trained by regularized SGD."""

    name = "matrix_factorization"

    def __init__(
        self,
        n_factors: int = 32,
        lr: float = 0.015,
        reg: float = 0.05,
        n_epochs: int = 30,
        batch_size: int = 128,
        fold_in_reg: float | None = None,
        seed: int = config.SEED,
    ):
        self.n_factors = int(n_factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.fold_in_reg = fold_in_reg
        self.seed = int(seed)

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "MatrixFactorization":
        super().fit(train)
        self.user_ids = np.sort(train["user_id"].unique())
        self._user_pos = {int(u): i for i, u in enumerate(self.user_ids)}
        n_u, n_i = len(self.user_ids), len(self.movie_ids)
        k = self.n_factors

        u_idx = train["user_id"].map(self._user_pos).to_numpy(dtype=np.int64)
        i_idx = train["movie_id"].map(self._movie_pos).to_numpy(dtype=np.int64)
        ratings = train["rating"].to_numpy(dtype=np.float64)
        n_obs = len(ratings)

        rng = np.random.default_rng(self.seed)
        P = rng.normal(0.0, 0.1, size=(n_u, k)).astype(np.float64)
        Q = rng.normal(0.0, 0.1, size=(n_i, k)).astype(np.float64)
        b_u = np.zeros(n_u, dtype=np.float64)
        b_i = np.zeros(n_i, dtype=np.float64)

        lr, reg, mu = self.lr, self.reg, self.mu
        bs = max(1, min(self.batch_size, n_obs))

        for _ in range(self.n_epochs):
            perm = rng.permutation(n_obs)
            for start in range(0, n_obs, bs):
                sl = perm[start : start + bs]
                bu_idx = u_idx[sl]
                bi_idx = i_idx[sl]
                r_batch = ratings[sl]

                p_b = P[bu_idx]
                q_b = Q[bi_idx]
                pred = mu + b_u[bu_idx] + b_i[bi_idx] + np.einsum("ij,ij->i", p_b, q_b)
                err = r_batch - pred

                # Vectorized SGD updates (accumulated safely for any repeated indices)
                np.add.at(b_u, bu_idx, lr * (err - reg * b_u[bu_idx]))
                np.add.at(b_i, bi_idx, lr * (err - reg * b_i[bi_idx]))
                grad_p = err[:, None] * q_b - reg * p_b
                grad_q = err[:, None] * p_b - reg * q_b
                np.add.at(P, bu_idx, lr * grad_p)
                np.add.at(Q, bi_idx, lr * grad_q)

        self.P = P.astype(np.float32)
        self.Q = Q.astype(np.float32)
        self.b_u_arr = b_u.astype(np.float32)
        self.b_i_arr = b_i.astype(np.float32)

        # Store compact per-user rated items for fast app explanations
        self._user_rated: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for uid, grp in train.groupby("user_id"):
            idx = grp["movie_id"].map(self._movie_pos).to_numpy(dtype=np.int32)
            vals = grp["rating"].to_numpy(dtype=np.float32)
            self._user_rated[int(uid)] = (idx, vals)
        return self

    # --------------------------------------------------------- fold-in / explain
    def _fold_in_profile(self, ratings: dict) -> tuple[float, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute ridge-regularized (b_u, p_u) for a new user profile in milliseconds."""
        known = {int(m): float(r) for m, r in ratings.items() if int(m) in self._movie_pos}
        if not known:
            return 0.0, np.zeros(self.n_factors, dtype=np.float64), None, None

        idx = np.array([self._movie_pos[m] for m in known], dtype=np.int64)
        vals = np.array(list(known.values()), dtype=np.float64)
        b_i_known = self.b_i_arr[idx].astype(np.float64)

        b_u = float((vals - self.mu - b_i_known).sum() / (15.0 + len(vals)))
        targets = vals - self.mu - b_u - b_i_known
        Q_sub = self.Q[idx].astype(np.float64)
        # Stronger ridge penalty on short cold-start profiles (< 10 ratings) avoids overfitting
        # rank-k factors when n_factors exceeds the number of rated movies.
        if self.fold_in_reg is not None:
            ridge_lam = float(self.fold_in_reg)
        elif len(known) < 10:
            ridge_lam = max(self.reg, 2.0)
        else:
            ridge_lam = max(self.reg, 0.1)
        ridge = ridge_lam * np.eye(self.n_factors, dtype=np.float64)
        p_u = np.linalg.solve(Q_sub.T @ Q_sub + ridge, Q_sub.T @ targets)
        return b_u, p_u, idx, vals

    def _explain_with_factors(
        self,
        rated_idx: np.ndarray | None,
        rated_vals: np.ndarray | None,
        movie_id: int,
    ) -> str:
        """Explain via top latent-space aligned liked movies from the user's history."""
        col = self._movie_pos.get(int(movie_id))
        if rated_idx is None or len(rated_idx) == 0 or col is None:
            return "Global/item bias prior (no rated history matched in latent space)."
        dots = (self.Q[rated_idx].astype(np.float64) @ self.Q[col].astype(np.float64))
        liked = np.flatnonzero((dots > 0) & (rated_vals >= 4.0))
        if len(liked) == 0:
            liked = np.flatnonzero((dots > 0) & (rated_vals >= 3.0))
        if len(liked) == 0:
            if (rated_vals < 3.0).all():
                return "Latent bias estimate (no liked matches; steered away from your low-rated movies)."
            return "Latent bias estimate aligned with your overall rating level."
        contrib = dots * np.maximum(rated_vals - 2.5, 0.5)
        best = liked[np.argsort(-contrib[liked])[:2]]
        parts = [f"Movie #{int(self.movie_ids[rated_idx[p]])} (rated {rated_vals[p]:.0f}/5)" for p in best]
        return "Latent taste match with " + " and ".join(parts) + "."

    def explain_recommendation(self, user_or_profile: int | dict, movie_id: int) -> str:
        if isinstance(user_or_profile, dict):
            _, _, idx, vals = self._fold_in_profile(user_or_profile)
            return self._explain_with_factors(idx, vals, movie_id)
        idx, vals = self._user_rated.get(int(user_or_profile), (None, None))
        return self._explain_with_factors(idx, vals, movie_id)

    # -------------------------------------------------------------- predict
    def predict(self, user_id: int, movie_id: int) -> float:
        u = self._user_pos.get(int(user_id))
        i = self._movie_pos.get(int(movie_id))
        bu = float(self.b_u_arr[u]) if u is not None else 0.0
        bi = float(self.b_i_arr[i]) if i is not None else 0.0
        dot = float(np.dot(self.P[u], self.Q[i])) if (u is not None and i is not None) else 0.0
        return _clip(self.mu + bu + bi + dot)

    def _score_all(self, user_id: int) -> np.ndarray:
        u = self._user_pos.get(int(user_id))
        if u is None:
            return np.clip(self.mu + self.b_i_arr.astype(np.float64), RATING_MIN, RATING_MAX)
        scores = self.mu + float(self.b_u_arr[u]) + self.b_i_arr.astype(np.float64) + (
            self.Q.astype(np.float64) @ self.P[u].astype(np.float64)
        )
        return np.clip(scores, RATING_MIN, RATING_MAX)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        b_u, p_u, _, _ = self._fold_in_profile(ratings)
        scores = self.mu + b_u + self.b_i_arr.astype(np.float64) + (self.Q.astype(np.float64) @ p_u)
        return np.clip(scores, RATING_MIN, RATING_MAX)

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        exclude = self.seen_.get(int(user_id), set()) if exclude_seen else set()
        idx, vals = self._user_rated.get(int(user_id), (None, None))
        return self._rank(
            self._score_all(user_id),
            k,
            exclude,
            explain_fn=lambda mid: self._explain_with_factors(idx, vals, mid),
        )

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        b_u, p_u, idx, vals = self._fold_in_profile(ratings)
        scores = np.clip(
            self.mu + b_u + self.b_i_arr.astype(np.float64) + (self.Q.astype(np.float64) @ p_u),
            RATING_MIN,
            RATING_MAX,
        )
        return self._rank(
            scores,
            k,
            set(ratings),
            explain_fn=lambda mid: self._explain_with_factors(idx, vals, mid),
        )


class TruncatedSVDBaseline(_RatingBaseline):
    """Truncated SVD on the mean-centered training rating matrix (sanity check)."""

    name = "truncated_svd"

    def __init__(self, n_factors: int = 20, seed: int = config.SEED):
        self.n_factors = int(n_factors)
        self.seed = int(seed)

    def fit(self, train: pd.DataFrame) -> "TruncatedSVDBaseline":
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

        self.user_mean_arr = (R.sum(axis=1) / np.maximum(M.sum(axis=1), 1.0)).astype(np.float32)
        C = (R - self.user_mean_arr[:, None]) * M

        n_comp = max(1, min(self.n_factors, min(n_u, n_i) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        self.U = svd.fit_transform(C).astype(np.float32)
        self.Vt = svd.components_.astype(np.float32)
        self.bias_ = BiasBaseline().fit(train)
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        u = self._user_pos.get(int(user_id))
        i = self._movie_pos.get(int(movie_id))
        if u is None or i is None:
            return self.bias_.predict(user_id, movie_id)
        return _clip(float(self.user_mean_arr[u]) + float(np.dot(self.U[u], self.Vt[:, i])))

    def _score_all(self, user_id: int) -> np.ndarray:
        u = self._user_pos.get(int(user_id))
        if u is None:
            return self.bias_._score_all(user_id)
        scores = float(self.user_mean_arr[u]) + (self.U[u].astype(np.float64) @ self.Vt.astype(np.float64))
        return np.clip(scores, RATING_MIN, RATING_MAX)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        known = {int(m): float(r) for m, r in ratings.items() if int(m) in self._movie_pos}
        if not known:
            return self.bias_._score_profile(ratings)
        vals = np.array(list(known.values()), dtype=np.float64)
        mean_u = float(vals.mean())
        c_u = np.zeros(len(self.movie_ids), dtype=np.float64)
        for m, r in known.items():
            c_u[self._movie_pos[m]] = r - mean_u
        u_vec = c_u @ self.Vt.T.astype(np.float64)
        scores = mean_u + u_vec @ self.Vt.astype(np.float64)
        return np.clip(scores, RATING_MIN, RATING_MAX)
