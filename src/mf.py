"""Matrix factorization models (Role 2).

MatrixFactorization (FunkSVD with biases, trained with SGD):

    r_hat(u, i) = mu + b_u + b_i + p_u . q_i

Every user u gets a vector p_u and every movie i a vector q_i of `n_factors`
numbers (the "latent factors"). The model learns them so that the dot product
p_u . q_i, added to the biases, reproduces the known ratings. For each train
rating the error e = r - r_hat is computed and everything is nudged a little
(learning rate `lr`) in the direction that reduces e, with a pull toward zero
(`reg`) so the model does not memorise noise.

TruncatedSVDRecommender is a quick sanity check: SVD of the user-mean-centered
rating matrix (missing ratings = 0), keeping the top `n_factors` components.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from src.recommenders import RATING_MAX, RATING_MIN, BiasBaseline, _RatingBaseline


class MatrixFactorization(_RatingBaseline):
    name = "matrix_factorization"

    def __init__(self, n_factors: int = 20, lr: float = 0.01, reg: float = 0.05,
                 n_epochs: int = 20, seed: int = 42, init_std: float = 0.1):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.seed = seed
        self.init_std = init_std

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None) -> "MatrixFactorization":
        """Train with SGD. If `val` is given, validation RMSE after every epoch is
        stored in self.history_ (used to choose the number of epochs)."""
        super().fit(train)  # mu, movie_ids, item_count, _seen
        rng = np.random.default_rng(self.seed)
        self.user_ids = np.sort(train["user_id"].unique())
        self._user_pos = {u: i for i, u in enumerate(self.user_ids)}
        n_u, n_i, f = len(self.user_ids), len(self.movie_ids), self.n_factors

        u_all = train["user_id"].map(self._user_pos).to_numpy()
        i_all = train["movie_id"].map(self._movie_pos).to_numpy()
        r_all = train["rating"].to_numpy(dtype=np.float64)

        P = rng.normal(0, self.init_std, (n_u, f))
        Q = rng.normal(0, self.init_std, (n_i, f))
        bu = [0.0] * n_u
        bi = [0.0] * n_i
        mu, lr, reg = self.mu, self.lr, self.reg

        if val is not None:
            v_u = val["user_id"].map(self._user_pos)
            v_i = val["movie_id"].map(self._movie_pos)
            ok = v_u.notna() & v_i.notna()
            v_u = v_u[ok].to_numpy(dtype=int)
            v_i = v_i[ok].to_numpy(dtype=int)
            v_r = val["rating"].to_numpy(dtype=np.float64)[ok.to_numpy()]
        self.history_ = []

        for _ in range(self.n_epochs):
            order = rng.permutation(len(r_all))
            for u, i, r in zip(u_all[order].tolist(), i_all[order].tolist(), r_all[order].tolist()):
                pu, qi = P[u], Q[i]
                e = r - (mu + bu[u] + bi[i] + pu @ qi)
                bu[u] += lr * (e - reg * bu[u])
                bi[i] += lr * (e - reg * bi[i])
                P[u] = pu + lr * (e * qi - reg * pu)   # both use the OLD pu / qi
                Q[i] = qi + lr * (e * pu - reg * qi)
            if val is not None:
                pred = mu + np.asarray(bu)[v_u] + np.asarray(bi)[v_i] + np.einsum("ij,ij->i", P[v_u], Q[v_i])
                pred = np.clip(pred, RATING_MIN, RATING_MAX)
                self.history_.append(float(np.sqrt(np.mean((pred - v_r) ** 2))))

        self.P, self.Q = P.astype(np.float32), Q.astype(np.float32)
        self.bu, self.bi = np.asarray(bu, dtype=np.float32), np.asarray(bi, dtype=np.float32)
        # kept for explanations ("movies you rated that are close in factor space")
        self._user_ratings = {u: dict(zip(g["movie_id"], g["rating"])) for u, g in train.groupby("user_id")}
        return self

    # -------------------------------------------------------------- predict
    def predict(self, user_id: int, movie_id: int) -> float:
        u = self._user_pos.get(user_id)
        i = self._movie_pos.get(movie_id)
        pred = self.mu
        if u is not None:
            pred += float(self.bu[u])
        if i is not None:
            pred += float(self.bi[i])
        if u is not None and i is not None:
            pred += float(self.P[u] @ self.Q[i])
        return float(np.clip(pred, RATING_MIN, RATING_MAX))

    def _score_all(self, user_id: int) -> np.ndarray:
        u = self._user_pos.get(user_id)
        if u is None:  # unknown user: only the movie biases
            return np.clip(self.mu + self.bi, RATING_MIN, RATING_MAX)
        return np.clip(self.mu + self.bu[u] + self.bi + self.Q @ self.P[u], RATING_MIN, RATING_MAX)

    # ------------------------------------------------- brand-new user (app)
    def _fold_in(self, ratings: dict):
        """Fold-in: keep all movie parameters fixed and solve a small ridge
        regression for the new user's bias and factor vector. Returns (b_u, p_u) or None."""
        known = {m: r for m, r in ratings.items() if m in self._movie_pos}
        if not known:
            return None
        idx = np.array([self._movie_pos[m] for m in known])
        y = np.array(list(known.values()), dtype=np.float64) - self.mu - self.bi[idx]
        X = np.hstack([np.ones((len(idx), 1)), self.Q[idx].astype(np.float64)])  # [1, q_i]
        A = X.T @ X + self.reg * len(idx) * np.eye(X.shape[1])   # same pull toward 0 as in training
        w = np.linalg.solve(A, X.T @ y)                          # [b_u, p_u]
        return float(w[0]), w[1:]

    def _score_profile(self, ratings: dict) -> np.ndarray:
        out = self._fold_in(ratings)
        if out is None:
            return np.clip(self.mu + self.bi, RATING_MIN, RATING_MAX)
        b_u, p_u = out
        return np.clip(self.mu + b_u + self.bi + self.Q @ p_u, RATING_MIN, RATING_MAX)

    # ---------------------------------------------------------- explanation
    def explain(self, movie_id: int, user_id: int | None = None, ratings: dict | None = None,
                n: int = 3) -> dict:
        """Split the prediction into parts (global mean + user bias + movie bias + taste match)
        and list the movies the user rated that are closest to this one in factor space."""
        i = self._movie_pos.get(movie_id)
        if ratings is not None:
            out = self._fold_in(ratings)
            b_u, p_u = out if out is not None else (0.0, np.zeros(self.n_factors))
            rated = {m: r for m, r in ratings.items() if m in self._movie_pos}
        else:
            u = self._user_pos.get(user_id)
            b_u = float(self.bu[u]) if u is not None else 0.0
            p_u = self.P[u].astype(np.float64) if u is not None else np.zeros(self.n_factors)
            rated = self._user_ratings.get(user_id, {})

        result = {"model": self.name, "movie_id": movie_id, "fallback": i is None,
                  "global_mean": self.mu, "user_bias": b_u, "movie_bias": 0.0, "taste_match": 0.0,
                  "predicted": float(np.clip(self.mu + b_u, RATING_MIN, RATING_MAX)),
                  "similar_rated": pd.DataFrame(columns=["movie_id", "user_rating", "factor_similarity"])}
        if i is None:
            return result
        qi = self.Q[i].astype(np.float64)
        movie_bias, taste = float(self.bi[i]), float(p_u @ qi)
        result.update({"movie_bias": movie_bias, "taste_match": taste,
                       "predicted": float(np.clip(self.mu + b_u + movie_bias + taste, RATING_MIN, RATING_MAX))})

        rows = []
        for m, r in rated.items():
            if m == movie_id or m not in self._movie_pos:
                continue
            qj = self.Q[self._movie_pos[m]].astype(np.float64)
            denom = np.linalg.norm(qi) * np.linalg.norm(qj)
            rows.append((m, r, float(qi @ qj / denom) if denom > 0 else 0.0))
        table = pd.DataFrame(rows, columns=["movie_id", "user_rating", "factor_similarity"])
        table = table[table.factor_similarity > 0].sort_values("factor_similarity", ascending=False)
        result["similar_rated"] = table.head(n).reset_index(drop=True)
        return result


class TruncatedSVDRecommender(_RatingBaseline):
    """Sanity check: SVD of the user-mean-centered matrix (missing = 0)."""

    name = "truncated_svd"

    def __init__(self, n_factors: int = 20):
        self.n_factors = n_factors

    def fit(self, train: pd.DataFrame) -> "TruncatedSVDRecommender":
        super().fit(train)
        self.user_ids = np.sort(train["user_id"].unique())
        self._user_pos = {u: i for i, u in enumerate(self.user_ids)}
        n_u, n_i = len(self.user_ids), len(self.movie_ids)
        u_idx = train["user_id"].map(self._user_pos).to_numpy()
        i_idx = train["movie_id"].map(self._movie_pos).to_numpy()

        R = np.zeros((n_u, n_i))
        M = np.zeros((n_u, n_i))
        R[u_idx, i_idx] = train["rating"].to_numpy(dtype=np.float64)
        M[u_idx, i_idx] = 1.0
        self.user_mean = R.sum(axis=1) / np.maximum(M.sum(axis=1), 1)
        X = (R - self.user_mean[:, None]) * M

        k = min(self.n_factors, min(X.shape) - 1)
        U, s, Vt = svds(X, k=k)
        self.Vt = Vt.astype(np.float32)                                   # (k, n_items)
        self.recon = ((U * s) @ Vt + self.user_mean[:, None]).astype(np.float32)
        self.bias_ = BiasBaseline().fit(train)                            # fallback
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        u = self._user_pos.get(user_id)
        i = self._movie_pos.get(movie_id)
        if u is None or i is None:
            return self.bias_.predict(user_id, movie_id)
        return float(np.clip(self.recon[u, i], RATING_MIN, RATING_MAX))

    def _score_all(self, user_id: int) -> np.ndarray:
        u = self._user_pos.get(user_id)
        if u is None:
            return self.bias_._score_all(user_id)
        return np.clip(self.recon[u], RATING_MIN, RATING_MAX).astype(np.float64)

    def _score_profile(self, ratings: dict) -> np.ndarray:
        known = {m: r for m, r in ratings.items() if m in self._movie_pos}
        if not known:
            return self.bias_._score_profile(ratings)
        idx = np.array([self._movie_pos[m] for m in known])
        vals = np.array(list(known.values()), dtype=np.float64)
        mean_u = vals.mean()
        x = np.zeros(len(self.movie_ids))
        x[idx] = vals - mean_u
        p = x @ self.Vt.T                      # the user's coordinates in factor space
        return np.clip(mean_u + p @ self.Vt, RATING_MIN, RATING_MAX)
