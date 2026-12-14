"""User-based collaborative filtering (Role 2).

Idea: to predict what user u will rate movie i, look at the k users most
similar to u who DID rate i, and average their opinions (after removing each
user's personal rating level, i.e. mean-centering):

    r_hat(u, i) = mean(u) + sum_v sim(u,v) * (r(v,i) - mean(v)) / sum_v |sim(u,v)|

Similarity options (all multiplied by shrinkage n_common / (n_common + lam)):
  - "centered_cosine": cosine on mean-centered ratings (default)
  - "cosine":          cosine on raw ratings
  - "pearson":         Pearson correlation over commonly rated movies, requiring
                       at least `min_overlap` common movies (auto-relaxed on short
                       cold-start profiles so 3-4 rating profiles still get matches)

If no positively similar neighbour rated the movie, falls back to BiasBaseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.recommenders import RATING_MAX, RATING_MIN, BiasBaseline, _RatingBaseline


def _shrink_factor(n_common, lam):
    """n / (n + lam), safe when n = 0 and lam = 0 (gives 0 instead of NaN)."""
    n_common = np.asarray(n_common, dtype=np.float64)
    return np.divide(n_common, n_common + lam, out=np.zeros_like(n_common), where=(n_common + lam) > 0)


class UserKNN(_RatingBaseline):
    name = "user_knn"

    def __init__(
        self,
        k: int = 40,
        shrinkage: float = 10.0,
        similarity: str = "centered_cosine",
        min_overlap: int = 5,
    ):
        if similarity not in ("centered_cosine", "cosine", "pearson"):
            raise ValueError("similarity must be 'centered_cosine', 'cosine' or 'pearson'")
        self.k = k
        self.shrinkage = shrinkage
        self.similarity = similarity
        self.min_overlap = min_overlap

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "UserKNN":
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

        n_rated = M.sum(axis=1)
        self.user_mean_arr = (R.sum(axis=1) / np.maximum(n_rated, 1)).astype(np.float32)
        C = (R - self.user_mean_arr[:, None]) * M

        self.R, self.M, self.C = R, M, C
        if self.similarity == "pearson":
            self._R64, self._M64 = R.astype(np.float64), M.astype(np.float64)
            self._R2_64 = self._R64 ** 2
            sim = self._pearson(R, M)
        else:
            self._sim_base = C if self.similarity == "centered_cosine" else R
            self._norms = np.linalg.norm(self._sim_base, axis=1).astype(np.float32)
            dots = self._sim_base @ self._sim_base.T
            denom = np.outer(self._norms, self._norms)
            sim = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
            sim = sim * _shrink_factor(M @ M.T, self.shrinkage)

        np.fill_diagonal(sim, 0.0)
        self.sim = sim.astype(np.float32)
        self.bias_ = BiasBaseline().fit(train)
        return self

    # ------------------------------------------------------------- pearson
    def _pearson(self, Q, Qm, eff_min_overlap: int | None = None):
        """Pearson correlation over common movies, with shrinkage."""
        Q = np.asarray(Q, dtype=np.float64)
        Qm = np.asarray(Qm, dtype=np.float64)
        R, M, R2 = self._R64, self._M64, self._R2_64
        n = Qm @ M.T
        sq, sv = Q @ M.T, Qm @ R.T
        sqv = Q @ R.T
        sq2, sv2 = (Q * Q) @ M.T, Qm @ R2.T
        nn = np.maximum(n, 1.0)
        cov = sqv - sq * sv / nn
        var_q = np.maximum(sq2 - sq * sq / nn, 0.0)
        var_v = np.maximum(sv2 - sv * sv / nn, 0.0)
        denom = np.sqrt(var_q * var_v)
        threshold = self.min_overlap if eff_min_overlap is None else eff_min_overlap
        ok = (denom > 1e-9) & (n >= threshold)
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=ok)
        return (np.clip(corr, -1.0, 1.0) * _shrink_factor(n, self.shrinkage)).astype(np.float32)

    # ------------------------------------------------- similarity for new user
    def _profile_similarity(self, ratings: dict) -> tuple[np.ndarray, float] | tuple[None, float]:
        known = {int(m): float(r) for m, r in ratings.items() if int(m) in self._movie_pos}
        if not known:
            return None, float(self.mu)
        idx = np.array([self._movie_pos[m] for m in known])
        vals = np.array(list(known.values()), dtype=np.float32)
        mean_u = float(vals.mean())

        r = np.zeros(len(self.movie_ids), dtype=np.float32)
        mask = np.zeros_like(r)
        r[idx], mask[idx] = vals, 1.0

        if self.similarity == "pearson":
            # Relax overlap requirement on short cold-start profiles (e.g. 3 ratings)
            eff_min = min(self.min_overlap, max(1, len(known)))
            sim = self._pearson(r[None, :], mask[None, :], eff_min_overlap=eff_min)[0]
        else:
            vec = (r - mean_u) * mask if self.similarity == "centered_cosine" else r
            norm = float(np.linalg.norm(vec))
            if norm == 0:
                return None, mean_u
            sim = (self._sim_base @ vec) / np.where(self._norms > 0, self._norms, np.inf) / norm
            sim = sim * _shrink_factor(self.M @ mask, self.shrinkage)
        return sim.astype(np.float32), mean_u

    # --------------------------------------------------------- core scoring
    def _knn_scores(self, s: np.ndarray, mean_u: float, cols=None):
        """Predict ratings for all items (or `cols`) given similarity vector `s`."""
        nz_u = np.flatnonzero(s > 0)
        n_items = self.M.shape[1] if cols is None else len(cols)
        if len(nz_u) == 0:
            return np.full(n_items, np.nan, dtype=np.float64), np.zeros(n_items, dtype=bool)

        M = self.M[nz_u] if cols is None else self.M[nz_u][:, cols]
        C = self.C[nz_u] if cols is None else self.C[nz_u][:, cols]
        W = s[nz_u, None] * M

        if len(nz_u) > self.k:
            top = np.argpartition(-W, self.k - 1, axis=0)[: self.k]
            W_top = np.take_along_axis(W, top, axis=0)
            C_top = np.take_along_axis(C, top, axis=0)
        else:
            W_top, C_top = W, C

        den = W_top.sum(axis=0)
        num = (W_top * C_top).sum(axis=0)
        has = den > 0
        pred = np.full(n_items, np.nan, dtype=np.float64)
        pred[has] = mean_u + num[has] / den[has]
        return np.clip(pred, RATING_MIN, RATING_MAX), has

    def _explain_with_sim(self, s: np.ndarray | None, movie_id: int) -> str:
        """Report how many similar neighbours rated/liked `movie_id`."""
        col = self._movie_pos.get(int(movie_id))
        if s is None or col is None:
            return "Bias baseline fallback (no similar neighbours rated this movie)."
        pos_weights = np.maximum(s, 0.0) * self.M[:, col]
        nz = np.flatnonzero(pos_weights > 0)
        if len(nz) == 0:
            return "Bias baseline fallback (no similar neighbours rated this movie)."
        top_idx = nz[np.argsort(-pos_weights[nz])[: min(self.k, len(nz))]]
        top_ratings = self.R[top_idx, col]
        n_liked = int((top_ratings >= 4.0).sum())
        avg_r = float(top_ratings.mean())
        return (
            f"Liked (>=4) by {n_liked} of {len(top_idx)} similar neighbours "
            f"(avg {avg_r:.1f}/5 among top neighbours)."
        )

    def explain_recommendation(self, user_or_profile: int | dict, movie_id: int) -> str:
        """Human-readable neighbour explanation for a single (user/profile, movie) pair."""
        if isinstance(user_or_profile, dict):
            sim, _ = self._profile_similarity(user_or_profile)
            return self._explain_with_sim(sim, movie_id)
        u = self._user_pos.get(int(user_or_profile))
        sim = None if u is None else self.sim[u]
        return self._explain_with_sim(sim, movie_id)

    # -------------------------------------------------------------- predict
    def predict(self, user_id: int, movie_id: int) -> float:
        u = self._user_pos.get(int(user_id))
        i = self._movie_pos.get(int(movie_id))
        if u is None or i is None:
            return self.bias_.predict(user_id, movie_id)
        pred, has = self._knn_scores(self.sim[u], float(self.user_mean_arr[u]), cols=[i])
        return float(pred[0]) if has[0] else self.bias_.predict(user_id, movie_id)

    def _score_all(self, user_id: int) -> np.ndarray:
        u = self._user_pos.get(int(user_id))
        if u is None:
            return self.bias_._score_all(user_id)
        pred, has = self._knn_scores(self.sim[u], float(self.user_mean_arr[u]))
        return np.where(has, pred, self.bias_._score_all(user_id))

    def _score_profile(self, ratings: dict) -> np.ndarray:
        sim, mean_u = self._profile_similarity(ratings)
        if sim is None:
            return self.bias_._score_profile(ratings)
        pred, has = self._knn_scores(sim, mean_u)
        return np.where(has, pred, self.bias_._score_profile(ratings))

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        exclude = self.seen_.get(int(user_id), set()) if exclude_seen else set()
        u = self._user_pos.get(int(user_id))
        sim = None if u is None else self.sim[u]
        return self._rank(
            self._score_all(user_id),
            k,
            exclude,
            explain_fn=lambda mid: self._explain_with_sim(sim, mid),
        )

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        sim, mean_u = self._profile_similarity(ratings)
        if sim is None:
            scores = self.bias_._score_profile(ratings)
        else:
            pred, has = self._knn_scores(sim, mean_u)
            scores = np.where(has, pred, self.bias_._score_profile(ratings))
        return self._rank(
            scores,
            k,
            set(ratings),
            explain_fn=lambda mid: self._explain_with_sim(sim, mid),
        )
