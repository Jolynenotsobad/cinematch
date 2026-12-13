"""User-based collaborative filtering (Role 2).

Idea: to predict what user u will rate movie i, look at the k users most
similar to u who DID rate i, and average their opinions (after removing each
user's personal rating level, i.e. mean-centering).

    r_hat(u, i) = mean(u) + sum_v sim(u,v) * (r(v,i) - mean(v)) / sum_v |sim(u,v)|

Similarity options (all multiplied by a shrinkage factor
n_common / (n_common + lam), so two users who share only 2-3 movies do not
get a huge similarity by luck):
  - "centered_cosine": cosine on mean-centered ratings (default)
  - "cosine":          cosine on raw ratings
  - "pearson":         Pearson correlation over the movies BOTH users rated,
                       ignored when they share fewer than `min_overlap` movies

If no neighbour exists (new movie, nobody similar rated it), we fall back to
the BiasBaseline prediction.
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


class UserKNN(_RatingBaseline):
    name = "user_knn"

    def __init__(self, k: int = 40, shrinkage: float = 10.0,
                 similarity: str = "centered_cosine", min_overlap: int = 5):
        if similarity not in ("centered_cosine", "cosine", "pearson"):
            raise ValueError("similarity must be 'centered_cosine', 'cosine' or 'pearson'")
        self.k = k
        self.shrinkage = shrinkage
        self.similarity = similarity
        self.min_overlap = min_overlap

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

        self.R, self.M, self.C = R, M, C
        if self.similarity == "pearson":
            self._R64, self._M64 = R.astype(np.float64), M.astype(np.float64)
            self._R2_64 = self._R64 ** 2
            sim = self._pearson(R, M)
        else:
            # vectors used for similarity (centered or raw)
            self._sim_base = C if self.similarity == "centered_cosine" else R
            self._norms = np.linalg.norm(self._sim_base, axis=1).astype(np.float32)
            dots = self._sim_base @ self._sim_base.T
            denom = np.outer(self._norms, self._norms)
            sim = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
            sim = sim * _shrink_factor(M @ M.T, self.shrinkage)
        np.fill_diagonal(sim, 0.0)  # a user is not his own neighbour
        self.sim = sim.astype(np.float32)  # 943 x 943 -> tiny

        self.bias_ = BiasBaseline().fit(train)  # fallback model
        return self

    # ------------------------------------------------------------- pearson
    def _pearson(self, Q, Qm):
        """Pearson correlation between each query user (rows of Q, mask Qm) and
        every train user, computed ONLY on the movies both rated, then shrunk.
        Pairs with fewer than `min_overlap` common movies get similarity 0."""
        Q = np.asarray(Q, dtype=np.float64)
        Qm = np.asarray(Qm, dtype=np.float64)
        R, M, R2 = self._R64, self._M64, self._R2_64
        n = Qm @ M.T                       # number of common movies
        sq, sv = Q @ M.T, Qm @ R.T         # sums of each side's ratings on common movies
        sqv = Q @ R.T                      # sum of products
        sq2, sv2 = (Q * Q) @ M.T, Qm @ R2.T
        nn = np.maximum(n, 1.0)
        cov = sqv - sq * sv / nn
        var_q = np.maximum(sq2 - sq * sq / nn, 0.0)
        var_v = np.maximum(sv2 - sv * sv / nn, 0.0)
        denom = np.sqrt(var_q * var_v)
        ok = (denom > 1e-9) & (n >= self.min_overlap)
        corr = np.divide(cov, denom, out=np.zeros_like(cov), where=ok)
        return (np.clip(corr, -1.0, 1.0) * _shrink_factor(n, self.shrinkage)).astype(np.float32)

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
    def _profile_similarity(self, ratings: dict):
        """Similarity between a new profile and every train user, or None if the
        profile cannot be compared (no known movie / all ratings identical)."""
        known = {m: r for m, r in ratings.items() if m in self._movie_pos}
        if not known:
            return None
        idx = np.array([self._movie_pos[m] for m in known])
        vals = np.array(list(known.values()), dtype=np.float32)
        mean_u = float(vals.mean())

        r = np.zeros(len(self.movie_ids), dtype=np.float32)
        mask = np.zeros_like(r)
        r[idx], mask[idx] = vals, 1.0
        if self.similarity == "pearson":
            sim = self._pearson(r[None, :], mask[None, :])[0]
        else:
            vec = (r - mean_u) * mask if self.similarity == "centered_cosine" else r
            norm = float(np.linalg.norm(vec))
            if norm == 0:  # e.g. every rating identical -> centered vector is all zeros
                return None
            sim = (self._sim_base @ vec) / np.where(self._norms > 0, self._norms, np.inf) / norm
            sim = sim * _shrink_factor(self.M @ mask, self.shrinkage)
        return sim.astype(np.float32), mean_u

    def _score_profile(self, ratings: dict) -> np.ndarray:
        out = self._profile_similarity(ratings)
        if out is None:
            return self.bias_._score_profile(ratings)
        sim, mean_u = out
        pred, has = self._knn_scores(sim, mean_u)
        return np.where(has, pred, self.bias_._score_profile(ratings))

    # ---------------------------------------------------------- explanation
    def explain(self, movie_id: int, user_id: int | None = None, ratings: dict | None = None,
                n: int = 3, like_threshold: float = 4.0) -> dict:
        """Why was this movie predicted? Reports how many of the k most similar users
        who rated it liked it (rating >= like_threshold). Pass user_id for a train user
        or ratings={movie_id: rating} for a new profile."""
        i = self._movie_pos.get(movie_id)
        if ratings is not None:
            predicted = float(self._score_profile(ratings)[i]) if i is not None else self.mu
            out = self._profile_similarity(ratings)
            sim = out[0] if out is not None else None
        else:
            predicted = self.predict(user_id, movie_id)
            u = self._user_pos.get(user_id)
            sim = self.sim[u] if u is not None else None

        result = {"model": self.name, "movie_id": movie_id, "predicted": predicted, "fallback": True,
                  "n_neighbors": 0, "n_liked": 0, "share_liked": None, "neighbor_mean_rating": None,
                  "neighbors": pd.DataFrame(columns=["user_id", "similarity", "rating"])}
        if sim is None or i is None:
            return result
        w = np.maximum(sim, 0.0) * self.M[:, i]
        k = min(self.k, len(w))
        top = np.argpartition(-w, k - 1)[:k]
        top = top[w[top] > 0]
        if len(top) == 0:
            return result
        r = self.R[top, i]
        table = pd.DataFrame({"user_id": self.user_ids[top], "similarity": w[top], "rating": r})
        result.update({
            "fallback": False,
            "n_neighbors": int(len(top)),
            "n_liked": int((r >= like_threshold).sum()),
            "share_liked": float((r >= like_threshold).mean()),
            "neighbor_mean_rating": float(r.mean()),
            "neighbors": table.sort_values("similarity", ascending=False).head(n).reset_index(drop=True),
        })
        return result
