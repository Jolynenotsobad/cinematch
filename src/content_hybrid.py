"""Content-based recommender, MMR diversity re-ranking, and hybrid recommender (Role 3).

Kept in its own module so it never conflicts with Role 2's classes in src/recommenders.py.
Every model subclasses BaseRecommender and uses original MovieLens IDs externally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data_utils import load_items
from .features import GENRE_COLS, build_item_feature_matrix
from .recommenders import BaseRecommender, PopularityRecommender


def _l2_normalise_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalise each row of a 2D array; zero rows stay zero."""
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat, dtype=np.float32), where=norms > 0)


def _normalise_scores(scores: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Per-user score normalisation ('minmax' to [0, 1] or 'zscore')."""
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s)
    if not finite.any():
        return np.zeros_like(s)
    vals = s[finite]
    if method == "minmax":
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo < 1e-12:
            out = np.full_like(s, 0.5)
        else:
            out = (s - lo) / (hi - lo)
        out[~finite] = -np.inf
        return out
    if method == "zscore":
        mu, sd = float(vals.mean()), float(vals.std())
        if sd < 1e-12:
            out = np.zeros_like(s)
        else:
            out = (s - mu) / sd
        out[~finite] = -np.inf
        return out
    raise ValueError(f"Unknown normalisation method {method!r}; use 'minmax' or 'zscore'.")


class ContentBased(BaseRecommender):
    """Genre/feature-profile content-based recommender (Role 3).

    User profile: L2-normalised sum of (rating - user_mean) * item_vector.
    Score: cosine(profile, item_vector), optionally blended with a small
    Bayesian popularity prior (`prior_weight`), with exact ties broken
    deterministically by `(score desc, bayes_score desc, movie_id asc)`.

    Edge cases (docs/feature_plan.md Section 4):
    - Users with constant ratings (all equal to their mean) or no known movies
      produce a zero profile and fall back cleanly to Bayesian popularity.
    - Movies with a zero feature vector receive cosine score 0.
    """

    name = "content_based"

    def __init__(
        self,
        representation: str = "tfidf",
        n_svd_components: int = 10,
        bayes_m: float = 25.0,
        prior_weight: float = 0.0,
        items: pd.DataFrame | None = None,
        seed: int = config.SEED,
    ):
        self.representation = representation
        self.n_svd_components = n_svd_components
        self.bayes_m = bayes_m
        self.prior_weight = prior_weight
        self.items = items
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "ContentBased":
        items = load_items() if self.items is None else self.items
        self.items = None  # drop raw DataFrame so saved joblib artifacts stay compact

        raw_mat, self.movie_ids_, self.feature_names_ = build_item_feature_matrix(
            items,
            representation=self.representation,
            n_svd_components=self.n_svd_components,
            seed=self.seed,
        )
        self.item_vectors_ = _l2_normalise_rows(raw_mat)
        self._movie_pos = {int(m): i for i, m in enumerate(self.movie_ids_)}

        # Store normalised raw genre vectors too (for genre boosts & diversity metrics)
        ordered = items.drop_duplicates(subset=["movie_id"]).sort_values("movie_id")
        self.genre_matrix_ = ordered[GENRE_COLS].to_numpy(dtype=np.float32)
        self.genre_norm_ = _l2_normalise_rows(self.genre_matrix_)
        self.genre_names_ = list(GENRE_COLS)

        # Train-only Bayesian popularity scores (for tie-breaking, prior, and fallback)
        self.global_mean_ = float(train["rating"].mean())
        stats = train.groupby("movie_id")["rating"].agg(count="count", mean="mean")
        v, r, c = stats["count"], stats["mean"], self.global_mean_
        bayes = (v / (v + self.bayes_m)) * r + (self.bayes_m / (v + self.bayes_m)) * c
        self.bayes_scores_ = np.array(
            [float(bayes.get(int(m), c)) for m in self.movie_ids_],
            dtype=np.float64,
        )
        self.item_counts_ = np.array(
            [int(v.get(int(m), 0)) for m in self.movie_ids_],
            dtype=np.int64,
        )
        self._bayes_norm_ = _normalise_scores(self.bayes_scores_, method="minmax")

        # Precompute train user profiles and seen sets
        self.seen_ = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        self.user_means_ = train.groupby("user_id")["rating"].mean().to_dict()
        self.user_profiles_: dict[int, np.ndarray] = {}
        for uid, grp in train.groupby("user_id"):
            prof = dict(zip(grp["movie_id"].astype(int), grp["rating"].astype(float)))
            self.user_profiles_[int(uid)] = self._build_profile_vector(prof)

        return self

    def _build_profile_vector(self, ratings: dict[int, float]) -> np.ndarray:
        """Build L2-normalised mean-centered user profile vector from {movie_id: rating}."""
        known = [(self._movie_pos[int(m)], float(r)) for m, r in ratings.items() if int(m) in self._movie_pos]
        dim = self.item_vectors_.shape[1]
        if not known:
            return np.zeros(dim, dtype=np.float32)

        idxs = np.array([k[0] for k in known], dtype=np.int64)
        vals = np.array([k[1] for k in known], dtype=np.float32)
        weights = vals - float(vals.mean())
        if float(np.abs(weights).sum()) < 1e-8:
            return np.zeros(dim, dtype=np.float32)

        vec = weights @ self.item_vectors_[idxs]
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return np.zeros(dim, dtype=np.float32)
        return (vec / norm).astype(np.float32)

    def _score_vector(
        self,
        profile_vec: np.ndarray,
        genre_boost: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Score every movie in self.movie_ids_ given a profile vector."""
        if float(np.linalg.norm(profile_vec)) < 1e-8:
            # Zero profile -> pure Bayesian popularity fallback
            scores = self.bayes_scores_.copy()
        else:
            cos = (self.item_vectors_ @ profile_vec).astype(np.float64)
            if self.prior_weight > 0.0:
                cos_norm = _normalise_scores(cos, method="minmax")
                scores = (1.0 - self.prior_weight) * cos_norm + self.prior_weight * self._bayes_norm_
            else:
                scores = cos

        if genre_boost:
            boost_arr = np.zeros(len(self.movie_ids_), dtype=np.float64)
            for g, w in genre_boost.items():
                if g in self.genre_names_ and w != 0.0:
                    g_idx = self.genre_names_.index(g)
                    boost_arr += float(w) * self.genre_matrix_[:, g_idx]
            scores = scores + boost_arr

        return scores

    def _rank_scores(
        self,
        scores: np.ndarray,
        seen: set[int],
        k: int,
        min_popularity: int = 0,
    ) -> pd.DataFrame:
        """Rank unseen movies with deterministic tie-breaking (score, bayes_score, movie_id)."""
        s = np.asarray(scores, dtype=np.float64).copy()
        if seen:
            seen_idx = [self._movie_pos[int(m)] for m in seen if int(m) in self._movie_pos]
            s[seen_idx] = -np.inf
        if min_popularity > 0:
            s[self.item_counts_ < min_popularity] = -np.inf

        valid_mask = np.isfinite(s)
        if not valid_mask.any():
            return pd.DataFrame(columns=["movie_id", "score"])

        # Deterministic tie-break: score desc, bayes_score desc, movie_id asc
        order = np.lexsort((self.movie_ids_, -self.bayes_scores_, -s))
        order = order[np.isfinite(s[order])][:k]
        return pd.DataFrame({
            "movie_id": self.movie_ids_[order],
            "score": s[order],
        })

    def score_all_for_user(self, user_id: int) -> np.ndarray:
        """Return raw content score vector aligned with self.movie_ids_."""
        vec = self.user_profiles_.get(int(user_id), np.zeros(self.item_vectors_.shape[1], dtype=np.float32))
        return self._score_vector(vec)

    def score_all_for_profile(
        self,
        ratings: dict[int, float],
        genre_boost: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Return raw content score vector for a new-user profile dict."""
        vec = self._build_profile_vector(ratings)
        return self._score_vector(vec, genre_boost=genre_boost)

    def predict(self, user_id: int, movie_id: int) -> float:
        """Map cosine similarity [-1, 1] onto a [1, 5] rating estimate centered on user mean."""
        pos = self._movie_pos.get(int(movie_id))
        if pos is None:
            return float(np.clip(self.user_means_.get(int(user_id), self.global_mean_), 1.0, 5.0))
        vec = self.user_profiles_.get(int(user_id))
        if vec is None or float(np.linalg.norm(vec)) < 1e-8:
            return float(np.clip(self.bayes_scores_[pos], 1.0, 5.0))
        cos = float(self.item_vectors_[pos] @ vec)
        center = float(self.user_means_.get(int(user_id), self.global_mean_))
        return float(np.clip(center + 1.5 * cos, 1.0, 5.0))

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        seen = self.seen_.get(int(user_id), set()) if exclude_seen else set()
        scores = self.score_all_for_user(int(user_id))
        return self._rank_scores(scores, seen=seen, k=k)

    def recommend_for_profile(
        self,
        ratings: dict,
        k: int = 10,
        genre_boost: dict[str, float] | None = None,
        min_popularity: int = 0,
    ) -> pd.DataFrame:
        scores = self.score_all_for_profile(ratings, genre_boost=genre_boost)
        return self._rank_scores(
            scores,
            seen={int(m) for m in ratings},
            k=k,
            min_popularity=min_popularity,
        )


def intra_list_diversity(
    movie_ids: list[int] | np.ndarray,
    item_vectors: np.ndarray,
    movie_to_idx: dict[int, int],
) -> float:
    """Compute intra-list diversity = 1 - mean pairwise cosine similarity.

    Expects `item_vectors` rows to be L2-normalised (zero rows stay zero).
    Returns 0.0 when fewer than 2 valid items are present.
    """
    idxs = [movie_to_idx[int(m)] for m in movie_ids if int(m) in movie_to_idx]
    n = len(idxs)
    if n < 2:
        return 0.0
    vecs = _l2_normalise_rows(item_vectors[idxs])
    sim = vecs @ vecs.T
    tri = sim[np.triu_indices(n, k=1)]
    return float(1.0 - float(np.mean(tri)))


def mmr_rerank(
    candidates: pd.DataFrame,
    item_vectors: np.ndarray,
    movie_to_idx: dict[int, int],
    k: int = 10,
    lam: float = 0.7,
) -> pd.DataFrame:
    """Maximal Marginal Relevance (MMR) re-ranking for accuracy vs. diversity.

    MMR(i) = lam * norm_rel(i) - (1 - lam) * max_{j in selected} cosine(i, j)

    - ``lam = 1.0`` preserves pure relevance order.
    - ``lam = 0.0`` greedily maximises pairwise dissimilarity.
    """
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if candidates is None or candidates.empty or k <= 0:
        return pd.DataFrame(columns=["movie_id", "score"])

    pool = candidates[["movie_id", "score"]].reset_index(drop=True)
    mids = pool["movie_id"].to_numpy(dtype=np.int64)
    raw_scores = pool["score"].to_numpy(dtype=np.float64)
    n = len(mids)
    k = min(k, n)

    if lam >= 1.0 - 1e-12:
        return pool.head(k).copy()

    rel = _normalise_scores(raw_scores, method="minmax")
    # Build unit-norm vectors for candidates; unknown items get zero vector
    dim = item_vectors.shape[1]
    cand_vecs = np.zeros((n, dim), dtype=np.float32)
    for i, m in enumerate(mids):
        pos = movie_to_idx.get(int(m))
        if pos is not None:
            cand_vecs[i] = item_vectors[pos]
    cand_vecs = _l2_normalise_rows(cand_vecs)
    sim_mat = (cand_vecs @ cand_vecs.T).astype(np.float64)

    selected: list[int] = [0]
    remaining = np.ones(n, dtype=bool)
    remaining[0] = False
    max_sim_to_selected = sim_mat[:, 0].copy()

    while len(selected) < k:
        mmr_scores = np.where(remaining, lam * rel - (1.0 - lam) * max_sim_to_selected, -np.inf)
        best = int(np.argmax(mmr_scores))
        selected.append(best)
        remaining[best] = False
        max_sim_to_selected = np.maximum(max_sim_to_selected, sim_mat[:, best])

    out = pool.iloc[selected].reset_index(drop=True)
    return out


class HybridRecommender(BaseRecommender):
    """Weighted + switching hybrid combining any CF model with ContentBased (Role 3).

    Weighted mode:
        score = alpha * norm(CF) + (1 - alpha) * norm(content)
    with per-user ``minmax`` or ``zscore`` normalisation.

    Switching mode (when ``switching_threshold`` is set, e.g. 10 per Playbook §10.1):
        Users (or profiles) with fewer than ``switching_threshold`` ratings use
        the content model; users with at least ``switching_threshold`` ratings
        use the weighted blend (or pure CF when ``alpha = 1.0``).
    """

    name = "hybrid"

    def __init__(
        self,
        cf_model: BaseRecommender | None = None,
        content_model: ContentBased | None = None,
        alpha: float = 0.7,
        norm_method: str = "minmax",
        switching_threshold: int | None = None,
        candidate_pool: int | None = None,
    ):
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if norm_method not in ("minmax", "zscore"):
            raise ValueError(f"norm_method must be 'minmax' or 'zscore', got {norm_method!r}")
        self.cf_model = cf_model
        self.content_model = content_model
        self.alpha = float(alpha)
        self.norm_method = norm_method
        self.switching_threshold = switching_threshold
        # None = score the full unseen catalogue (~1,682 movies) so _blend_tables never
        # needs to impute tail items outside a truncated top-N pool.
        self.candidate_pool = None if candidate_pool is None else int(candidate_pool)

    def _setup_alignment(self, train: pd.DataFrame) -> None:
        self.user_counts_ = train.groupby("user_id").size().to_dict()
        self.seen_ = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        # Fast vectorized alignment when cf_model exposes movie_ids and _score_all/_score_profile
        self._fast_cf_ = (
            hasattr(self.cf_model, "movie_ids")
            and hasattr(self.cf_model, "_score_all")
            and hasattr(self.cf_model, "_score_profile")
        )
        if self._fast_cf_:
            cb_pos = self.content_model._movie_pos
            cf_mids = np.asarray(self.cf_model.movie_ids, dtype=np.int64)
            pairs = [(i, cb_pos[int(m)]) for i, m in enumerate(cf_mids) if int(m) in cb_pos]
            self._cf_src_idx_ = np.array([p[0] for p in pairs], dtype=np.int64)
            self._cb_dst_idx_ = np.array([p[1] for p in pairs], dtype=np.int64)

    def fit(self, train: pd.DataFrame) -> "HybridRecommender":
        if self.cf_model is None:
            self.cf_model = PopularityRecommender(m=25.0)
        if self.content_model is None:
            self.content_model = ContentBased(representation="tfidf")

        self.cf_model.fit(train)
        self.content_model.fit(train)
        self._setup_alignment(train)
        return self

    @classmethod
    def from_fitted(
        cls,
        cf_model: BaseRecommender,
        content_model: ContentBased,
        train: pd.DataFrame,
        *,
        alpha: float = 0.7,
        norm_method: str = "minmax",
        switching_threshold: int | None = None,
        candidate_pool: int | None = None,
    ) -> "HybridRecommender":
        """Build a HybridRecommender around already-fitted sub-models (fast alpha sweeps)."""
        obj = cls(
            cf_model=cf_model,
            content_model=content_model,
            alpha=alpha,
            norm_method=norm_method,
            switching_threshold=switching_threshold,
            candidate_pool=candidate_pool,
        )
        obj._setup_alignment(train)
        return obj

    def predict(self, user_id: int, movie_id: int) -> float:
        n_rated = self.user_counts_.get(int(user_id), 0)
        if self.switching_threshold is not None and n_rated < self.switching_threshold:
            return self.content_model.predict(user_id, movie_id)
        p_cf = self.cf_model.predict(user_id, movie_id)
        p_cb = self.content_model.predict(user_id, movie_id)
        return float(np.clip(self.alpha * p_cf + (1.0 - self.alpha) * p_cb, 1.0, 5.0))

    def _blend_tables(
        self,
        cf_df: pd.DataFrame,
        cb_df: pd.DataFrame,
        k: int,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        a = self.alpha if alpha is None else float(alpha)
        merged = pd.merge(
            cf_df[["movie_id", "score"]].rename(columns={"score": "cf_score"}),
            cb_df[["movie_id", "score"]].rename(columns={"score": "cb_score"}),
            on="movie_id",
            how="outer",
        )
        if merged.empty:
            return pd.DataFrame(columns=["movie_id", "score"])

        cf_vals = merged["cf_score"].to_numpy(dtype=np.float64)
        cb_vals = merged["cb_score"].to_numpy(dtype=np.float64)

        cf_fill = float(np.nanmin(cf_vals)) if np.isfinite(cf_vals).any() else 0.0
        cb_fill = float(np.nanmin(cb_vals)) if np.isfinite(cb_vals).any() else 0.0
        cf_vals = np.where(np.isfinite(cf_vals), cf_vals, cf_fill)
        cb_vals = np.where(np.isfinite(cb_vals), cb_vals, cb_fill)

        cf_norm = _normalise_scores(cf_vals, method=self.norm_method)
        cb_norm = _normalise_scores(cb_vals, method=self.norm_method)
        merged["score"] = a * cf_norm + (1.0 - a) * cb_norm

        merged = merged.sort_values(["score", "movie_id"], ascending=[False, True]).head(k)
        return merged[["movie_id", "score"]].reset_index(drop=True)

    def _pool_size(self, k: int) -> int:
        n_items = len(self.content_model.movie_ids_)
        if self.candidate_pool is None:
            return max(k, n_items)
        return max(k, self.candidate_pool)

    def _blend_vectors(
        self,
        cf_raw: np.ndarray,
        cb_raw: np.ndarray,
        seen: set[int],
        k: int,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        a = self.alpha if alpha is None else float(alpha)
        n_cb = len(self.content_model.movie_ids_)
        cf_aligned = np.full(n_cb, np.nan, dtype=np.float64)
        cf_aligned[self._cb_dst_idx_] = np.asarray(cf_raw, dtype=np.float64)[self._cf_src_idx_]
        cb_scores = np.asarray(cb_raw, dtype=np.float64).copy()

        mask = np.ones(n_cb, dtype=bool)
        if seen:
            seen_idx = [self.content_model._movie_pos[int(m)] for m in seen if int(m) in self.content_model._movie_pos]
            if seen_idx:
                mask[seen_idx] = False

        if not mask.any():
            return pd.DataFrame(columns=["movie_id", "score"])

        cf_unseen = cf_aligned[mask]
        cb_unseen = cb_scores[mask]
        cf_fill = float(np.nanmin(cf_unseen)) if np.isfinite(cf_unseen).any() else 0.0
        cf_unseen = np.where(np.isfinite(cf_unseen), cf_unseen, cf_fill)
        cb_fill = float(np.nanmin(cb_unseen)) if np.isfinite(cb_unseen).any() else 0.0
        cb_unseen = np.where(np.isfinite(cb_unseen), cb_unseen, cb_fill)

        cf_norm = _normalise_scores(cf_unseen, method=self.norm_method)
        cb_norm = _normalise_scores(cb_unseen, method=self.norm_method)
        blended = a * cf_norm + (1.0 - a) * cb_norm

        mids_unseen = self.content_model.movie_ids_[mask]
        order = np.lexsort((mids_unseen, -blended))[:k]
        return pd.DataFrame({
            "movie_id": mids_unseen[order],
            "score": blended[order],
        })

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        n_rated = self.user_counts_.get(int(user_id), 0)
        if self.switching_threshold is not None and n_rated < self.switching_threshold:
            return self.content_model.recommend(user_id, k=k, exclude_seen=exclude_seen)

        seen = self.seen_.get(int(user_id), set()) if exclude_seen else set()
        if getattr(self, "_fast_cf_", False) and self.candidate_pool is None:
            cf_raw = self.cf_model._score_all(int(user_id))
            cb_raw = self.content_model.score_all_for_user(int(user_id))
            return self._blend_vectors(cf_raw, cb_raw, seen=seen, k=k, alpha=alpha)

        pool_k = self._pool_size(k)
        cf_df = self.cf_model.recommend(user_id, k=pool_k, exclude_seen=exclude_seen)
        cb_df = self.content_model.recommend(user_id, k=pool_k, exclude_seen=exclude_seen)
        return self._blend_tables(cf_df, cb_df, k=k, alpha=alpha)

    def recommend_for_profile(
        self,
        ratings: dict,
        k: int = 10,
        alpha: float | None = None,
    ) -> pd.DataFrame:
        if self.switching_threshold is not None and len(ratings) < self.switching_threshold:
            return self.content_model.recommend_for_profile(ratings, k=k)

        seen = {int(m) for m in ratings}
        if getattr(self, "_fast_cf_", False) and self.candidate_pool is None:
            cf_raw = self.cf_model._score_profile(ratings)
            cb_raw = self.content_model.score_all_for_profile(ratings)
            return self._blend_vectors(cf_raw, cb_raw, seen=seen, k=k, alpha=alpha)

        pool_k = self._pool_size(k)
        cf_df = self.cf_model.recommend_for_profile(ratings, k=pool_k)
        cb_df = self.content_model.recommend_for_profile(ratings, k=pool_k)
        return self._blend_tables(cf_df, cb_df, k=k, alpha=alpha)
