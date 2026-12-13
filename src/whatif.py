"""What-If simulator engine (Bonus Task 2 — Role 3 owns this file).

Runs the real trained recommender (`recommend_for_profile`) on an original and
a modified profile, then compares Top-K lists, rank changes, score deltas,
overlap (Jaccard@K), and genre mix.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .app_helpers import build_item_lookup
from .content_hybrid import ContentBased, HybridRecommender
from .recommenders import BaseRecommender

WHATIF_CAVEAT = (
    "The simulator shows how the model responds to changed inputs; "
    "it does not establish causation or what the real user would enjoy."
)


@dataclass
class WhatIfResult:
    """Structured comparison between original and modified Top-K recommendations."""

    original_recs: pd.DataFrame
    modified_recs: pd.DataFrame
    comparison: pd.DataFrame
    jaccard_at_k: float
    n_new: int
    n_dropped: int
    n_retained: int
    genre_mix: pd.DataFrame
    elapsed_seconds: float
    caveat: str = WHATIF_CAVEAT


def _call_model_profile(
    model: BaseRecommender,
    profile: dict[int, float],
    k: int,
    items_df: pd.DataFrame,
    item_counts: dict[int, int] | None = None,
    min_popularity: int = 0,
    genre_prefs: dict[str, float] | None = None,
    hybrid_alpha: float | None = None,
) -> pd.DataFrame:
    """Call `model.recommend_for_profile` with optional popularity/genre/alpha controls."""
    active_prefs = {g: float(w) for g, w in (genre_prefs or {}).items() if abs(float(w)) > 1e-9}
    need_post = (min_popularity > 0) or bool(active_prefs)
    fetch_k = max(k, len(items_df)) if need_post else k

    if isinstance(model, ContentBased):
        raw = model.recommend_for_profile(
            profile,
            k=fetch_k,
            min_popularity=min_popularity,
        )
    elif isinstance(model, HybridRecommender) and hybrid_alpha is not None:
        raw = model.recommend_for_profile(profile, k=fetch_k, alpha=hybrid_alpha)
    else:
        raw = model.recommend_for_profile(profile, k=fetch_k)

    if raw is None or raw.empty:
        return pd.DataFrame(columns=["movie_id", "score"])

    df = raw[["movie_id", "score"]].copy()
    if min_popularity > 0 and item_counts is not None and not isinstance(model, ContentBased):
        df = df[df["movie_id"].map(lambda m: item_counts.get(int(m), 0) >= min_popularity)]

    if active_prefs and not df.empty:
        genre_cols = [g for g in active_prefs if g in items_df.columns]
        if genre_cols:
            sub = items_df.set_index("movie_id")[genre_cols].reindex(df["movie_id"]).fillna(0.0)
            raw_scores = df["score"].to_numpy(dtype=np.float64)
            # Scale boosts by the candidate pool's score span so a +0.5 slider shifts
            # rankings comparably on [0, 1] ContentBased, [1, 5] CF, and [1, 500] MostRated.
            span = float(np.nanmax(raw_scores) - np.nanmin(raw_scores))
            scale = span if span > 1e-12 else 1.0
            boost = np.zeros(len(df), dtype=np.float64)
            for g in genre_cols:
                boost += active_prefs[g] * scale * sub[g].to_numpy(dtype=np.float64)
            df["score"] = raw_scores + boost
            df = df.sort_values(["score", "movie_id"], ascending=[False, True])

    return df.head(k).reset_index(drop=True)


def _enrich_with_rank(recs: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    if recs is None or recs.empty:
        return pd.DataFrame(columns=["rank", "movie_id", "title", "release_year", "genres", "score"])
    out = recs[["movie_id", "score"]].copy().reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["title"] = out["movie_id"].map(lookup["title"]).fillna("Unknown Title")
    out["release_year"] = out["movie_id"].map(lookup["release_year"])
    out["genres"] = out["movie_id"].map(lookup["genres"]).fillna("Unknown")
    return out[["rank", "movie_id", "title", "release_year", "genres", "score"]]


def compute_genre_mix(
    orig_recs: pd.DataFrame,
    mod_recs: pd.DataFrame,
    items_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare genre counts and shares between original and modified Top-K lists."""
    genre_cols = [g for g in config.GENRES if g != "unknown" and g in items_df.columns]
    indexed = items_df.drop_duplicates(subset=["movie_id"]).set_index("movie_id")[genre_cols]

    def _counts(df: pd.DataFrame) -> pd.Series:
        if df.empty:
            return pd.Series(0, index=genre_cols, dtype=int)
        mids = [int(m) for m in df["movie_id"] if int(m) in indexed.index]
        if not mids:
            return pd.Series(0, index=genre_cols, dtype=int)
        return indexed.loc[mids].sum(axis=0).astype(int)

    c_orig = _counts(orig_recs)
    c_mod = _counts(mod_recs)
    n_orig = max(len(orig_recs), 1)
    n_mod = max(len(mod_recs), 1)

    mix = pd.DataFrame({
        "genre": genre_cols,
        "original_count": c_orig.to_numpy(dtype=int),
        "modified_count": c_mod.to_numpy(dtype=int),
        "original_share": (c_orig.to_numpy(dtype=float) / n_orig).round(4),
        "modified_share": (c_mod.to_numpy(dtype=float) / n_mod).round(4),
    })
    mix["delta_count"] = mix["modified_count"] - mix["original_count"]
    mix = mix[(mix["original_count"] > 0) | (mix["modified_count"] > 0)]
    return mix.sort_values(["modified_count", "original_count", "genre"], ascending=[False, False, True]).reset_index(drop=True)


def run_whatif(
    model: BaseRecommender,
    original_profile: dict[int, float],
    modified_profile: dict[int, float],
    items_df: pd.DataFrame,
    k: int = 10,
    min_popularity: int = 0,
    item_counts: dict[int, int] | None = None,
    genre_prefs: dict[str, float] | None = None,
    orig_hybrid_alpha: float | None = None,
    mod_hybrid_alpha: float | None = None,
) -> WhatIfResult:
    """Run the real recommender twice and compute full What-If comparison metrics.

    Parameters
    ----------
    model : BaseRecommender
        Fitted recommender implementing ``recommend_for_profile``.
    original_profile, modified_profile : dict[int, float]
        Movie ratings ``{movie_id: rating}`` before and after modification.
    items_df : pd.DataFrame
        MovieLens item metadata table.
    k : int
        Top-K list size.
    min_popularity : int
        Minimum training rating count filter (0 disables filtering).
    item_counts : dict[int, int] | None
        Mapping ``{movie_id: train_rating_count}`` used when ``min_popularity > 0``.
    genre_prefs : dict[str, float] | None
        Optional genre boost weights applied ONLY to the modified run.
    orig_hybrid_alpha, mod_hybrid_alpha : float | None
        Optional hybrid ``alpha`` overrides (e.g. comparing ``alpha=0`` vs ``alpha=1``).
    """
    t0 = time.perf_counter()
    lookup = build_item_lookup(items_df)

    raw_orig = _call_model_profile(
        model,
        original_profile,
        k=k,
        items_df=items_df,
        item_counts=item_counts,
        min_popularity=min_popularity,
        genre_prefs=None,
        hybrid_alpha=orig_hybrid_alpha,
    )
    raw_mod = _call_model_profile(
        model,
        modified_profile,
        k=k,
        items_df=items_df,
        item_counts=item_counts,
        min_popularity=min_popularity,
        genre_prefs=genre_prefs,
        hybrid_alpha=mod_hybrid_alpha,
    )

    orig_df = _enrich_with_rank(raw_orig, lookup)
    mod_df = _enrich_with_rank(raw_mod, lookup)

    set_orig = set(orig_df["movie_id"].astype(int))
    set_mod = set(mod_df["movie_id"].astype(int))
    union = set_orig | set_mod
    jaccard = float(len(set_orig & set_mod) / len(union)) if union else 1.0

    comp = pd.merge(
        orig_df[["movie_id", "title", "genres", "rank", "score"]].rename(
            columns={"rank": "orig_rank", "score": "orig_score"}
        ),
        mod_df[["movie_id", "title", "genres", "rank", "score"]].rename(
            columns={"rank": "mod_rank", "score": "mod_score"}
        ),
        on=["movie_id", "title", "genres"],
        how="outer",
    )

    statuses = []
    rank_deltas = []
    score_deltas = []
    for row in comp.itertuples(index=False):
        r_o, r_m = row.orig_rank, row.mod_rank
        s_o, s_m = row.orig_score, row.mod_score
        if pd.isna(r_o) and not pd.isna(r_m):
            statuses.append("new")
            rank_deltas.append(np.nan)
            score_deltas.append(np.nan)
        elif not pd.isna(r_o) and pd.isna(r_m):
            statuses.append("dropped")
            rank_deltas.append(np.nan)
            score_deltas.append(np.nan)
        else:
            delta = int(r_o) - int(r_m)  # positive = moved up toward rank 1
            rank_deltas.append(delta)
            score_deltas.append(float(s_m) - float(s_o))
            if delta > 0:
                statuses.append("moved_up")
            elif delta < 0:
                statuses.append("moved_down")
            else:
                statuses.append("unchanged")

    comp["status"] = statuses
    comp["rank_delta"] = rank_deltas
    comp["score_delta"] = score_deltas
    comp = comp.sort_values(
        by=["mod_rank", "orig_rank", "movie_id"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    genre_mix = compute_genre_mix(orig_df, mod_df, items_df)
    elapsed = time.perf_counter() - t0

    return WhatIfResult(
        original_recs=orig_df,
        modified_recs=mod_df,
        comparison=comp,
        jaccard_at_k=jaccard,
        n_new=len(set_mod - set_orig),
        n_dropped=len(set_orig - set_mod),
        n_retained=len(set_orig & set_mod),
        genre_mix=genre_mix,
        elapsed_seconds=elapsed,
        caveat=WHATIF_CAVEAT,
    )
