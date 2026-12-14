"""Evaluation harness, tuning logger, significance tests, and diagnostics (Role 5).

Protocol constants live in ``src/config.py``:
- ``config.SEED = 42``
- ``config.RELEVANCE_THRESHOLD = 4``
- ``config.K_VALUES = (5, 10, 20)``
- ``config.HEADLINE_K = 10``

All models implementing ``BaseRecommender`` are evaluated under the same rules:
- Rating predictions are clipped to ``[1, 5]`` before RMSE and MAE.
- Ranking evaluates all unseen movies (excluding each user's training history)
  over users with at least one relevant item (``rating >= rel_threshold``).
- Hyperparameter tuning uses validation data only and appends every run to
  ``results/experiments.csv``.
"""
from __future__ import annotations

import itertools
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse, stats

from . import config
from .recommenders import BaseRecommender

LOWER_IS_BETTER_METRICS = {"rmse", "mae"}


# ---------------------------------------------------------------------------
# Starter / core rating error metrics
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error on numeric arrays (unclipped, backward compatible)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error on numeric arrays (unclipped, backward compatible)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def evaluate_rating(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float | None] | np.ndarray | pd.Series,
    clip_range: tuple[float, float] = (1.0, 5.0),
) -> dict[str, float]:
    """Compute clipped RMSE, MAE, and prediction coverage on rating pairs.

    Parameters
    ----------
    y_true:
        Ground-truth ratings.
    y_pred:
        Predicted ratings. ``None`` or ``NaN`` entries count as unpredicted
        pairs and reduce ``coverage`` rather than raising an error.
    clip_range:
        Lower and upper bounds for clipping predictions (default ``(1.0, 5.0)``).

    Returns
    -------
    dict with keys ``RMSE``, ``MAE``, ``coverage``, ``n_pairs``, ``n_predicted``.
    """
    true_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(
        [np.nan if v is None else v for v in y_pred],
        dtype=float,
    )
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {true_arr.shape} vs {pred_arr.shape}."
        )

    n_pairs = int(len(true_arr))
    if n_pairs == 0:
        return {
            "RMSE": float("nan"),
            "MAE": float("nan"),
            "coverage": 0.0,
            "n_pairs": 0,
            "n_predicted": 0,
        }

    valid = np.isfinite(true_arr) & np.isfinite(pred_arr)
    n_predicted = int(valid.sum())
    coverage = float(n_predicted / n_pairs)

    if n_predicted == 0:
        return {
            "RMSE": float("nan"),
            "MAE": float("nan"),
            "coverage": 0.0,
            "n_pairs": n_pairs,
            "n_predicted": 0,
        }

    low, high = clip_range
    clipped = np.clip(pred_arr[valid], low, high)
    t_valid = true_arr[valid]
    return {
        "RMSE": rmse(t_valid, clipped),
        "MAE": mae(t_valid, clipped),
        "coverage": coverage,
        "n_pairs": n_pairs,
        "n_predicted": n_predicted,
    }


def predict_for_split(model: BaseRecommender, eval_df: pd.DataFrame) -> np.ndarray:
    """Call ``model.predict(user_id, movie_id)`` for every row in ``eval_df``."""
    preds = np.empty(len(eval_df), dtype=float)
    for idx, row in enumerate(eval_df[["user_id", "movie_id"]].itertuples(index=False)):
        val = model.predict(int(row.user_id), int(row.movie_id))
        preds[idx] = np.nan if val is None else float(val)
    return preds


# ---------------------------------------------------------------------------
# Ranking evaluation
# ---------------------------------------------------------------------------

def _extract_ranked_items(raw_recs: Sequence[int] | pd.DataFrame | None) -> list[int]:
    """Normalize one user's recommendations to an ordered list of movie IDs."""
    if raw_recs is None:
        return []
    if isinstance(raw_recs, pd.DataFrame):
        if raw_recs.empty:
            return []
        return [int(m) for m in raw_recs["movie_id"].tolist()]
    return [int(m) for m in raw_recs]


def _normalize_recommendations(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    train_seen: Mapping[int, set[int]] | None = None,
    k: int | None = None,
) -> dict[int, list[int]]:
    """Deduplicate, exclude training history (warning on seen-item leakage), and optionally truncate."""
    normalized: dict[int, list[int]] = {}
    leaked_items_total = 0
    leaked_users_count = 0
    for raw_uid, raw_list in recommendations.items():
        uid = int(raw_uid)
        seen = train_seen.get(uid, set()) if train_seen is not None else set()
        cleaned: list[int] = []
        added: set[int] = set()
        user_leaked = 0
        for mid in _extract_ranked_items(raw_list):
            if mid in seen:
                user_leaked += 1
                continue
            if mid in added:
                continue
            cleaned.append(mid)
            added.add(mid)
            if k is not None and len(cleaned) >= k:
                break
        if user_leaked > 0:
            leaked_items_total += user_leaked
            leaked_users_count += 1
        normalized[uid] = cleaned

    if leaked_items_total > 0:
        warnings.warn(
            f"Seen-item leakage detected: {leaked_items_total} recommended item(s) across "
            f"{leaked_users_count} user(s) already exist in train_history and were filtered "
            "out before ranking evaluation. Ensure the recommender respects exclude_seen=True.",
            UserWarning,
            stacklevel=3,
        )
    return normalized


def _normalize_train_history(
    train_history: pd.DataFrame | Mapping[int, Sequence[int] | set[int]] | None,
) -> dict[int, set[int]]:
    """Convert training history DataFrame or mapping into ``{user_id: set(movie_ids)}``."""
    if train_history is None:
        return {}
    if isinstance(train_history, pd.DataFrame):
        if train_history.empty:
            return {}
        return {
            int(uid): set(map(int, grp))
            for uid, grp in train_history.groupby("user_id")["movie_id"]
        }
    return {int(uid): set(map(int, items)) for uid, items in train_history.items()}


def _normalize_ground_truth(
    ground_truth: pd.DataFrame | Mapping[int, Any],
    rel_threshold: float,
    train_seen: Mapping[int, set[int]],
) -> dict[int, set[int]]:
    """Convert ground truth DataFrame or mapping into ``{user_id: set(relevant_movie_ids)}``."""
    relevant: dict[int, set[int]] = {}
    if isinstance(ground_truth, pd.DataFrame):
        if ground_truth.empty:
            return {}
        rel_rows = ground_truth[ground_truth["rating"] >= rel_threshold]
        for uid, grp in rel_rows.groupby("user_id")["movie_id"]:
            uid_int = int(uid)
            rel_set = set(map(int, grp)) - train_seen.get(uid_int, set())
            if rel_set:
                relevant[uid_int] = rel_set
        return relevant

    for raw_uid, entry in ground_truth.items():
        uid_int = int(raw_uid)
        if isinstance(entry, Mapping):
            rel_set = {int(m) for m, r in entry.items() if float(r) >= rel_threshold}
        else:
            rel_set = set(map(int, entry))
        rel_set -= train_seen.get(uid_int, set())
        if rel_set:
            relevant[uid_int] = rel_set
    return relevant


def generate_recommendations(
    model: BaseRecommender,
    user_ids: Sequence[int],
    k: int = max(config.K_VALUES),
    exclude_seen: bool = True,
) -> dict[int, list[int]]:
    """Collect top-K unseen movie IDs from a ``BaseRecommender`` for each user."""
    recs: dict[int, list[int]] = {}
    for uid in user_ids:
        uid_int = int(uid)
        df = model.recommend(user_id=uid_int, k=k, exclude_seen=exclude_seen)
        recs[uid_int] = _extract_ranked_items(df)
    return recs


def evaluate_ranking(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    ground_truth: pd.DataFrame | Mapping[int, Any],
    train_history: pd.DataFrame | Mapping[int, Sequence[int] | set[int]] | None = None,
    ks: Sequence[int] = config.K_VALUES,
    rel_threshold: float = float(config.RELEVANCE_THRESHOLD),
    return_per_user: bool = False,
) -> dict[str, float | int] | tuple[dict[str, float | int], pd.DataFrame]:
    """Evaluate top-K ranking quality on unseen items per user.

    Parameters
    ----------
    recommendations:
        Mapping ``{user_id: ranked_movie_ids}`` or ``{user_id: DataFrame[movie_id, ...]}``.
    ground_truth:
        Either a split DataFrame (columns ``user_id, movie_id, rating``), a mapping
        ``{user_id: {movie_id: rating}}``, or ``{user_id: set/list of relevant movie_ids}``.
    train_history:
        Optional training interactions DataFrame or ``{user_id: seen_movie_ids}``.
        Any movie present in a user's training history is filtered out before scoring.
    ks:
        Cutoffs to evaluate (default ``config.K_VALUES = (5, 10, 20)``).
    rel_threshold:
        Minimum rating to count as relevant (default ``config.RELEVANCE_THRESHOLD = 4``).
    return_per_user:
        If ``True``, return ``(summary_metrics, per_user_df)``.

    Returns
    -------
    Dictionary containing ``Precision@K``, ``Recall@K``, ``HitRate@K``, ``NDCG@K``,
    ``MAP@K`` for every ``K`` in ``ks``, plus ``n_evaluated_users``.
    """
    k_list = sorted({int(k) for k in ks})
    if not k_list or any(k <= 0 for k in k_list):
        raise ValueError(f"ks must be a non-empty sequence of positive integers, got {ks!r}.")

    train_seen = _normalize_train_history(train_history)
    relevant_by_user = _normalize_ground_truth(ground_truth, rel_threshold, train_seen)
    max_k = max(k_list)
    clean_recs = _normalize_recommendations(recommendations, train_seen=train_seen, k=max_k)

    # Precompute 1 / log2(rank + 1) discounts for ranks 1..max_k
    discounts = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=float))
    idcg_cumsum = np.cumsum(discounts)

    per_user_rows: list[dict[str, float | int]] = []
    for uid in sorted(relevant_by_user):
        rel = relevant_by_user[uid]
        n_rel = len(rel)
        ranked = clean_recs.get(uid, [])
        hits = np.array([1.0 if m in rel else 0.0 for m in ranked[:max_k]], dtype=float)

        row: dict[str, float | int] = {"user_id": uid}
        for k in k_list:
            hits_k = hits[:k]
            n_hits = float(hits_k.sum())
            row[f"Precision@{k}"] = n_hits / float(k)
            row[f"Recall@{k}"] = n_hits / float(n_rel)
            row[f"HitRate@{k}"] = 1.0 if n_hits > 0.0 else 0.0

            if len(hits_k) > 0:
                dcg = float(np.dot(hits_k, discounts[: len(hits_k)]))
                cum_hits = np.cumsum(hits_k)
                prec_at_ranks = cum_hits / np.arange(1, len(hits_k) + 1, dtype=float)
                ap = float(np.dot(prec_at_ranks, hits_k) / float(min(k, n_rel)))
            else:
                dcg = 0.0
                ap = 0.0
            idcg = float(idcg_cumsum[min(k, n_rel) - 1])
            row[f"NDCG@{k}"] = dcg / idcg if idcg > 0.0 else 0.0
            row[f"MAP@{k}"] = ap

        per_user_rows.append(row)

    metric_cols = [
        f"{metric}@{k}"
        for k in k_list
        for metric in ("Precision", "Recall", "HitRate", "NDCG", "MAP")
    ]
    if per_user_rows:
        per_user_df = pd.DataFrame(per_user_rows).set_index("user_id")[metric_cols]
        summary: dict[str, float | int] = {
            col: float(per_user_df[col].mean()) for col in metric_cols
        }
        summary["n_evaluated_users"] = int(len(per_user_df))
    else:
        per_user_df = pd.DataFrame(columns=metric_cols)
        per_user_df.index.name = "user_id"
        summary = {col: float("nan") for col in metric_cols}
        summary["n_evaluated_users"] = 0

    if return_per_user:
        return summary, per_user_df
    return summary


# ---------------------------------------------------------------------------
# Beyond-accuracy metrics
# ---------------------------------------------------------------------------

def catalogue_coverage(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    catalogue_items: Sequence[int] | set[int] | pd.Series | pd.Index,
    k: int | None = None,
) -> float:
    """Fraction of catalogue movies appearing in at least one user's top-K list."""
    catalogue = set(map(int, catalogue_items))
    if not catalogue:
        return 0.0
    recommended_items: set[int] = set()
    for raw_list in recommendations.values():
        items = _extract_ranked_items(raw_list)
        if k is not None:
            items = items[:k]
        recommended_items.update(items)
    return float(len(recommended_items & catalogue) / len(catalogue))


def _build_normalized_item_vectors(
    item_features: pd.DataFrame | Mapping[int, Sequence[float]],
    feature_cols: Sequence[str] | None = None,
) -> dict[int, np.ndarray]:
    """Return L2-normalized feature vectors keyed by ``movie_id``."""
    vectors: dict[int, np.ndarray] = {}
    if isinstance(item_features, pd.DataFrame):
        df = item_features
        if "movie_id" in df.columns:
            ids = df["movie_id"].astype(int).to_numpy()
        else:
            ids = df.index.astype(int).to_numpy()
        if feature_cols is None:
            genre_cols = [c for c in config.GENRES if c in df.columns]
            if genre_cols:
                cols = genre_cols
            else:
                cols = [c for c in df.columns if c != "movie_id" and pd.api.types.is_numeric_dtype(df[c])]
        else:
            cols = list(feature_cols)
        mat = df[cols].to_numpy(dtype=float)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        unit = mat / safe_norms
        for mid, vec in zip(ids, unit):
            vectors[int(mid)] = vec
        return vectors

    for raw_mid, raw_vec in item_features.items():
        vec = np.asarray(raw_vec, dtype=float)
        norm = float(np.linalg.norm(vec))
        vectors[int(raw_mid)] = vec / norm if norm > 0.0 else vec
    return vectors


def intra_list_diversity(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    item_features: pd.DataFrame | Mapping[int, Sequence[float]],
    k: int | None = None,
    feature_cols: Sequence[str] | None = None,
) -> float:
    """Mean Intra-List Diversity: ``1 - mean pairwise genre cosine similarity``."""
    unit_vecs = _build_normalized_item_vectors(item_features, feature_cols=feature_cols)
    if not unit_vecs:
        return float("nan")
    dim = len(next(iter(unit_vecs.values())))
    zero_vec = np.zeros(dim, dtype=float)

    user_ilds: list[float] = []
    for raw_list in recommendations.values():
        items = _extract_ranked_items(raw_list)
        if k is not None:
            items = items[:k]
        # Deduplicate while preserving order
        seen_local: set[int] = set()
        unique_items = [m for m in items if not (m in seen_local or seen_local.add(m))]
        n_items = len(unique_items)
        if n_items < 2:
            continue
        mat = np.vstack([unit_vecs.get(m, zero_vec) for m in unique_items])
        sim = mat @ mat.T
        upper_sum = float(sim.sum() - np.trace(sim)) / 2.0
        n_pairs = n_items * (n_items - 1) / 2.0
        mean_sim = upper_sum / n_pairs
        user_ilds.append(1.0 - mean_sim)

    if not user_ilds:
        return float("nan")
    return float(np.mean(user_ilds))


def novelty(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    train_interactions: pd.DataFrame | Mapping[int, float],
    k: int | None = None,
) -> float:
    """Mean recommendation novelty (self-information): ``mean(-log2(popularity(i)))``.

    When ``train_interactions`` is a DataFrame, ``popularity(i)`` is the fraction
    of training users who rated movie ``i`` (with a smooth floor ``1 / (n_users + 1)``
    for movies unseen in training). Alternatively, a precomputed ``{movie_id: prob}``
    mapping may be passed directly.
    """
    if isinstance(train_interactions, pd.DataFrame):
        if train_interactions.empty:
            return float("nan")
        n_users = int(train_interactions["user_id"].nunique())
        counts = train_interactions.groupby("movie_id")["user_id"].nunique()
        pop_map = {int(mid): float(cnt / n_users) for mid, cnt in counts.items()}
        unseen_prob = 1.0 / float(n_users + 1)
    else:
        pop_map = {int(mid): float(p) for mid, p in train_interactions.items()}
        min_pos = min((p for p in pop_map.values() if p > 0.0), default=1e-6)
        unseen_prob = min_pos

    user_novelties: list[float] = []
    for raw_list in recommendations.values():
        items = _extract_ranked_items(raw_list)
        if k is not None:
            items = items[:k]
        if not items:
            continue
        probs = np.array(
            [max(min(pop_map.get(m, unseen_prob), 1.0), 1e-12) for m in items],
            dtype=float,
        )
        user_novelties.append(float(np.mean(-np.log2(probs))))

    if not user_novelties:
        return float("nan")
    return float(np.mean(user_novelties))


def personalisation(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    k: int | None = None,
    max_users: int | None = None,
    seed: int = config.SEED,
) -> float:
    """Personalisation: ``1 - average pairwise top-K list overlap across users``.

    Pairwise overlap between users ``u`` and ``v`` is the cosine similarity of
    their binary top-K indicator vectors ``|L_u ∩ L_v| / sqrt(|L_u| * |L_v|)``,
    which equals ``|L_u ∩ L_v| / K`` whenever both lists have length ``K``.
    """
    user_lists: list[list[int]] = []
    for uid in sorted(recommendations):
        items = _extract_ranked_items(recommendations[uid])
        if k is not None:
            items = items[:k]
        # Deduplicate while keeping order
        seen_local: set[int] = set()
        unique_items = [m for m in items if not (m in seen_local or seen_local.add(m))]
        if unique_items:
            user_lists.append(unique_items)

    n_users = len(user_lists)
    if n_users < 2:
        return float("nan")

    if max_users is not None and n_users > max_users:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(n_users, size=max_users, replace=False)
        user_lists = [user_lists[i] for i in chosen]
        n_users = len(user_lists)

    item_to_col: dict[int, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for row_idx, items in enumerate(user_lists):
        weight = 1.0 / np.sqrt(float(len(items)))
        for mid in items:
            col_idx = item_to_col.setdefault(mid, len(item_to_col))
            rows.append(row_idx)
            cols.append(col_idx)
            vals.append(weight)

    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n_users, len(item_to_col)))
    sim = (mat @ mat.T).toarray()
    off_diag_sum = float(sim.sum() - np.trace(sim))
    mean_overlap = off_diag_sum / float(n_users * (n_users - 1))
    return float(1.0 - mean_overlap)


def evaluate_beyond_accuracy(
    recommendations: Mapping[int, Sequence[int] | pd.DataFrame],
    catalogue_items: Sequence[int] | set[int] | pd.Series | pd.Index,
    item_features: pd.DataFrame | Mapping[int, Sequence[float]] | None,
    train_interactions: pd.DataFrame | Mapping[int, float],
    k: int = config.HEADLINE_K,
) -> dict[str, float]:
    """Compute Coverage, Diversity (ILD), Novelty, and Personalisation at ``k``."""
    return {
        "Coverage": catalogue_coverage(recommendations, catalogue_items, k=k),
        "Diversity": (
            intra_list_diversity(recommendations, item_features, k=k)
            if item_features is not None
            else float("nan")
        ),
        "Novelty": novelty(recommendations, train_interactions, k=k),
        "Personalisation": personalisation(recommendations, k=k),
    }


# ---------------------------------------------------------------------------
# End-to-end model evaluation & hyperparameter tuning logger
# ---------------------------------------------------------------------------

def evaluate_model(
    model: BaseRecommender,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    items_df: pd.DataFrame | None = None,
    *,
    ks: Sequence[int] = config.K_VALUES,
    headline_k: int = config.HEADLINE_K,
    rel_threshold: float = float(config.RELEVANCE_THRESHOLD),
    return_details: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Run rating, ranking, and beyond-accuracy evaluation on a fitted model.

    When ``return_details=True``, returns ``(metrics_dict, details_dict)`` where
    ``details_dict`` includes ``predictions``, ``recommendations``, and
    ``per_user_ranking`` for significance testing and error analysis.
    """
    preds = predict_for_split(model, eval_df)
    rating_res = evaluate_rating(eval_df["rating"].to_numpy(), preds)

    eval_users = sorted(int(u) for u in eval_df["user_id"].unique())
    max_k = max(int(k) for k in ks)
    recs = generate_recommendations(model, eval_users, k=max_k, exclude_seen=True)
    ranking_res, per_user_ranking = evaluate_ranking(
        recs,
        ground_truth=eval_df,
        train_history=train_df,
        ks=ks,
        rel_threshold=rel_threshold,
        return_per_user=True,
    )

    if items_df is not None and "movie_id" in items_df.columns:
        catalogue = items_df["movie_id"].unique()
    else:
        catalogue = pd.concat([train_df["movie_id"], eval_df["movie_id"]]).unique()

    beyond_res = evaluate_beyond_accuracy(
        recs,
        catalogue_items=catalogue,
        item_features=items_df,
        train_interactions=train_df,
        k=headline_k,
    )

    metrics: dict[str, Any] = {
        "model": getattr(model, "name", type(model).__name__),
        "RMSE": rating_res["RMSE"],
        "MAE": rating_res["MAE"],
        "RatingCoverage": rating_res["coverage"],
        **ranking_res,
        **beyond_res,
    }
    if not return_details:
        return metrics

    details = {
        "predictions": preds,
        "recommendations": recs,
        "per_user_ranking": per_user_ranking,
    }
    return metrics, details


def log_experiment(
    model_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    split: str = "val",
    experiments_path: Path = config.RESULTS / "experiments.csv",
    author: str = "Role5",
    seed: int = config.SEED,
    fit_seconds: float | None = None,
    notes: str | None = "",
) -> pd.DataFrame:
    """Append one experiment run cleanly to ``results/experiments.csv``."""
    out_path = Path(experiments_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    row: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_name,
        "params": json.dumps(dict(sorted(params.items())), sort_keys=True, default=str),
        "split": split,
        "author": author,
        "seed": int(seed),
        "fit_seconds": None if fit_seconds is None else round(float(fit_seconds), 4),
    }
    for key, val in metrics.items():
        if key == "model":
            continue
        row[key] = val
    row["notes"] = "" if notes is None else str(notes)

    new_df = pd.DataFrame([row])
    if out_path.exists() and out_path.stat().st_size > 0:
        existing = pd.read_csv(out_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(out_path, index=False)
    return combined


def _expand_param_grid(
    param_grid: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Any]],
) -> list[dict[str, Any]]:
    """Expand a dict of value lists or pass through a sequence of param dicts."""
    if isinstance(param_grid, Mapping):
        if not param_grid:
            return [{}]
        keys = list(param_grid.keys())
        value_lists = [list(param_grid[k]) for k in keys]
        return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]
    return [dict(p) for p in param_grid]


def tune(
    model_factory: Callable[..., BaseRecommender],
    param_grid: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Any]],
    train: pd.DataFrame,
    val: pd.DataFrame,
    items: pd.DataFrame | None = None,
    *,
    model_name: str | None = None,
    primary_metric: str = f"NDCG@{config.HEADLINE_K}",
    higher_is_better: bool | None = None,
    ks: Sequence[int] = config.K_VALUES,
    headline_k: int = config.HEADLINE_K,
    rel_threshold: float = float(config.RELEVANCE_THRESHOLD),
    experiments_path: Path = config.RESULTS / "experiments.csv",
    author: str = "Role5",
    seed: int = config.SEED,
    notes: str = "",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Grid-search hyperparameters strictly on validation data and log every run.

    Parameters
    ----------
    model_factory:
        Callable ``(**params) -> BaseRecommender`` (unfitted).
    param_grid:
        Either a dict ``{param_name: [values...]}`` or a list of param dicts.
    train, val:
        Chronological training and validation splits (test is never touched here).
    items:
        Optional movie metadata DataFrame for beyond-accuracy metrics.
    primary_metric:
        Metric used to rank candidates (default ``"NDCG@10"``).
    higher_is_better:
        Override metric direction; defaults to ``False`` for RMSE/MAE and ``True``
        otherwise.

    Returns
    -------
    ``(best_params, results_df)`` sorted with the best validation run first.
    """
    candidates = _expand_param_grid(param_grid)
    if not candidates:
        raise ValueError("param_grid produced zero parameter combinations.")

    if higher_is_better is None:
        higher_is_better = primary_metric.strip().lower() not in LOWER_IS_BETTER_METRICS

    rows: list[dict[str, Any]] = []
    for params in candidates:
        t0 = time.perf_counter()
        model = model_factory(**params)
        model.fit(train)
        fit_secs = time.perf_counter() - t0

        metrics = evaluate_model(
            model,
            train_df=train,
            eval_df=val,
            items_df=items,
            ks=ks,
            headline_k=headline_k,
            rel_threshold=rel_threshold,
        )
        run_name = model_name or str(metrics.get("model", type(model).__name__))
        log_experiment(
            model_name=run_name,
            params=params,
            metrics=metrics,
            split="val",
            experiments_path=experiments_path,
            author=author,
            seed=seed,
            fit_seconds=fit_secs,
            notes=notes,
        )
        rows.append(
            {
                "model": run_name,
                "params": params,
                "fit_seconds": round(fit_secs, 4),
                **{k: v for k, v in metrics.items() if k != "model"},
            }
        )

    results_df = pd.DataFrame(rows)
    if primary_metric not in results_df.columns:
        raise KeyError(
            f"primary_metric {primary_metric!r} not in evaluated metrics {list(results_df.columns)}."
        )
    results_df = results_df.sort_values(
        primary_metric, ascending=not higher_is_better, na_position="last"
    ).reset_index(drop=True)
    best_params = dict(results_df.loc[0, "params"])
    return best_params, results_df


# ---------------------------------------------------------------------------
# Statistical significance tests on per-user metrics
# ---------------------------------------------------------------------------

def _align_paired_scores(
    scores_a: Sequence[float] | np.ndarray | pd.Series,
    scores_b: Sequence[float] | np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Align paired per-user score vectors and drop non-finite pairs."""
    if isinstance(scores_a, pd.Series) and isinstance(scores_b, pd.Series):
        aligned_a, aligned_b = scores_a.align(scores_b, join="inner")
        arr_a = aligned_a.to_numpy(dtype=float)
        arr_b = aligned_b.to_numpy(dtype=float)
    else:
        arr_a = np.asarray(scores_a, dtype=float)
        arr_b = np.asarray(scores_b, dtype=float)
        if arr_a.shape != arr_b.shape:
            raise ValueError(
                f"Paired score arrays must have equal shape, got {arr_a.shape} vs {arr_b.shape}."
            )
    valid = np.isfinite(arr_a) & np.isfinite(arr_b)
    return arr_a[valid], arr_b[valid]


def paired_bootstrap_ci(
    scores_a: Sequence[float] | np.ndarray | pd.Series,
    scores_b: Sequence[float] | np.ndarray | pd.Series,
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = config.SEED,
) -> dict[str, float | int | bool]:
    """Paired bootstrap confidence interval for ``mean(scores_a - scores_b)``."""
    arr_a, arr_b = _align_paired_scores(scores_a, scores_b)
    n = len(arr_a)
    if n == 0:
        return {
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n_users": 0,
            "significant": False,
        }

    diff = arr_a - arr_b
    obs_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)

    # Chunked sampling keeps memory modest even for large n_boot * n
    boot_means = np.empty(n_boot, dtype=float)
    chunk_size = max(1, min(n_boot, 250_000 // max(1, n)))
    for start in range(0, n_boot, chunk_size):
        end = min(start + chunk_size, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)

    alpha = 1.0 - ci
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    # Two-sided bootstrap p-value under shift to zero with finite-sample floor
    centered = boot_means - obs_diff
    count = int(np.sum(np.abs(centered) >= abs(obs_diff)))
    p_value = float((1 + count) / (n_boot + 1))
    significant = bool(ci_low > 0.0 or ci_high < 0.0)

    return {
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "mean_diff": obs_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
        "n_users": int(n),
        "significant": significant,
    }


def wilcoxon_paired_test(
    scores_a: Sequence[float] | np.ndarray | pd.Series,
    scores_b: Sequence[float] | np.ndarray | pd.Series,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Paired Wilcoxon signed-rank test on per-user metric scores."""
    arr_a, arr_b = _align_paired_scores(scores_a, scores_b)
    n = len(arr_a)
    if n == 0:
        return {
            "statistic": float("nan"),
            "p_value": float("nan"),
            "n_users": 0,
            "n_nonzero": 0,
            "significant": False,
        }

    diff = arr_a - arr_b
    n_nonzero = int(np.count_nonzero(diff))
    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_users": int(n),
            "n_nonzero": 0,
            "significant": False,
        }

    res = stats.wilcoxon(diff, alternative=alternative)
    p_val = float(res.pvalue)
    return {
        "statistic": float(res.statistic),
        "p_value": p_val,
        "n_users": int(n),
        "n_nonzero": n_nonzero,
        "significant": bool(p_val < alpha),
    }


def compare_models_significance(
    per_user_a: pd.DataFrame,
    per_user_b: pd.DataFrame,
    *,
    metrics: Sequence[str] | None = None,
    model_a_name: str = "model_a",
    model_b_name: str = "model_b",
    n_boot: int = 2000,
    ci: float = 0.95,
    alpha: float = 0.05,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Run paired bootstrap CI and Wilcoxon signed-rank test across shared metrics."""
    shared = [c for c in per_user_a.columns if c in per_user_b.columns]
    cols = list(metrics) if metrics is not None else shared
    rows: list[dict[str, Any]] = []
    for metric in cols:
        if metric not in per_user_a.columns or metric not in per_user_b.columns:
            raise KeyError(f"Metric {metric!r} must exist in both per-user DataFrames.")
        boot = paired_bootstrap_ci(
            per_user_a[metric], per_user_b[metric], n_boot=n_boot, ci=ci, seed=seed
        )
        wilc = wilcoxon_paired_test(per_user_a[metric], per_user_b[metric], alpha=alpha)
        rows.append(
            {
                "model_a": model_a_name,
                "model_b": model_b_name,
                "metric": metric,
                "mean_a": boot["mean_a"],
                "mean_b": boot["mean_b"],
                "diff": boot["mean_diff"],
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "bootstrap_p": boot["p_value"],
                "wilcoxon_stat": wilc["statistic"],
                "wilcoxon_p": wilc["p_value"],
                "n_users": boot["n_users"],
                "significant_bootstrap": boot["significant"],
                "significant_wilcoxon": wilc["significant"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Error analysis & cold-start diagnostics
# ---------------------------------------------------------------------------

def build_prediction_frame(
    model: BaseRecommender,
    eval_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    items_df: pd.DataFrame | None = None,
    clip_range: tuple[float, float] = (1.0, 5.0),
) -> pd.DataFrame:
    """Build a row-level prediction & residual table for error slicing."""
    df = eval_df[["user_id", "movie_id", "rating"]].copy()
    raw = predict_for_split(model, eval_df)
    low, high = clip_range
    df["pred_raw"] = raw
    df["pred"] = np.clip(raw, low, high)
    df["error"] = df["pred"] - df["rating"]
    df["abs_error"] = df["error"].abs()
    df["sq_error"] = df["error"] ** 2

    if train_df is not None:
        user_counts = train_df.groupby("user_id").size()
        item_counts = train_df.groupby("movie_id").size()
        df["user_train_count"] = df["user_id"].map(user_counts).fillna(0).astype(int)
        df["movie_train_count"] = df["movie_id"].map(item_counts).fillna(0).astype(int)

    if items_df is not None and "title" in items_df.columns:
        title_map = items_df.drop_duplicates("movie_id").set_index("movie_id")["title"]
        df["title"] = df["movie_id"].map(title_map)

    return df


def _summarize_error_slice(group: pd.DataFrame) -> dict[str, float | int]:
    valid = group.dropna(subset=["pred", "rating"])
    if valid.empty:
        return {
            "n_pairs": int(len(group)),
            "mean_true": float("nan"),
            "mean_pred": float("nan"),
            "bias": float("nan"),
            "MAE": float("nan"),
            "RMSE": float("nan"),
        }
    err = valid["pred"] - valid["rating"]
    return {
        "n_pairs": int(len(valid)),
        "mean_true": float(valid["rating"].mean()),
        "mean_pred": float(valid["pred"].mean()),
        "bias": float(err.mean()),
        "MAE": float(err.abs().mean()),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
    }


def slice_errors_by_rating(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Slice rating prediction residuals by true rating (1 to 5)."""
    rows = []
    for rating_val, grp in pred_df.groupby("rating", sort=True):
        rows.append({"true_rating": rating_val, **_summarize_error_slice(grp)})
    return pd.DataFrame(rows)


def _assign_quartile_labels(series: pd.Series, n_quartiles: int = 4) -> pd.Series:
    """Assign deterministic Q1..Qk quantile labels, gracefully handling ties."""
    ranks = series.rank(method="first")
    q = min(n_quartiles, int(ranks.nunique()))
    if q <= 1:
        return pd.Series(["Q1"] * len(series), index=series.index)
    labels = [f"Q{i}" for i in range(1, q + 1)]
    return pd.qcut(ranks, q=q, labels=labels)


def slice_errors_by_user_activity(
    pred_df: pd.DataFrame,
    train_df: pd.DataFrame,
    n_quartiles: int = 4,
) -> pd.DataFrame:
    """Slice rating errors by user training-activity quartile (Q1=least active)."""
    user_counts = train_df.groupby("user_id").size()
    all_users = pd.Index(sorted(set(user_counts.index) | set(pred_df["user_id"].unique())))
    counts_full = user_counts.reindex(all_users, fill_value=0)
    quartiles = _assign_quartile_labels(counts_full, n_quartiles=n_quartiles)

    df = pred_df.copy()
    df["activity_quartile"] = df["user_id"].map(quartiles)
    df["user_train_count"] = df["user_id"].map(counts_full).astype(int)

    rows = []
    for q_label, grp in df.groupby("activity_quartile", observed=False):
        if grp.empty:
            continue
        rows.append(
            {
                "quartile": str(q_label),
                "n_users": int(grp["user_id"].nunique()),
                "min_train_ratings": int(grp["user_train_count"].min()),
                "max_train_ratings": int(grp["user_train_count"].max()),
                **_summarize_error_slice(grp),
            }
        )
    return pd.DataFrame(rows)


def slice_errors_by_item_popularity(
    pred_df: pd.DataFrame,
    train_df: pd.DataFrame,
    n_quartiles: int = 4,
) -> pd.DataFrame:
    """Slice rating errors by movie training-popularity quartile (Q1=least popular)."""
    item_counts = train_df.groupby("movie_id").size()
    all_items = pd.Index(sorted(set(item_counts.index) | set(pred_df["movie_id"].unique())))
    counts_full = item_counts.reindex(all_items, fill_value=0)
    quartiles = _assign_quartile_labels(counts_full, n_quartiles=n_quartiles)

    df = pred_df.copy()
    df["popularity_quartile"] = df["movie_id"].map(quartiles)
    df["movie_train_count"] = df["movie_id"].map(counts_full).astype(int)

    rows = []
    for q_label, grp in df.groupby("popularity_quartile", observed=False):
        if grp.empty:
            continue
        rows.append(
            {
                "quartile": str(q_label),
                "n_movies": int(grp["movie_id"].nunique()),
                "min_train_ratings": int(grp["movie_train_count"].min()),
                "max_train_ratings": int(grp["movie_train_count"].max()),
                **_summarize_error_slice(grp),
            }
        )
    return pd.DataFrame(rows)


def slice_errors_by_genre(
    pred_df: pd.DataFrame,
    items_df: pd.DataFrame,
    genres: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Slice rating prediction errors across MovieLens genres."""
    genre_cols = (
        list(genres)
        if genres is not None
        else [g for g in config.GENRES if g != "unknown" and g in items_df.columns]
    )
    item_genres = items_df.drop_duplicates("movie_id")[["movie_id"] + genre_cols]
    merged = pred_df.merge(item_genres, on="movie_id", how="left")

    rows = []
    for genre in genre_cols:
        grp = merged[merged[genre] == 1]
        if grp.empty:
            continue
        rows.append(
            {
                "genre": genre,
                "n_movies": int(grp["movie_id"].nunique()),
                **_summarize_error_slice(grp),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("RMSE", ascending=False).reset_index(drop=True)
    return out


def top_worst_predictions(
    pred_df: pd.DataFrame,
    items_df: pd.DataFrame | None = None,
    n: int = 20,
) -> pd.DataFrame:
    """Return the top ``n`` highest absolute-error predictions."""
    df = pred_df.copy()
    if "abs_error" not in df.columns:
        df["error"] = df["pred"] - df["rating"]
        df["abs_error"] = df["error"].abs()
    if items_df is not None and "title" not in df.columns and "title" in items_df.columns:
        title_map = items_df.drop_duplicates("movie_id").set_index("movie_id")["title"]
        df["title"] = df["movie_id"].map(title_map)

    return (
        df.dropna(subset=["abs_error"])
        .sort_values(["abs_error", "user_id", "movie_id"], ascending=[False, True, True])
        .head(n)
        .reset_index(drop=True)
    )


def zero_ndcg_users(
    per_user_ranking: pd.DataFrame,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    k: int = config.HEADLINE_K,
    rel_threshold: float = float(config.RELEVANCE_THRESHOLD),
) -> pd.DataFrame:
    """Identify evaluated users with ``NDCG@k == 0`` and attach activity stats."""
    col = f"NDCG@{k}"
    if col not in per_user_ranking.columns:
        raise KeyError(f"Column {col!r} not found in per_user_ranking.")

    zero_ids = per_user_ranking.index[per_user_ranking[col] == 0.0].tolist()
    if not zero_ids:
        return pd.DataFrame(
            columns=[
                "user_id",
                col,
                "train_count",
                "train_mean_rating",
                "eval_count",
                "n_relevant_eval",
                "eval_mean_rating",
            ]
        )

    train_stats = train_df.groupby("user_id")["rating"].agg(
        train_count="count", train_mean_rating="mean"
    )
    eval_stats = eval_df.groupby("user_id")["rating"].agg(
        eval_count="count", eval_mean_rating="mean"
    )
    rel_counts = (
        eval_df[eval_df["rating"] >= rel_threshold]
        .groupby("user_id")
        .size()
        .rename("n_relevant_eval")
    )

    out = pd.DataFrame({"user_id": zero_ids, col: 0.0}).set_index("user_id")
    out = out.join(train_stats, how="left").join(eval_stats, how="left").join(rel_counts, how="left")
    out["train_count"] = out["train_count"].fillna(0).astype(int)
    out["eval_count"] = out["eval_count"].fillna(0).astype(int)
    out["n_relevant_eval"] = out["n_relevant_eval"].fillna(0).astype(int)
    return out.reset_index().sort_values(["n_relevant_eval", "train_count"], ascending=[False, True]).reset_index(drop=True)


def evaluate_user_cold_start(
    model_or_factory: BaseRecommender | Callable[[pd.DataFrame], BaseRecommender],
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    profile_sizes: Sequence[int] = (0, 1, 3, 5, 10, 20),
    ks: Sequence[int] = (config.HEADLINE_K,),
    rel_threshold: float = float(config.RELEVANCE_THRESHOLD),
    n_folds: int = 5,
    sample_users: int | None = None,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Evaluate ranking performance as a function of a user's first ``n`` training ratings.

    To avoid two common cold-start evaluation artifacts:
    1. **Full train-history exclusion:** Only the first ``n`` ratings are shown to
       the model, but all of the user's remaining training ratings are excluded
       when forming the Top-K list (since held-out ``eval_df`` never contains
       training movies, recommending later training ratings would create artificial
       misses that shrink as ``n`` grows).
    2. **Fold-based truncation (factory path):** Evaluated users are partitioned
       into ``n_folds`` folds (default 5). In each fold, only that fold's users are
       truncated to ``n`` ratings while the other folds keep their full training
       histories, keeping the background catalog/co-occurrence size realistic.

    Parameters
    ----------
    model_or_factory:
        Either a callable ``factory(truncated_train_df) -> fitted BaseRecommender``
        (recommended for all collaborative / matrix-factorization models) or a
        pre-fitted ``BaseRecommender`` supporting ``recommend_for_profile``.

        .. warning::
            Passing a pre-fitted model instance emits a ``UserWarning``. For
            collaborative filtering or matrix-factorization models, item
            similarities or latent factors fitted on the full ``train_df`` leak
            information from future ratings beyond the first ``n`` ratings.
            Always pass a ``model_factory`` that refits on ``truncated_train``
            for leak-free cold-start evaluation of collaborative models.
    train_df, eval_df:
        Chronological training and evaluation splits.
    profile_sizes:
        Number of earliest training ratings exposed per evaluated user
        (default ``(0, 1, 3, 5, 10, 20)``).
    n_folds:
        Number of user folds for the ``model_factory`` path (default ``5``).
    sample_users:
        Optional cap on evaluated users for faster experimentation (sampled with ``seed``).
    """
    if isinstance(model_or_factory, BaseRecommender):
        warnings.warn(
            "evaluate_user_cold_start() received a pre-fitted BaseRecommender instance "
            f"({type(model_or_factory).__name__}) instead of a model_factory. "
            "Collaborative filtering and matrix-factorization models must pass a "
            "model_factory(truncated_train_df) -> BaseRecommender that refits on "
            "truncated_train to avoid future-rating leakage in item similarities or "
            "latent factors.",
            UserWarning,
            stacklevel=2,
        )
    max_k = max(int(k) for k in ks)
    rel_users = sorted(
        int(u) for u in eval_df.loc[eval_df["rating"] >= rel_threshold, "user_id"].unique()
    )
    rng = np.random.default_rng(seed)
    if sample_users is not None and len(rel_users) > sample_users:
        rel_users = sorted(int(u) for u in rng.choice(rel_users, size=sample_users, replace=False))

    eval_subset = eval_df[eval_df["user_id"].isin(rel_users)]
    train_sorted = train_df.sort_values(["user_id", "timestamp", "movie_id"])
    user_train_groups = {
        int(uid): grp[["movie_id", "rating"]].to_numpy()
        for uid, grp in train_sorted.groupby("user_id", sort=False)
    }
    full_train_history: dict[int, set[int]] = {
        uid: (
            {int(m) for m in user_train_groups[uid][:, 0]}
            if uid in user_train_groups
            else set()
        )
        for uid in rel_users
    }

    # Partition evaluated users into folds once (deterministic with seed)
    if rel_users:
        shuffled = rng.permutation(rel_users)
        k_folds = max(1, min(int(n_folds), len(rel_users)))
        user_folds = [[int(u) for u in fold] for fold in np.array_split(shuffled, k_folds) if len(fold) > 0]
    else:
        user_folds = []

    def _recommend_excluding_full_train(
        model: BaseRecommender,
        uid: int,
        profile: dict[int, float],
        use_recommend: bool,
    ) -> list[int]:
        seen_full = full_train_history.get(uid, set())
        fetch_k = max_k + len(seen_full)
        try:
            if use_recommend:
                df_rec = model.recommend(uid, k=fetch_k, exclude_seen=True)
            else:
                df_rec = model.recommend_for_profile(profile, k=fetch_k)
        except (NotImplementedError, ValueError):
            if use_recommend:
                try:
                    df_rec = model.recommend_for_profile(profile, k=fetch_k)
                except (NotImplementedError, ValueError):
                    return []
            else:
                return []
        ranked = _extract_ranked_items(df_rec)
        return [m for m in ranked if m not in seen_full][:max_k]

    rows: list[dict[str, Any]] = []
    for n in profile_sizes:
        n_int = int(n)
        profiles: dict[int, dict[int, float]] = {}
        for uid in rel_users:
            arr = user_train_groups.get(uid)
            if arr is None or n_int == 0:
                profiles[uid] = {}
            else:
                sub = arr[:n_int]
                profiles[uid] = {int(m): float(r) for m, r in sub}

        recs: dict[int, list[int]] = {}
        if isinstance(model_or_factory, BaseRecommender):
            for uid in rel_users:
                recs[uid] = _recommend_excluding_full_train(
                    model_or_factory, uid, profiles[uid], use_recommend=False
                )
        else:
            # Truncate only one fold of users at a time so the remaining folds keep full histories
            for fold_users in user_folds:
                fold_set = set(fold_users)
                other_train = train_sorted[~train_sorted["user_id"].isin(fold_set)]
                kept_parts = [other_train]
                if n_int > 0:
                    fold_train = (
                        train_sorted[train_sorted["user_id"].isin(fold_set)]
                        .groupby("user_id", sort=False)
                        .head(n_int)
                    )
                    kept_parts.append(fold_train)
                truncated_train = pd.concat(kept_parts, ignore_index=True)
                # Name the test users: a user with few ratings is not shortened and would look like any other.
                truncated_train.attrs["new_users"] = sorted(fold_set)
                fitted = model_or_factory(truncated_train)
                for uid in fold_users:
                    recs[uid] = _recommend_excluding_full_train(
                        fitted, uid, profiles[uid], use_recommend=(n_int > 0)
                    )

        ranking_res = evaluate_ranking(
            recs,
            ground_truth=eval_subset,
            train_history=full_train_history,
            ks=ks,
            rel_threshold=rel_threshold,
        )
        rows.append({"n_ratings": n_int, **ranking_res})

    return pd.DataFrame(rows)


def evaluate_item_cold_start(
    model: BaseRecommender,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    max_train_ratings: int = 5,
    k: int = config.HEADLINE_K,
    rel_threshold: float = float(config.RELEVANCE_THRESHOLD),
) -> dict[str, Any]:
    """Evaluate rating accuracy and ranking exposure on cold items (``< max_train_ratings`` in train)."""
    item_counts = train_df.groupby("movie_id").size()
    eval_counts = eval_df["movie_id"].map(item_counts).fillna(0).astype(int)

    cold_mask = eval_counts < max_train_ratings
    zero_mask = eval_counts == 0
    warm_mask = ~cold_mask

    preds = predict_for_split(model, eval_df)
    y_true = eval_df["rating"].to_numpy(dtype=float)

    def _slice_rating(mask: pd.Series) -> dict[str, float | int]:
        sub = eval_df.loc[mask]
        res = evaluate_rating(y_true[mask.to_numpy()], preds[mask.to_numpy()])
        res["n_movies"] = int(sub["movie_id"].nunique())
        return res

    # Ranking exposure & recall specifically on cold relevant items
    cold_movie_ids = set(map(int, eval_df.loc[cold_mask, "movie_id"].unique()))
    eval_users = sorted(int(u) for u in eval_df["user_id"].unique())
    recs = generate_recommendations(model, eval_users, k=k, exclude_seen=True)

    total_slots = sum(len(v[:k]) for v in recs.values())
    cold_slots = sum(sum(1 for m in v[:k] if m in cold_movie_ids) for v in recs.values())
    cold_exposure = float(cold_slots / total_slots) if total_slots > 0 else 0.0

    cold_eval = eval_df.loc[cold_mask]
    cold_ranking = evaluate_ranking(
        recs,
        ground_truth=cold_eval,
        train_history=train_df,
        ks=(k,),
        rel_threshold=rel_threshold,
    )

    return {
        "threshold_max_train_ratings": int(max_train_ratings),
        "cold_items_rating": _slice_rating(cold_mask),
        "zero_shot_items_rating": _slice_rating(zero_mask),
        "warm_items_rating": _slice_rating(warm_mask),
        f"cold_item_exposure@{k}": cold_exposure,
        "cold_items_ranking": cold_ranking,
    }
