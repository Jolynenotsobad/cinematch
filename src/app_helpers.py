"""Shared app helpers: model registry, input validation, and inference formatting.

Owner: Role 6 (Youssef Gamal)

Kept independent of Streamlit so both notebooks and pytest can import and test
every function directly, guaranteeing train/inference parity.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from . import config
from .recommenders import BaseRecommender, PopularityRecommender


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a recommender in the app's MODEL_REGISTRY."""

    key: str
    display_name: str
    artifact_file: str
    category: str
    min_ratings_for_profile: int = 1
    description: str = ""


ARTIFACT_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="popularity",
        display_name="Popularity Baseline (Bayesian WR)",
        artifact_file="popularity.joblib",
        category="Baseline",
        min_ratings_for_profile=0,
        description="Bayesian weighted average rating across training interactions.",
    ),
    ModelSpec(
        key="bias_baseline",
        display_name="Bias Baseline (μ + b_u + b_i)",
        artifact_file="bias_baseline.joblib",
        category="Baseline",
        min_ratings_for_profile=1,
        description="Global mean adjusted for user and movie rating biases.",
    ),
    ModelSpec(
        key="user_knn",
        display_name="User-Based CF (User-KNN)",
        artifact_file="user_knn.joblib",
        category="Collaborative Filtering",
        min_ratings_for_profile=3,
        description="Finds similar users via mean-centered cosine similarity with shrinkage.",
    ),
    ModelSpec(
        key="item_knn",
        display_name="Item-Based CF (Item-KNN)",
        artifact_file="item_knn.joblib",
        category="Collaborative Filtering",
        min_ratings_for_profile=2,
        description="Recommends movies similar to ones you rated highly (adjusted cosine).",
    ),
    ModelSpec(
        key="matrix_factorization",
        display_name="Matrix Factorization (Biased SVD)",
        artifact_file="matrix_factorization.joblib",
        category="Collaborative Filtering",
        min_ratings_for_profile=3,
        description="Latent-factor model capturing hidden user taste and item dimensions.",
    ),
    ModelSpec(
        key="content_based",
        display_name="Content-Based (TF-IDF Genres)",
        artifact_file="content_based.joblib",
        category="Content-Based",
        min_ratings_for_profile=1,
        description="Matches movie genre vectors against your weighted genre profile.",
    ),
    ModelSpec(
        key="hybrid",
        display_name="Hybrid Recommender (CF + Content)",
        artifact_file="hybrid.joblib",
        category="Hybrid",
        min_ratings_for_profile=1,
        description="Blends collaborative and content scores with cold-start switching.",
    ),
    ModelSpec(
        key="cluster_cold_start",
        display_name="Audience Segment (Cluster Cold-Start)",
        artifact_file="cluster_cold_start.joblib",
        category="Audience Mining",
        min_ratings_for_profile=1,
        description="Assigns a profile to the closest user cluster and recommends its favorites.",
    ),
)

CF_MODEL_KEYS = {"user_knn", "item_knn", "matrix_factorization"}


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def validate_user_id(user_id: Any, valid_user_ids: Iterable[int]) -> tuple[bool, str]:
    """Validate that user_id is an integer present in the dataset."""
    valid_set = set(valid_user_ids)
    if not valid_set:
        return False, "No users are available in the loaded dataset."
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return False, "User ID must be a whole number."
    if uid not in valid_set:
        return (
            False,
            f"User ID {uid} was not found. Please enter an ID between "
            f"{min(valid_set)} and {max(valid_set)}.",
        )
    return True, ""


def validate_rating(rating: Any) -> tuple[bool, str]:
    """Validate that a rating is numeric and in [1, 5]."""
    try:
        val = float(rating)
    except (TypeError, ValueError):
        return False, "Rating must be a number between 1 and 5."
    if np.isnan(val) or val < 1.0 or val > 5.0:
        return False, f"Rating {val} is out of range. Ratings must be between 1 and 5."
    return True, ""


def validate_k(k: Any, min_k: int = 1, max_k: int = 50) -> tuple[int, str | None]:
    """Validate and coerce top-K count into [min_k, max_k]."""
    try:
        k_int = int(k)
    except (TypeError, ValueError):
        return 10, "Top-K must be an integer; defaulted to 10."
    if k_int < min_k:
        return min_k, f"Top-K must be at least {min_k}; adjusted to {min_k}."
    if k_int > max_k:
        return max_k, f"Top-K cannot exceed {max_k}; adjusted to {max_k}."
    return k_int, None


def validate_profile(
    ratings: dict[Any, Any],
    valid_movie_ids: Iterable[int],
    model_key: str = "popularity",
    min_ratings_for_cf: int = 3,
) -> tuple[dict[int, float], list[str], list[str]]:
    """Clean and validate a custom user profile ({movie_id: rating}).

    Returns (cleaned_profile, warnings, errors).
    """
    valid_set = set(valid_movie_ids)
    cleaned: dict[int, float] = {}
    warnings: list[str] = []
    errors: list[str] = []

    if not ratings:
        errors.append("Please rate at least one movie before requesting recommendations.")
        return cleaned, warnings, errors

    for raw_mid, raw_rating in ratings.items():
        try:
            mid = int(raw_mid)
        except (TypeError, ValueError):
            warnings.append(f"Skipped invalid movie ID: {raw_mid!r}.")
            continue
        if mid not in valid_set:
            warnings.append(f"Skipped unknown movie ID {mid} (not in MovieLens 100K).")
            continue
        ok, msg = validate_rating(raw_rating)
        if not ok:
            warnings.append(f"Skipped movie {mid}: {msg}")
            continue
        cleaned[mid] = float(raw_rating)

    if not cleaned:
        errors.append("No valid (movie, rating) pairs remain after validation.")
        return cleaned, warnings, errors

    if model_key in CF_MODEL_KEYS and len(cleaned) < min_ratings_for_cf:
        warnings.append(
            f"Collaborative filtering works best with at least {min_ratings_for_cf} ratings "
            f"(you provided {len(cleaned)}). Consider rating more movies or trying Content-Based / Hybrid."
        )

    return cleaned, warnings, errors


def validate_genres(selected_genres: Iterable[str]) -> tuple[list[str], str | None]:
    """Validate selected genre names against config.GENRES (excluding 'unknown')."""
    allowed = [g for g in config.GENRES if g != "unknown"]
    allowed_set = set(allowed)
    valid = [g for g in selected_genres if g in allowed_set]
    if not valid:
        return [], "Please select at least one valid genre."
    return valid, None


def validate_chat_input(
    message: str,
    max_chars: int = 500,
    calls_used: int = 0,
    max_calls: int = 25,
) -> tuple[bool, str]:
    """Guardrails for the Smart Data Mining Assistant input box."""
    if calls_used >= max_calls:
        return False, f"Session limit reached ({max_calls} questions). Refresh the page to start a new session."
    if not message or not message.strip():
        return False, "Please enter a question about the dataset, segments, or models."
    if len(message.strip()) > max_chars:
        return False, f"Question is too long ({len(message.strip())} chars). Keep it under {max_chars} characters."
    return True, ""


# ---------------------------------------------------------------------------
# Model registry & artifact loading
# ---------------------------------------------------------------------------

def load_model_registry(
    train_df: pd.DataFrame | None = None,
    artifacts_dir: Path = config.ARTIFACTS,
) -> dict[str, dict[str, Any]]:
    """Discover and load trained BaseRecommender models from artifacts_dir.

    Always ensures a working PopularityRecommender fallback when train_df is
    supplied, so the app never fails with an empty registry.
    """
    registry: dict[str, dict[str, Any]] = {}

    for spec in ARTIFACT_MODEL_SPECS:
        path = Path(artifacts_dir) / spec.artifact_file
        if path.exists():
            try:
                model = joblib.load(path)
                if not isinstance(model, BaseRecommender):
                    registry[spec.key] = {
                        "spec": spec,
                        "model": None,
                        "status": "invalid",
                        "message": f"Artifact {spec.artifact_file} does not subclass BaseRecommender.",
                    }
                else:
                    registry[spec.key] = {
                        "spec": spec,
                        "model": model,
                        "status": "loaded",
                        "message": f"Loaded from {path.name}",
                    }
            except Exception as exc:  # pragma: no cover - defensive
                registry[spec.key] = {
                    "spec": spec,
                    "model": None,
                    "status": "error",
                    "message": f"Could not load {spec.artifact_file}: {exc}",
                }
        else:
            registry[spec.key] = {
                "spec": spec,
                "model": None,
                "status": "missing",
                "message": "Not trained yet (awaiting artifact).",
            }

    # Guarantee a working baseline even before `python -m src.train_all` runs
    if registry["popularity"]["model"] is None and train_df is not None and not train_df.empty:
        pop_model = PopularityRecommender(m=25.0).fit(train_df)
        registry["popularity"]["model"] = pop_model
        registry["popularity"]["status"] = "fitted_live"
        registry["popularity"]["message"] = "Fitted live on training split (default baseline)."

    return registry


def get_available_models(registry: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return only entries in the registry that have a ready-to-use model instance."""
    return {k: v for k, v in registry.items() if v.get("model") is not None}


# ---------------------------------------------------------------------------
# Formatting & inference helpers (shared parity with notebooks)
# ---------------------------------------------------------------------------

def format_movie_genres(item_row: pd.Series) -> str:
    """Convert binary genre columns on an item row into a readable comma-separated list."""
    genres = [g for g in config.GENRES if g != "unknown" and g in item_row.index and item_row[g] == 1]
    return ", ".join(genres) if genres else "Unknown"


def build_item_lookup(items_df: pd.DataFrame) -> pd.DataFrame:
    """Return an indexed movie metadata frame with clean title, release_year, and genres."""
    lookup = items_df[["movie_id", "title", "release_year"]].copy()
    genre_cols = [g for g in config.GENRES if g != "unknown" and g in items_df.columns]
    lookup["genres"] = items_df[genre_cols].apply(
        lambda row: ", ".join(g for g in genre_cols if row[g] == 1) or "Unknown",
        axis=1,
    )
    return lookup.drop_duplicates(subset=["movie_id"]).set_index("movie_id")


def enrich_recommendations(
    recs: pd.DataFrame,
    items_df: pd.DataFrame,
    model_name: str,
    context_note: str = "",
) -> pd.DataFrame:
    """Attach title, release_year, genres, and a human-readable explanation to raw recs."""
    if recs is None or recs.empty:
        return pd.DataFrame(columns=["movie_id", "title", "release_year", "genres", "score", "explanation"])

    lookup = build_item_lookup(items_df)
    out = recs[["movie_id", "score"]].copy()
    out["title"] = out["movie_id"].map(lookup["title"]).fillna("Unknown Title")
    out["release_year"] = out["movie_id"].map(lookup["release_year"])
    out["genres"] = out["movie_id"].map(lookup["genres"]).fillna("Unknown")

    if "explanation" in recs.columns:
        out["explanation"] = recs["explanation"].values
    else:
        default_expl = context_note or f"Top match from {model_name}."
        out["explanation"] = [
            f"{default_expl} (Genres: {g})" for g in out["genres"]
        ]

    return out[["movie_id", "title", "release_year", "genres", "score", "explanation"]].reset_index(drop=True)


def get_recommendations_for_user(
    model: BaseRecommender,
    user_id: int,
    k: int,
    items_df: pd.DataFrame,
    exclude_seen: bool = True,
) -> pd.DataFrame:
    """Run model.recommend and enrich with movie metadata without altering order/scores."""
    raw = model.recommend(user_id=user_id, k=k, exclude_seen=exclude_seen)
    return enrich_recommendations(
        raw,
        items_df=items_df,
        model_name=model.name,
        context_note=f"Recommended for User #{user_id} by {model.name}",
    )


def get_recommendations_for_profile(
    model: BaseRecommender,
    profile: dict[int, float],
    k: int,
    items_df: pd.DataFrame,
) -> pd.DataFrame:
    """Run model.recommend_for_profile and enrich with movie metadata."""
    raw = model.recommend_for_profile(profile, k=k)
    return enrich_recommendations(
        raw,
        items_df=items_df,
        model_name=model.name,
        context_note=f"Matched to your {len(profile)}-movie profile via {model.name}",
    )


def get_cold_start_genre_recommendations(
    selected_genres: list[str],
    items_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    k: int = 10,
    m: float = 25.0,
) -> pd.DataFrame:
    """Recommend top movies matching selected genres using Bayesian weighted rating.

    Provides an immediate, real-data cold-start recommender that works alongside
    Role 4's ClusterColdStart once cluster artifacts are saved.
    """
    valid_genres, err = validate_genres(selected_genres)
    if err or ratings_df.empty or items_df.empty:
        return pd.DataFrame(columns=["movie_id", "title", "release_year", "genres", "score", "explanation"])

    global_mean = float(ratings_df["rating"].mean())
    stats = ratings_df.groupby("movie_id")["rating"].agg(count="count", mean="mean")
    stats["bayesian_score"] = (
        stats["count"] / (stats["count"] + m) * stats["mean"]
        + m / (stats["count"] + m) * global_mean
    )

    present_genres = [g for g in valid_genres if g in items_df.columns]
    if not present_genres:
        return pd.DataFrame(columns=["movie_id", "title", "release_year", "genres", "score", "explanation"])

    genre_hits = items_df[present_genres].sum(axis=1)
    candidates = items_df.loc[genre_hits > 0, ["movie_id"]].copy()
    candidates["matched_genres"] = genre_hits.loc[genre_hits > 0].values
    candidates = candidates.merge(stats, left_on="movie_id", right_index=True, how="inner")

    if candidates.empty:
        return pd.DataFrame(columns=["movie_id", "title", "release_year", "genres", "score", "explanation"])

    # Slight boost for matching multiple selected genres while keeping Bayesian quality primary
    candidates["score"] = candidates["bayesian_score"] + 0.15 * (candidates["matched_genres"] - 1)
    top = candidates.sort_values(["score", "count"], ascending=[False, False]).head(k).copy()
    top["explanation"] = [
        f"Matches {int(mh)} of your selected genres · Bayesian avg {bs:.2f} ({int(cnt)} ratings)"
        for mh, bs, cnt in zip(top["matched_genres"], top["bayesian_score"], top["count"])
    ]
    return enrich_recommendations(top, items_df=items_df, model_name="genre_cold_start")


def load_csv_artifact(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Safely load a CSV result table from results/ without raising tracebacks in UI."""
    p = Path(path)
    if not p.exists():
        return None, f"`{p.name}` has not been generated yet."
    try:
        df = pd.read_csv(p)
        if df.empty:
            return None, f"`{p.name}` exists but is empty."
        return df, None
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"Could not read `{p.name}`: {exc}"
