"""Shared app helpers: verified model registry, split parity, input validation, and grounding checks.

Owner: Role 6

Kept independent of Streamlit so both notebooks, train_all.py, and pytest can
import and test every function directly, guaranteeing train/inference parity.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from . import config
from .ranking_baselines import MostRatedRecommender
from .recommenders import BaseRecommender, PopularityRecommender

ARTIFACT_SCHEMA_VERSION = 1
VALID_FIT_SPLITS = ("train", "train_val")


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
        description="Bayesian weighted average rating across fit interactions.",
    ),
    ModelSpec(
        key="most_rated",
        display_name="Most-Rated Baseline (Rating Count)",
        artifact_file="most_rated.joblib",
        category="Baseline",
        min_ratings_for_profile=0,
        description="Ranks unseen movies strictly by number of ratings.",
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
        display_name="Content-Based (Genres + Decade + Prior)",
        artifact_file="content_based.joblib",
        category="Content-Based",
        min_ratings_for_profile=1,
        description="Matches movie genre + release-decade vectors with a Bayesian popularity prior.",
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
# Split fingerprinting & verified artifact persistence
# ---------------------------------------------------------------------------

def build_fit_splits(
    train_df: pd.DataFrame | None,
    val_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Return canonical DataFrames for 'train' and 'train_val'."""
    splits: dict[str, pd.DataFrame] = {}
    if train_df is not None and not train_df.empty:
        splits["train"] = train_df
        if val_df is not None and not val_df.empty:
            splits["train_val"] = pd.concat([train_df, val_df], ignore_index=True)
        else:
            splits["train_val"] = train_df
    return splits


def compute_split_hash(df: pd.DataFrame) -> str:
    """Order-independent SHA-256 fingerprint of (user_id, movie_id, rating) interactions."""
    if df is None or df.empty:
        return "empty"
    canonical = (
        df[["user_id", "movie_id", "rating"]]
        .assign(
            user_id=lambda d: d["user_id"].astype(np.int64),
            movie_id=lambda d: d["movie_id"].astype(np.int64),
            rating=lambda d: np.round(d["rating"].astype(np.float64), 4),
        )
        .sort_values(["user_id", "movie_id", "rating"])
    )
    payload = pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def build_artifact_metadata(
    model: BaseRecommender,
    fit_df: pd.DataFrame,
    fit_split: str = "train_val",
) -> dict[str, Any]:
    """Create verifiable metadata recording exact split, config, and class lineage."""
    if fit_split not in VALID_FIT_SPLITS:
        raise ValueError(f"fit_split must be one of {VALID_FIT_SPLITS}, got {fit_split!r}")
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_name": getattr(model, "name", "unknown"),
        "class_path": f"{type(model).__module__}.{type(model).__qualname__}",
        "fit_split": fit_split,
        "split_hash": compute_split_hash(fit_df),
        "n_ratings": int(len(fit_df)),
        "n_users": int(fit_df["user_id"].nunique()),
        "n_movies": int(fit_df["movie_id"].nunique()),
        "seed": config.SEED,
        "relevance_threshold": config.RELEVANCE_THRESHOLD,
    }


def save_model_artifact(
    model: BaseRecommender,
    path: Path,
    fit_df: pd.DataFrame,
    fit_split: str = "train_val",
) -> dict[str, Any]:
    """Save a BaseRecommender inside a verified metadata envelope."""
    if not isinstance(model, BaseRecommender):
        raise TypeError("Only BaseRecommender instances can be saved as model artifacts.")
    meta = build_artifact_metadata(model, fit_df=fit_df, fit_split=fit_split)
    envelope = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model": model,
        "metadata": meta,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(envelope, out_path, compress=3)
    return meta


def _verify_loaded_artifact(
    payload: Any,
    spec: ModelSpec,
    expected_hashes: dict[str, str],
    strict_metadata: bool,
) -> dict[str, Any]:
    """Validate an object loaded from artifacts/*.joblib against active config and splits."""
    if isinstance(payload, dict) and "model" in payload and "metadata" in payload:
        model = payload["model"]
        meta = payload["metadata"]
        if not isinstance(model, BaseRecommender):
            return {
                "spec": spec,
                "model": None,
                "status": "invalid",
                "fit_split": None,
                "metadata": meta,
                "message": f"{spec.artifact_file}: wrapped object does not subclass BaseRecommender.",
            }
        if meta.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            return {
                "spec": spec,
                "model": None,
                "status": "incompatible",
                "fit_split": None,
                "metadata": meta,
                "message": (
                    f"{spec.artifact_file}: schema_version={meta.get('schema_version')} "
                    f"(expected {ARTIFACT_SCHEMA_VERSION})."
                ),
            }
        actual_class = f"{type(model).__module__}.{type(model).__qualname__}"
        if meta.get("class_path") and meta["class_path"] != actual_class:
            return {
                "spec": spec,
                "model": None,
                "status": "incompatible",
                "fit_split": None,
                "metadata": meta,
                "message": f"{spec.artifact_file}: class path mismatch ({meta['class_path']} != {actual_class}).",
            }
        if meta.get("seed") != config.SEED or meta.get("relevance_threshold") != config.RELEVANCE_THRESHOLD:
            return {
                "spec": spec,
                "model": None,
                "status": "stale",
                "fit_split": None,
                "metadata": meta,
                "message": f"{spec.artifact_file}: config mismatch (seed or relevance_threshold changed).",
            }
        fit_split = meta.get("fit_split")
        if fit_split not in VALID_FIT_SPLITS:
            return {
                "spec": spec,
                "model": None,
                "status": "incompatible",
                "fit_split": None,
                "metadata": meta,
                "message": f"{spec.artifact_file}: invalid fit_split {fit_split!r}.",
            }
        if fit_split in expected_hashes and meta.get("split_hash") != expected_hashes[fit_split]:
            return {
                "spec": spec,
                "model": None,
                "status": "stale",
                "fit_split": fit_split,
                "metadata": meta,
                "message": (
                    f"{spec.artifact_file}: stale split_hash ({meta.get('split_hash')} != "
                    f"{expected_hashes[fit_split]} for {fit_split})."
                ),
            }
        return {
            "spec": spec,
            "model": model,
            "status": "loaded",
            "fit_split": fit_split,
            "metadata": meta,
            "message": f"Loaded verified artifact ({fit_split}, {meta.get('n_ratings', '?'):,} ratings).",
        }

    # Bare pickle without metadata envelope
    if isinstance(payload, BaseRecommender):
        if strict_metadata:
            return {
                "spec": spec,
                "model": None,
                "status": "unverified",
                "fit_split": None,
                "metadata": None,
                "message": (
                    f"{spec.artifact_file}: missing metadata envelope. "
                    "Save artifacts via save_model_artifact() to verify split & config parity."
                ),
            }
        return {
            "spec": spec,
            "model": payload,
            "status": "loaded_unverified",
            "fit_split": "train_val",
            "metadata": None,
            "message": f"Loaded unverified pickle from {spec.artifact_file}.",
        }

    return {
        "spec": spec,
        "model": None,
        "status": "invalid",
        "fit_split": None,
        "metadata": None,
        "message": f"Artifact {spec.artifact_file} does not subclass BaseRecommender.",
    }


def load_model_registry(
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    artifacts_dir: Path = config.ARTIFACTS,
    strict_metadata: bool = True,
) -> dict[str, dict[str, Any]]:
    """Discover, verify, and load trained BaseRecommender models from artifacts_dir.

    Final models and live baseline fallbacks both default to `train_val` (train + val)
    when `val_df` is supplied, keeping history panels, seen exclusions, and model fits
    on the exact same split.
    """
    fit_splits = build_fit_splits(train_df, val_df)
    expected_hashes = {name: compute_split_hash(df) for name, df in fit_splits.items()}

    registry: dict[str, dict[str, Any]] = {}
    for spec in ARTIFACT_MODEL_SPECS:
        path = Path(artifacts_dir) / spec.artifact_file
        if path.exists():
            try:
                payload = joblib.load(path)
                registry[spec.key] = _verify_loaded_artifact(
                    payload, spec=spec, expected_hashes=expected_hashes, strict_metadata=strict_metadata
                )
            except Exception as exc:
                registry[spec.key] = {
                    "spec": spec,
                    "model": None,
                    "status": "error",
                    "fit_split": None,
                    "metadata": None,
                    "message": f"Could not load {spec.artifact_file}: {exc}",
                }
        else:
            registry[spec.key] = {
                "spec": spec,
                "model": None,
                "status": "missing",
                "fit_split": None,
                "metadata": None,
                "message": "Not trained yet (awaiting artifact).",
            }

    # Live fallbacks use train_val when val_df is provided (matching final refit protocol), else train
    if fit_splits:
        default_split_key = "train_val" if (val_df is not None and not val_df.empty) else "train"
        fit_df = fit_splits[default_split_key]
        split_label = "train + validation" if default_split_key == "train_val" else "train"

        if registry["popularity"]["model"] is None and registry["popularity"]["status"] == "missing":
            pop_model = PopularityRecommender(m=25.0).fit(fit_df)
            registry["popularity"].update(
                model=pop_model,
                status="fitted_live",
                fit_split=default_split_key,
                metadata=build_artifact_metadata(pop_model, fit_df, fit_split=default_split_key),
                message=f"Fitted live on {split_label} ({len(fit_df):,} ratings).",
            )

        if registry["most_rated"]["model"] is None and registry["most_rated"]["status"] == "missing":
            mr_model = MostRatedRecommender().fit(fit_df)
            registry["most_rated"].update(
                model=mr_model,
                status="fitted_live",
                fit_split=default_split_key,
                metadata=build_artifact_metadata(mr_model, fit_df, fit_split=default_split_key),
                message=f"Fitted live on {split_label} ({len(fit_df):,} ratings).",
            )

    return registry


def get_available_models(registry: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return only entries in the registry that have a verified, ready-to-use model instance."""
    return {k: v for k, v in registry.items() if v.get("model") is not None}


def get_model_history_df(
    entry: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return the exact rating DataFrame and human label that `entry['model']` was fitted on."""
    fit_split = entry.get("fit_split") or "train_val"
    if fit_split == "train_val" and val_df is not None and not val_df.empty:
        return pd.concat([train_df, val_df], ignore_index=True), "train + validation"
    return train_df, "train"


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
# LLM numeric-grounding verifier (prevents invented/rounded/mixed numbers)
# ---------------------------------------------------------------------------

def _collect_allowed_numbers(obj: Any) -> set[str]:
    """Extract canonical numeric representations permitted by a tool result dict."""
    allowed: set[str] = set()
    if isinstance(obj, bool) or obj is None:
        return allowed
    if isinstance(obj, (int, np.integer)):
        val = int(obj)
        allowed.add(str(val))
        allowed.add(f"{val}.0")
        return allowed
    if isinstance(obj, (float, np.floating)):
        if np.isnan(obj) or np.isinf(obj):
            return allowed
        fval = float(obj)
        for fmt in (f"{fval}", f"{fval:.1f}", f"{fval:.2f}", f"{fval:.3f}", f"{fval:.4f}", f"{fval:.4g}"):
            allowed.add(fmt)
            if "." in fmt:
                allowed.add(fmt.rstrip("0").rstrip("."))
        return allowed
    if isinstance(obj, str):
        # Permit numbers embedded in tool keys/titles/metric names (e.g. "NDCG@10", "Toy Story (1995)", "100K")
        for token in re.findall(r"\d+(?:\.\d+)?", obj.replace(",", "")):
            allowed.add(token)
        return allowed
    if isinstance(obj, dict):
        for k, v in obj.items():
            allowed |= _collect_allowed_numbers(str(k))
            allowed |= _collect_allowed_numbers(v)
        return allowed
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            allowed |= _collect_allowed_numbers(item)
    return allowed


def verify_grounded_answer(
    candidate_text: str,
    tool_result: dict[str, Any],
    fallback_text: str,
) -> tuple[str, bool]:
    """Verify that an LLM reply never states a number absent from `tool_result`.

    - If `tool_result['available']` is False, any numeric claim or missing refusal is
      rejected and replaced with `fallback_text`.
    - Every numeric token in `candidate_text` must match a value present in `tool_result`
      (or standard 1..N list numbering when listing `N` returned items). Otherwise, the
      LLM text is discarded and `fallback_text` (deterministic template output) is used.
    Returns `(safe_text, passed_verification)`.
    """
    if not candidate_text or not candidate_text.strip():
        return fallback_text, False

    clean_candidate = candidate_text.replace(",", "")
    tokens = re.findall(r"\d+(?:\.\d+)?", clean_candidate)

    if not tool_result or not tool_result.get("available", False):
        refusal_phrases = ("don't have", "not available", "no movie", "no cluster", "is not in")
        has_refusal = any(p in candidate_text.lower() for p in refusal_phrases)
        if tokens or not has_refusal:
            return fallback_text, False
        return candidate_text, True

    allowed = _collect_allowed_numbers(tool_result)
    # Allow "out of 5" rating scale reference and 1..N rank indices when listing returned rows
    allowed.add("5")
    for list_key in ("movies", "genres", "models", "clusters"):
        if isinstance(tool_result.get(list_key), list):
            for idx in range(1, len(tool_result[list_key]) + 1):
                allowed.add(str(idx))

    for tok in tokens:
        norm = tok.rstrip("0").rstrip(".") if "." in tok else tok
        if tok not in allowed and norm not in allowed:
            return fallback_text, False

    return candidate_text, True


# ---------------------------------------------------------------------------
# Formatting, inference & golden-reference parity helpers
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


def format_assistant_mode(from_gemini: bool, api_key: str | None, model_name: str) -> str:
    """Return the accurate runtime mode label based on whether Gemini actually answered."""
    if from_gemini:
        return f"gemini ({model_name})"
    if api_key:
        return "deterministic_keyword_router (gemini fallback)"
    return "deterministic_keyword_router"


def _resolve_movie_ids_in_text(text: str, title_map: dict[int, str]) -> str:
    """Replace 'Movie #<id>' tokens with real movie titles when available."""
    return re.sub(
        r"Movie #(\d+)",
        lambda m: title_map.get(int(m.group(1)), m.group(0)),
        str(text),
    )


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
    title_map = {int(mid): str(title) for mid, title in lookup["title"].items()}
    out = recs[["movie_id", "score"]].copy()
    out["title"] = out["movie_id"].map(lookup["title"]).fillna("Unknown Title")
    out["release_year"] = out["movie_id"].map(lookup["release_year"])
    out["genres"] = out["movie_id"].map(lookup["genres"]).fillna("Unknown")

    if "explanation" in recs.columns:
        out["explanation"] = [
            _resolve_movie_ids_in_text(txt, title_map) for txt in recs["explanation"].values
        ]
    else:
        default_expl = context_note or f"Top match from {model_name}."
        out["explanation"] = [f"{default_expl} (Genres: {g})" for g in out["genres"]]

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


def export_reference_predictions(
    models: dict[str, BaseRecommender],
    fit_df: pd.DataFrame,
    user_ids: Iterable[int],
    sample_profile: dict[int, float],
    out_path: Path,
    fit_split: str = "train_val",
    k: int = 5,
    model_fit_splits: dict[str, tuple[str, pd.DataFrame]] | None = None,
) -> pd.DataFrame:
    """Export golden predictions from notebooks / train_all.py to link notebook runs to the app."""
    default_hash = compute_split_hash(fit_df)
    profile_json = json.dumps({str(int(m)): float(r) for m, r in sorted(sample_profile.items())})
    rows: list[dict[str, Any]] = []

    for model_key, model in models.items():
        if model_fit_splits and model_key in model_fit_splits:
            m_split, m_df = model_fit_splits[model_key]
            m_hash = compute_split_hash(m_df)
        else:
            m_split, m_hash = fit_split, default_hash

        for uid in user_ids:
            recs = model.recommend(user_id=int(uid), k=k, exclude_seen=True)
            for rank, rec in enumerate(recs.itertuples(index=False), start=1):
                rows.append(
                    {
                        "model_key": model_key,
                        "fit_split": m_split,
                        "split_hash": m_hash,
                        "query_type": "user",
                        "query_payload": str(int(uid)),
                        "rank": rank,
                        "movie_id": int(rec.movie_id),
                        "score": float(rec.score),
                    }
                )
        try:
            prof_recs = model.recommend_for_profile(sample_profile, k=k)
            for rank, rec in enumerate(prof_recs.itertuples(index=False), start=1):
                rows.append(
                    {
                        "model_key": model_key,
                        "fit_split": m_split,
                        "split_hash": m_hash,
                        "query_type": "profile",
                        "query_payload": profile_json,
                        "rank": rank,
                        "movie_id": int(rec.movie_id),
                        "score": float(rec.score),
                    }
                )
        except NotImplementedError:
            pass

    df = pd.DataFrame(rows)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def verify_registry_against_reference(
    registry: dict[str, dict[str, Any]],
    items_df: pd.DataFrame,
    ref_path: Path,
) -> list[str]:
    """Compare loaded app registry outputs against exported notebook/training reference CSV.

    Returns a list of mismatch descriptions (empty list means 100% agreement).
    """
    ref_df, err = load_csv_artifact(ref_path)
    if ref_df is None:
        return [err or f"Missing reference file: {ref_path}"]

    mismatches: list[str] = []
    grouped = ref_df.groupby(["model_key", "query_type", "query_payload"], sort=False)

    for (model_key, query_type, query_payload), expected in grouped:
        entry = registry.get(model_key)
        if entry is None or entry.get("model") is None:
            mismatches.append(f"{model_key}: model not available in registry (status={entry and entry.get('status')}).")
            continue

        expected_sorted = expected.sort_values("rank")
        exp_split = expected_sorted["fit_split"].iloc[0]
        exp_hash = expected_sorted["split_hash"].iloc[0]
        meta = entry.get("metadata") or {}

        if entry.get("fit_split") != exp_split:
            mismatches.append(f"{model_key}: fit_split={entry.get('fit_split')} != reference {exp_split}.")
            continue
        if meta.get("split_hash") and meta["split_hash"] != exp_hash:
            mismatches.append(f"{model_key}: split_hash={meta.get('split_hash')} != reference {exp_hash}.")
            continue

        k = len(expected_sorted)
        model = entry["model"]
        if query_type == "user":
            app_recs = get_recommendations_for_user(model, int(query_payload), k=k, items_df=items_df, exclude_seen=True)
        else:
            raw_prof = json.loads(query_payload)
            profile = {int(m): float(r) for m, r in raw_prof.items()}
            app_recs = get_recommendations_for_profile(model, profile, k=k, items_df=items_df)

        if list(app_recs["movie_id"]) != list(expected_sorted["movie_id"].astype(int)):
            mismatches.append(
                f"{model_key} ({query_type}={query_payload}): movie_ids {list(app_recs['movie_id'])} "
                f"!= reference {list(expected_sorted['movie_id'].astype(int))}."
            )
        elif not np.allclose(app_recs["score"].to_numpy(), expected_sorted["score"].to_numpy(), rtol=1e-5, atol=1e-6):
            mismatches.append(f"{model_key} ({query_type}={query_payload}): scores diverge from reference.")

    return mismatches


def get_cold_start_genre_recommendations(
    selected_genres: list[str],
    items_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    k: int = 10,
    m: float = 25.0,
) -> pd.DataFrame:
    """Recommend top movies matching selected genres using Bayesian weighted rating."""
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

    candidates["score"] = candidates["bayesian_score"] + 0.15 * (candidates["matched_genres"] - 1)
    top = candidates.sort_values(["score", "count", "movie_id"], ascending=[False, False, True]).head(k).copy()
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
    except Exception as exc:
        return None, f"Could not read `{p.name}`: {exc}"
