"""Fit every model on train (tuning) or train+val (final), save verified artifacts/ and reference predictions.

Usage:
    python -m src.train_all               # fits on train (matches val-tuned Phase 3 artifacts)
    python -m src.train_all --split train_val  # final refit on train + validation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from .app_helpers import (
    build_fit_splits,
    export_reference_predictions,
    load_model_registry,
    save_model_artifact,
    verify_registry_against_reference,
)
from .clustering import CHOSEN_K, ClusterColdStart
from .content_hybrid import ContentBased, HybridRecommender
from .data_utils import load_items, load_splits
from .item_knn import ItemKNN
from .matrix_factorization import MatrixFactorization
from .ranking_baselines import MostRatedRecommender
from .recommenders import BaseRecommender, BiasBaseline, PopularityRecommender
from .user_knn import UserKNN


def _load_best_params(results_dir: Path) -> dict[str, Any]:
    path = Path(results_dir) / "best_params.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_models(
    best_params: dict[str, Any] | None = None,
    items_df: pd.DataFrame | None = None,
    fast: bool = False,
) -> dict[str, BaseRecommender]:
    """Instantiate all 9 models matching ARTIFACT_MODEL_SPECS."""
    params = best_params or {}
    bias_p = params.get("bias_baseline", {})
    uknn_p = params.get("user_knn", {})
    iknn_p = params.get("item_knn", {})
    mf_p = params.get("matrix_factorization", {})

    mf_kwargs = {
        "n_factors": 8 if fast else int(mf_p.get("n_factors", 64)),
        "lr": float(mf_p.get("lr", 0.015)),
        "reg": float(mf_p.get("reg", 0.1)),
        "n_epochs": 6 if fast else int(mf_p.get("n_epochs", 30)),
        "batch_size": 64 if fast else int(mf_p.get("batch_size", 128)),
        "seed": config.SEED,
    }
    cb_kwargs = {
        "representation": "genre_decade",
        "bayes_m": 25.0,
        "prior_weight": 0.5,
        "items": items_df,
        "seed": config.SEED,
    }

    return {
        "popularity": PopularityRecommender(m=500.0),
        "most_rated": MostRatedRecommender(),
        "bias_baseline": BiasBaseline(
            lam_item=float(bias_p.get("lam_item", 10.0)),
            lam_user=float(bias_p.get("lam_user", 15.0)),
            n_iter=int(bias_p.get("n_iter", 10)),
        ),
        "user_knn": UserKNN(
            k=min(10, int(uknn_p.get("k", 40))) if fast else int(uknn_p.get("k", 40)),
            shrinkage=float(uknn_p.get("shrinkage", 10.0)),
            similarity=str(uknn_p.get("similarity", "centered_cosine")),
            min_overlap=2 if fast else int(uknn_p.get("min_overlap", 5)),
        ),
        "item_knn": ItemKNN(
            k=min(10, int(iknn_p.get("k", 40))) if fast else int(iknn_p.get("k", 40)),
            shrinkage=float(iknn_p.get("shrinkage", 0.0)),
            use_residuals=bool(iknn_p.get("use_residuals", True)),
        ),
        "matrix_factorization": MatrixFactorization(**mf_kwargs),
        "content_based": ContentBased(**cb_kwargs),
        "hybrid": HybridRecommender(
            cf_model=MatrixFactorization(**mf_kwargs),
            content_model=ContentBased(**cb_kwargs),
            alpha=0.5,
            norm_method="minmax",
            switching_threshold=10,
        ),
        "cluster_cold_start": ClusterColdStart(
            k=2 if fast else CHOSEN_K,
            m=10.0 if fast else 100.0,
            items=items_df,
        ),
    }


def train_all_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    items_df: pd.DataFrame | None = None,
    *,
    split: str = "train",
    artifacts_dir: Path = config.ARTIFACTS,
    results_dir: Path = config.RESULTS,
    fast: bool = False,
) -> dict[str, BaseRecommender]:
    """Fit all models on `split` ('train' or 'train_val'), save verified artifacts, and export golden refs."""
    if split not in ("train", "train_val"):
        raise ValueError(f"split must be 'train' or 'train_val', got {split!r}")

    splits = build_fit_splits(train_df, val_df)
    fit_df = splits[split]
    items = load_items() if items_df is None else items_df

    artifacts_path = Path(artifacts_dir)
    results_path = Path(results_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    best_params = _load_best_params(results_path)
    models = build_models(best_params=best_params, items_df=items, fast=fast)

    for key, model in models.items():
        model.fit(fit_df)
        out_file = artifacts_path / f"{key}.joblib"
        save_model_artifact(model, out_file, fit_df=fit_df, fit_split=split)
        size_mb = out_file.stat().st_size / 1e6
        if size_mb >= 20.0:
            raise RuntimeError(f"{out_file.name} is {size_mb:.2f} MB (exceeds 20 MB GitHub artifact limit).")
        print(f"Saved {key:22s} -> {out_file.name} ({size_mb:.2f} MB, fit_split={split})")

    # Export golden reference predictions for notebook/app parity checks
    available_users = sorted(int(u) for u in fit_df["user_id"].unique())
    sample_users = [u for u in (1, 5, 10) if u in available_users] or available_users[:3]
    available_movies = sorted(int(m) for m in fit_df["movie_id"].unique())
    preferred_profile = {m: r for m, r in ((1, 5.0), (50, 5.0), (181, 4.0)) if m in available_movies}
    if len(preferred_profile) < 3:
        preferred_profile = {m: float(5 - (i % 3)) for i, m in enumerate(available_movies[:3])}

    ref_path = results_path / "reference_predictions.csv"
    export_reference_predictions(
        models=models,
        fit_df=fit_df,
        user_ids=sample_users,
        sample_profile=preferred_profile,
        out_path=ref_path,
        fit_split=split,
        k=5,
    )

    # Immediately verify registry loading & golden reference parity
    registry = load_model_registry(train_df=train_df, val_df=val_df, artifacts_dir=artifacts_path)
    for key in models:
        assert registry[key]["status"] == "loaded", f"{key} failed registry check: {registry[key]}"
    mismatches = verify_registry_against_reference(registry, items_df=items, ref_path=ref_path)
    if mismatches:
        raise RuntimeError("Golden reference verification failed:\n" + "\n".join(mismatches))

    print(f"Verified all {len(models)} artifacts and golden predictions in {ref_path.name}.")
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and export all CineMatch models.")
    parser.add_argument(
        "--split",
        choices=("train", "train_val"),
        default="train",
        help="Fit split ('train' matches Phase 3 artifacts; 'train_val' is final refit).",
    )
    args = parser.parse_args()

    train_df, val_df, _ = load_splits()
    items_df = load_items()
    train_all_models(train_df, val_df, items_df, split=args.split)


if __name__ == "__main__":
    main()
