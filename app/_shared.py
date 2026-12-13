"""Cached data and model loaders shared across all Streamlit pages.

Owner: Role 6 (Youssef Gamal)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.app_helpers import load_model_registry  # noqa: E402
from src.data_utils import (  # noqa: E402
    chronological_split,
    ensure_data,
    load_items,
    load_ratings,
    load_splits,
    load_users,
)


@st.cache_data(show_spinner="Loading MovieLens 100K dataset ...")
def get_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ratings, items, and users (downloading ml-100k on first run if needed)."""
    ensure_data()
    ratings = load_ratings()
    items = load_items()
    users = load_users()
    return ratings, items, users


@st.cache_data(show_spinner="Preparing train/val/test splits ...")
def get_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load saved parquet splits if present, else compute deterministic chronological split."""
    train_path = config.DATA_SPLITS / "train.parquet"
    if train_path.exists():
        return load_splits()
    ratings, _, _ = get_dataset()
    return chronological_split(ratings)


@st.cache_resource(show_spinner="Loading and verifying trained recommenders ...")
def get_model_registry() -> dict:
    """Load verified models from artifacts/ (with train+val live baseline fallbacks)."""
    train, val, _ = get_splits()
    return load_model_registry(train_df=train, val_df=val, artifacts_dir=config.ARTIFACTS)


def safe_load_all():
    """Load dataset, splits, and model registry with friendly error handling."""
    try:
        ratings, items, users = get_dataset()
        train, val, test = get_splits()
        registry = get_model_registry()
        return ratings, items, users, train, val, test, registry
    except Exception as exc:
        st.error(
            "Could not load the MovieLens 100K dataset or model artifacts. "
            "Please check your internet connection and try refreshing the page."
        )
        st.caption(f"Technical detail: {exc}")
        st.stop()
