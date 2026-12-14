"""Cached data and model loaders shared across all Streamlit pages.

Owner: Role 6
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(ROOT)]:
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

CINEMA_PALETTE = ["#E11D48", "#F59E0B", "#38BDF8", "#10B981", "#A78BFA", "#FB7185"]
CINEMA_SCALE = ["#1E293B", "#881337", "#BE123C", "#E11D48", "#F59E0B"]


def apply_app_style() -> None:
    """Apply consistent Dark Cinema typography, spacing, and card styling across all pages."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
        }
        .block-container {
            padding-top: 2.1rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        h1 {
            letter-spacing: -0.025em;
            font-weight: 700 !important;
        }
        h2, h3 {
            letter-spacing: -0.015em;
            font-weight: 600 !important;
        }
        [data-testid="stMetric"] {
            background: #151923;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9CA3AF;
        }
        [data-testid="stMetricValue"] {
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        hr {
            border-color: rgba(255, 255, 255, 0.08) !important;
        }
        footer {
            visibility: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig, *, height: int | None = None):
    """Apply unified Dark Cinema styling to any Plotly figure."""
    layout = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(21,25,35,0.55)",
        "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#EAECEF", "size": 12},
        "title_font": {"size": 14, "color": "#F9FAFB"},
        "margin": {"l": 16, "r": 16, "t": 44, "b": 20},
        "hoverlabel": {
            "bgcolor": "#151923",
            "bordercolor": "rgba(255,255,255,0.16)",
            "font": {"color": "#F9FAFB", "size": 12},
        },
    }
    if height is not None:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.12)")
    return fig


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
    """Apply shared theme CSS and load dataset, splits, and model registry safely."""
    apply_app_style()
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
