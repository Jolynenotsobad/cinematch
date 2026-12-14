"""CineMatch — Main Streamlit entry point (Role 6: Deployment & Integration Lead).

Run locally:
    streamlit run app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import safe_load_all  # noqa: E402
from src.app_helpers import get_available_models  # noqa: E402

st.set_page_config(
    page_title="CineMatch — Movie Recommendation & Audience Mining",
    page_icon=":material/movie:",
    layout="wide",
)

ratings, items, users, train, val, test, registry = safe_load_all()
available_models = get_available_models(registry)

st.title("CineMatch")
st.caption(
    "Movie Recommendation & Audience Mining on MovieLens 100K · "
    "AIE323 Data Mining · Alamein International University"
)

n_users = ratings["user_id"].nunique()
n_movies = ratings["movie_id"].nunique()
sparsity = (1.0 - len(ratings) / (n_users * n_movies)) * 100.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ratings", f"{len(ratings):,}")
c2.metric("Users", f"{n_users:,}")
c3.metric("Movies", f"{n_movies:,}")
c4.metric("Matrix Sparsity", f"{sparsity:.1f}%")
c5.metric("Loaded Models", f"{len(available_models)} / {len(registry)}")

st.divider()

col_left, col_right = st.columns([1.15, 1.15])

with col_left:
    st.subheader("Workspace")
    r1_a, r1_b = st.columns(2)
    with r1_a, st.container(border=True):
        st.markdown("**Movie Recommendations**")
        st.caption("Top-K ranking for existing users, custom rating profiles, or genre cold-start.")
        st.page_link("pages/2_Recommend.py", label="Open Recommender")
    with r1_b, st.container(border=True):
        st.markdown("**Audience Segments**")
        st.caption("Four K-Means behavioral personas, PCA map, and segment-based onboarding.")
        st.page_link("pages/3_Audience_Segments.py", label="Open Segments")

    r2_a, r2_b = st.columns(2)
    with r2_a, st.container(border=True):
        st.markdown("**What-If Simulator**")
        st.caption("Edit ratings, genre weights, or hybrid α and watch Top-K lists shift live.")
        st.page_link("pages/5_What_If.py", label="Open Simulator")
    with r2_b, st.container(border=True):
        st.markdown("**Smart Assistant**")
        st.caption("Natural-language Q&A backed by verified dataset and evaluation tools.")
        st.page_link("pages/6_Assistant.py", label="Open Assistant")

    r3_a, r3_b = st.columns(2)
    with r3_a, st.container(border=True):
        st.markdown("**Overview & EDA**")
        st.caption("Rating skew, genre distributions, and long-tail popularity curves.")
        st.page_link("pages/1_Overview_EDA.py", label="Open EDA")
    with r3_b, st.container(border=True):
        st.markdown("**Model Comparison**")
        st.caption("Held-out test metrics, paired bootstrap tests, and experiment logs.")
        st.page_link("pages/4_Model_Comparison.py", label="Open Evaluation")

with col_right:
    st.subheader("Model Registry")
    rows = []
    for key, entry in registry.items():
        spec = entry["spec"]
        status_label = {
            "loaded": "Verified",
            "fitted_live": "Live baseline",
            "missing": "Pending",
            "stale": "Stale split",
            "incompatible": "Schema mismatch",
            "unverified": "Unverified",
            "invalid": "Invalid",
            "error": "Error",
        }.get(entry["status"], entry["status"])
        fit_label = {"train_val": "train + val", "train": "train"}.get(entry.get("fit_split"), "—")
        rows.append(
            {
                "Model": spec.display_name,
                "Split": fit_label,
                "Status": status_label,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.caption(
    f"Chronological per-user split · {len(train):,} train · {len(val):,} validation "
    f"({len(train) + len(val):,} final refit) · {len(test):,} held-out test · seed 42"
)
