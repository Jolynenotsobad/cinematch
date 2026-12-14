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
    page_icon="🎬",
    layout="wide",
)

ratings, items, users, train, val, test, registry = safe_load_all()
available_models = get_available_models(registry)

st.title("🎬 CineMatch")
st.caption(
    "Movie Recommendation & Audience Mining on MovieLens 100K · "
    "AIE323 Data Mining Final Project (Alamein International University)"
)

n_users = ratings["user_id"].nunique()
n_movies = ratings["movie_id"].nunique()
sparsity = (1.0 - len(ratings) / (n_users * n_movies)) * 100.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ratings", f"{len(ratings):,}")
c2.metric("Users", f"{n_users:,}")
c3.metric("Movies", f"{n_movies:,}")
c4.metric("Matrix Sparsity", f"{sparsity:.1f}%")
c5.metric("Ready Models", f"{len(available_models)} / {len(registry)}")

st.divider()

col_left, col_right = st.columns([1.2, 1.1])

with col_left:
    st.subheader("Explore CineMatch")
    st.markdown(
        """
Use the sidebar to navigate across the full data-mining application:

1. **Overview & EDA** — Interactive rating distributions, genre breakdowns, long-tail popularity, and sparsity insights.
2. **Recommend** — Generate real recommendations for an existing MovieLens user, a custom rated-movie profile, or a cold-start genre preference.
3. **Audience Segments** — Inspect discovered user clusters, genre over-representation, and segment assignments.
4. **Model Comparison** — Compare RMSE, NDCG@10, Precision@10, Coverage, Diversity, and Novelty across all models.
5. **What-If Simulator** — Modify ratings or preferences and compare original vs. updated top-K lists live.
6. **Smart Assistant** — Ask natural-language questions grounded strictly in real project data and tool outputs.
7. **About** — Dataset citation, experimental protocol, limitations, and team roster.
        """
    )

with col_right:
    st.subheader("Model Registry Status")
    rows = []
    for key, entry in registry.items():
        spec = entry["spec"]
        status_icon = {
            "loaded": "✅ Verified artifact",
            "fitted_live": "⚡ Ready (live baseline)",
            "missing": "⏳ Pending artifact",
            "stale": "🔄 Stale split/config",
            "incompatible": "⚠️ Incompatible schema",
            "unverified": "⚠️ Missing metadata",
            "invalid": "⚠️ Invalid object",
            "error": "❌ Load error",
        }.get(entry["status"], entry["status"])
        fit_label = {"train_val": "train + val", "train": "train"}.get(entry.get("fit_split"), "—")
        rows.append(
            {
                "Model": spec.display_name,
                "Fit Split": fit_label,
                "Status": status_icon,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.info(
    f"Chronological per-user split active: **{len(train):,}** train · "
    f"**{len(val):,}** validation (**{len(train) + len(val):,}** final refit) · "
    f"**{len(test):,}** held-out test ratings (seed 42, zero leakage)."
)
