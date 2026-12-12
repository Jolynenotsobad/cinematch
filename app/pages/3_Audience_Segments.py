"""Audience Segments (User Clustering) page (Role 6 + Role 4)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import safe_load_all  # noqa: E402
from src import config  # noqa: E402
from src.app_helpers import load_csv_artifact  # noqa: E402

st.set_page_config(page_title="Audience Segments | CineMatch", page_icon="👥", layout="wide")

ratings, items, users, train, _, _, _ = safe_load_all()

st.title("👥 Audience Segments (User Clustering)")
st.caption("Behavioral user segments discovered via K-Means, Ward Hierarchical Clustering, and PCA.")

profiles_df, prof_err = load_csv_artifact(config.RESULTS / "cluster_profiles.csv")
user_clusters_df, uc_err = load_csv_artifact(config.RESULTS / "user_clusters.csv")

if profiles_df is not None:
    st.subheader("Discovered Segment Profiles")
    st.dataframe(profiles_df, use_container_width=True, hide_index=True)

    if user_clusters_df is not None and {"pc1", "pc2", "cluster"}.issubset(user_clusters_df.columns):
        st.subheader("2D PCA Projection of User Segments")
        hover_cols = [c for c in ["user_id", "cluster_name", "mean_rating", "rating_count"] if c in user_clusters_df.columns]
        fig = px.scatter(
            user_clusters_df,
            x="pc1",
            y="pc2",
            color=user_clusters_df["cluster"].astype(str),
            hover_data=hover_cols,
            title="User Segments in PCA Space",
            labels={"color": "Cluster", "pc1": "PC 1", "pc2": "PC 2"},
            opacity=0.75,
        )
        fig.update_layout(height=460)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("PCA 2D scatter will render automatically once `results/user_clusters.csv` includes `pc1`, `pc2`, and `cluster`.")

    # Optional live segment assignment if Role 4 exposes assign_cluster in src/clustering.py
    try:
        from src import clustering as cl_mod  # noqa: E402

        if hasattr(cl_mod, "assign_cluster"):
            st.divider()
            st.subheader("Find Your Audience Segment")
            genre_choices = [g for g in config.GENRES if g != "unknown"]
            picked = st.multiselect("Pick your favorite genres", options=genre_choices, default=["Drama", "Comedy"])
            if picked and st.button("Assign Segment", type="primary"):
                result = cl_mod.assign_cluster({"genres": picked})
                st.success(f"Assigned Segment: **{result}**")
    except Exception as exc:
        st.warning(f"Segment assignment helper is not ready yet: {exc}")
else:
    st.info(
        "Clustering artifacts (`results/cluster_profiles.csv` and `results/user_clusters.csv`) "
        "will appear here automatically once **Role 4 (Youssef Elserafy)** merges Phase 3 clustering."
    )
    st.subheader("Interim Audience Demographics Preview (MovieLens 100K)")
    c1, c2 = st.columns(2)
    with c1:
        occ = users["occupation"].value_counts().head(12).reset_index()
        occ.columns = ["Occupation", "Users"]
        fig_occ = px.bar(occ, x="Users", y="Occupation", orientation="h", title="Top 12 User Occupations")
        fig_occ.update_layout(height=380, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_occ, use_container_width=True)
    with c2:
        fig_age = px.histogram(users, x="age", color="gender", nbins=25, barmode="overlay", title="Age Distribution by Gender")
        fig_age.update_layout(height=380)
        st.plotly_chart(fig_age, use_container_width=True)
