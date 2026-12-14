"""Overview & Interactive EDA page (Role 6 + Role 1)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import CINEMA_PALETTE, CINEMA_SCALE, safe_load_all, style_fig  # noqa: E402
from src import config  # noqa: E402

st.set_page_config(page_title="Overview & EDA | CineMatch", page_icon=":material/bar_chart:", layout="wide")

ratings, items, users, train, val, test, _ = safe_load_all()

st.title("Overview & Exploratory Data Analysis")
st.caption("MovieLens 100K rating distributions, genre volume, user activity, and long-tail popularity.")

# Row 1: Rating distribution + User activity
col1, col2 = st.columns(2)

with col1:
    st.subheader("Rating Distribution")
    rating_counts = ratings["rating"].value_counts().sort_index().reset_index()
    rating_counts.columns = ["Rating", "Count"]
    fig_r = px.bar(
        rating_counts,
        x="Rating",
        y="Count",
        text_auto=True,
        color="Rating",
        color_continuous_scale=CINEMA_SCALE,
        title="Distribution of Explicit Ratings (1–5)",
    )
    fig_r.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig_r, height=360), use_container_width=True)
    pct_pos = (ratings["rating"] >= config.RELEVANCE_THRESHOLD).mean() * 100
    st.caption(
        f"Ratings skew positive (mean {ratings['rating'].mean():.2f}; "
        f"{pct_pos:.1f}% are ≥ {config.RELEVANCE_THRESHOLD}), motivating mean-centering in "
        "collaborative filtering and rating ≥ 4 as the relevance cutoff."
    )

with col2:
    st.subheader("Ratings per User")
    user_counts = ratings.groupby("user_id").size().reset_index(name="num_ratings")
    fig_u = px.histogram(
        user_counts,
        x="num_ratings",
        nbins=40,
        log_y=True,
        color_discrete_sequence=[CINEMA_PALETTE[0]],
        title="User Activity Distribution (Log Scale)",
        labels={"num_ratings": "Ratings per User"},
    )
    st.plotly_chart(style_fig(fig_u, height=360), use_container_width=True)
    st.caption(
        f"Median user has {int(user_counts['num_ratings'].median())} ratings, "
        f"while heavy raters reach {int(user_counts['num_ratings'].max())}. Heavy users are kept "
        "while shrinkage prevents small-overlap noise."
    )

st.divider()

# Row 2: Genre frequency & mean rating + Long-tail popularity
col3, col4 = st.columns(2)

genre_cols = [g for g in config.GENRES if g != "unknown" and g in items.columns]
merged = ratings.merge(items[["movie_id", "title", "release_year"] + genre_cols], on="movie_id", how="left")

with col3:
    st.subheader("Genre Popularity & Average Rating")
    genre_rows = []
    for g in genre_cols:
        sub = merged.loc[merged[g] == 1, "rating"]
        genre_rows.append(
            {
                "Genre": g,
                "Ratings": int(len(sub)),
                "Movies": int(items[g].sum()),
                "Avg Rating": float(sub.mean()) if len(sub) else np.nan,
            }
        )
    genre_df = pd.DataFrame(genre_rows).sort_values("Ratings", ascending=False)
    fig_g = px.bar(
        genre_df,
        x="Genre",
        y="Ratings",
        color="Avg Rating",
        color_continuous_scale=CINEMA_SCALE,
        hover_data=["Movies", "Avg Rating"],
        title="Total Ratings per Genre (Colored by Mean Rating)",
    )
    fig_g.update_layout(xaxis_tickangle=-40)
    st.plotly_chart(style_fig(fig_g, height=400), use_container_width=True)
    st.caption(
        "Drama and Comedy dominate volume, while smaller genres like Film-Noir "
        "and War achieve higher mean ratings."
    )

with col4:
    st.subheader("Movie Popularity Long-Tail & Quality")
    movie_stats = (
        ratings.groupby("movie_id")["rating"]
        .agg(count="count", mean="mean")
        .merge(items[["movie_id", "title"]], left_index=True, right_on="movie_id")
    )
    fig_p = px.scatter(
        movie_stats,
        x="count",
        y="mean",
        hover_name="title",
        log_x=True,
        opacity=0.65,
        color_discrete_sequence=[CINEMA_PALETTE[1]],
        title="Popularity vs. Mean Rating (Log Scale)",
        labels={"count": "Number of Ratings (log)", "mean": "Mean Rating"},
    )
    st.plotly_chart(style_fig(fig_p, height=400), use_container_width=True)
    st.caption(
        "Low-count movies produce extreme averages (1.0 or 5.0) from just 1–3 ratings, "
        "which is why Bayesian weighted rating and minimum-vote thresholds are required."
    )

st.divider()

# Row 3: Top-10 most rated vs best rated
st.subheader("Most-Rated vs. Highest-Rated Movies")
min_votes = st.slider("Minimum ratings for Highest-Rated table", min_value=5, max_value=150, value=50, step=5)

t1, t2 = st.columns(2)
with t1:
    st.markdown("**Top 10 Most-Rated Movies**")
    top_pop = movie_stats.sort_values("count", ascending=False).head(10)[["title", "count", "mean"]]
    top_pop.columns = ["Title", "Ratings", "Mean Rating"]
    st.dataframe(top_pop.style.format({"Mean Rating": "{:.2f}"}), use_container_width=True, hide_index=True)

with t2:
    st.markdown(f"**Top 10 Highest-Rated Movies (≥ {min_votes} ratings)**")
    top_qual = (
        movie_stats[movie_stats["count"] >= min_votes]
        .sort_values(["mean", "count"], ascending=[False, False])
        .head(10)[["title", "count", "mean"]]
    )
    top_qual.columns = ["Title", "Ratings", "Mean Rating"]
    st.dataframe(top_qual.style.format({"Mean Rating": "{:.2f}"}), use_container_width=True, hide_index=True)
