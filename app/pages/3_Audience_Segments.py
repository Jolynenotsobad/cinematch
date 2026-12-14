"""Audience Segments (User Clustering) page (Role 4 + Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import safe_load_all, style_fig  # noqa: E402
from src import config  # noqa: E402
from src.app_helpers import enrich_recommendations, load_csv_artifact, validate_profile  # noqa: E402
from src.clustering import GENRES, genre_profile, liked_genres, segment_movies  # noqa: E402

COLORS = ["#38BDF8", "#E11D48", "#10B981", "#F59E0B"]  # one fixed color per segment
MAX_MOVIES = 10
POPULAR = 300  # movies offered for rating, so that most people know some of them

st.set_page_config(page_title="Audience Segments | CineMatch", page_icon=":material/groups:", layout="wide")

_, items, _, train, _, _, registry = safe_load_all()

st.title("Audience Segments")

profiles, _ = load_csv_artifact(config.RESULTS / "cluster_profiles.csv")
user_clusters, _ = load_csv_artifact(config.RESULTS / "user_clusters.csv")
model = registry.get("cluster_cold_start", {}).get("model")

if profiles is None or model is None:
    st.info("The segments are not available. Run `python -m src.clustering` to create them.")
    st.stop()

names = profiles.set_index("cluster")["name"].to_dict()
color_of = {name: COLORS[i % len(COLORS)] for i, name in enumerate(names.values())}
titles = items.set_index("movie_id")["title"]
st.caption(f"{len(names)} groups of users with similar taste, found by K-Means in the train ratings.")

tab_segments, tab_compare, tab_you = st.tabs(["The segments", "Compare them", "Find your segment"])

with tab_segments:
    total = int(profiles["size"].sum())
    for start in range(0, len(profiles), 2):
        for column, row in zip(st.columns(2), profiles.iloc[start : start + 2].itertuples()):
            with column, st.container(border=True):
                users_in = int(row.size)
                st.subheader(row.name)
                a, b, c = st.columns(3)
                a.metric(f"Users ({users_in / total:.0%})", users_in)
                b.metric("Average rating", f"{row.mean_rating:.2f}")
                c.metric("Ratings per user", row.median_ratings)
                st.markdown(f"**Watches more than average:** {row.top_genres}")
                st.markdown(f"**Best rated here:** {'; '.join(titles[m] for m in segment_movies(model, row.cluster, 3))}")
                st.caption(f"Median age {row.median_age}, {row.percent_women}% women, most common occupation: {row.top_occupation}")
    st.caption(
        "x2.0 means that the genre takes twice the share it has for the average user. Age, gender and occupation "
        "were not used to build the segments. The segments overlap, so a name describes a tendency and not a fixed type of person."
    )

with tab_compare:
    chosen = st.selectbox("Segment", list(names.values()))
    cluster = next(c for c, name in names.items() if name == chosen)
    share = genre_profile(model, cluster)
    fig = px.bar(
        share, x="ratio", y="genre", orientation="h", text=share["ratio"].map("x{:.1f}".format),
        labels={"ratio": "Share compared with the average user (1 = average)", "genre": ""},
        hover_data={"ratio": ":.2f", "in_segment": ":.1%", "all_users": ":.1%", "genre": False},
        title=f"What {chosen} watch more and less",
    )
    fig.update_traces(marker_color=color_of[chosen], textposition="outside", cliponaxis=False)
    fig.add_vline(x=1, line_color="#9CA3AF", line_width=1, line_dash="dot")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(style_fig(fig, height=470), use_container_width=True)

    if user_clusters is not None and {"pc1", "pc2", "cluster_name"} <= set(user_clusters.columns):
        fig = px.scatter(
            user_clusters, x="pc1", y="pc2", color="cluster_name", color_discrete_map=color_of,
            category_orders={"cluster_name": list(names.values())},
            hover_data=["user_id", "mean_rating", "rating_count"], opacity=0.75,
            labels={"cluster_name": "Segment", "pc1": "Component 1", "pc2": "Component 2"},
            title="Every user on two principal components",
        )
        fig.update_traces(marker_size=6)
        fig.update_layout(legend={"orientation": "h", "y": -0.18})
        st.plotly_chart(style_fig(fig, height=470), use_container_width=True)
        st.caption(f"Each dot is one user. The two components show {model.pca_.explained_variance_ratio_.sum():.0%} of the differences, so part of what separates the segments is not visible here.")

with tab_you:
    how = st.radio("How do you want to start?", ["Rate movies", "Pick genres"], horizontal=True)
    profile: dict = {}
    if how == "Rate movies":
        popular = train["movie_id"].value_counts().head(POPULAR).index.tolist()
        picked = st.multiselect(
            f"Movies you have seen (up to {MAX_MOVIES})", popular, max_selections=MAX_MOVIES,
            format_func=lambda m: titles.get(m, str(m)), placeholder="Type a title",
        )
        columns = st.columns(2)
        raw = {m: columns[i % 2].slider(titles[m], 1, 5, 4, key=f"segment_rating_{m}") for i, m in enumerate(picked)}
        if raw:
            profile, _, errors = validate_profile(raw, valid_movie_ids=items["movie_id"].unique(), model_key="cluster_cold_start")
            for error in errors:
                st.error(error)
            if profile and max(profile.values()) < 3:
                st.warning("None of these movies got 3 stars or more, so we do not know yet what you like. Add a movie that you enjoyed.")
                profile = {}
        else:
            st.info("Choose at least one movie. Three or more give a better match.")
    else:
        genres = st.multiselect("Genres you like", GENRES, default=["Sci-Fi"])
        if genres:
            profile = {"genres": genres}
        else:
            st.info("Choose at least one genre.")

    if profile:
        cluster = model.assign(profile)
        st.success(f"Your segment: **{names[cluster]}**")
        if "genres" not in profile:
            st.write(f"Your ratings point to **{', '.join(liked_genres(model, profile))}**. Movies with more stars count more.")
        picks = enrich_recommendations(
            model.recommend_for_profile(profile, k=10), items_df=items, model_name=model.name,
            context_note=f"Highly rated by {names[cluster]}",
        )
        picks.insert(0, "Rank", range(1, len(picks) + 1))
        picks["score"] = picks["score"].round(2)
        st.dataframe(
            picks[["Rank", "title", "release_year", "genres", "score"]].rename(
                columns={"title": "Movie", "release_year": "Year", "genres": "Genres", "score": "Score in the segment"}
            ),
            use_container_width=True, hide_index=True, column_config={"Year": st.column_config.NumberColumn(format="%d")},
        )
        st.caption(
            "These are the best rated movies of the segment, pulled towards the average when a movie has few ratings there. "
            "In our tests this list was more varied than the most rated movies, but not more accurate."
        )
