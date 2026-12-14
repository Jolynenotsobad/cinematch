"""Interactive Movie Recommendations page (Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import CINEMA_SCALE, safe_load_all, style_fig  # noqa: E402
from src import config  # noqa: E402
from src.app_helpers import (  # noqa: E402
    build_item_lookup,
    get_available_models,
    get_cold_start_genre_recommendations,
    get_model_history_df,
    get_recommendations_for_profile,
    get_recommendations_for_user,
    validate_genres,
    validate_k,
    validate_profile,
    validate_user_id,
)

st.set_page_config(page_title="Recommend | CineMatch", page_icon=":material/recommend:", layout="wide")

ratings, items, users, train, val, test, registry = safe_load_all()
available = get_available_models(registry)
item_lookup = build_item_lookup(items)

st.title("Movie Recommendations")
st.caption(
    "Top-K recommendations for an existing MovieLens user, "
    "a custom rated-movie profile, or cold-start genre preferences."
)

if not available:
    st.error("No trained recommender models are available. Run `python -m src.train_all` first.")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Recommendation Settings")
    mode = st.radio(
        "Entry Mode",
        options=["Existing User ID", "Build Custom Profile", "Cold-Start (Favorite Genres)"],
    )
    model_keys = list(available.keys())
    default_idx = 0
    for pref in ("hybrid", "most_rated", "popularity"):
        if pref in model_keys:
            default_idx = model_keys.index(pref)
            break
    selected_model_key = st.selectbox(
        "Recommender Model",
        options=model_keys,
        index=default_idx,
        format_func=lambda k: available[k]["spec"].display_name,
    )
    k_raw = st.slider("Number of recommendations (K)", min_value=5, max_value=25, value=10, step=1)
    k, k_warn = validate_k(k_raw)
    if k_warn:
        st.warning(k_warn)

    selected_entry = available[selected_model_key]
    selected_model = selected_entry["model"]
    fit_history_df, split_label = get_model_history_df(selected_entry, train, val)
    st.caption(f"{selected_entry['spec'].description} (Fitted on **{split_label}**)")


def _render_results(recs_df, heading: str):
    if recs_df is None or recs_df.empty:
        st.warning("No recommendations were returned for this selection. Try broadening your input.")
        return

    st.subheader(heading)
    display = recs_df.copy()
    display.insert(0, "Rank", range(1, len(display) + 1))
    display["Score"] = display["score"].round(3)
    score_min = float(min(0.0, display["Score"].min()))
    score_max = float(max(display["Score"].max(), score_min + 1e-6))
    st.dataframe(
        display[["Rank", "title", "release_year", "genres", "Score", "explanation"]].rename(
            columns={
                "title": "Movie",
                "release_year": "Year",
                "genres": "Genres",
                "explanation": "Why Recommended",
            }
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn(width="small", format="%d"),
            "Year": st.column_config.NumberColumn(width="small", format="%d"),
            "Score": st.column_config.ProgressColumn(
                min_value=score_min,
                max_value=score_max,
                format="%.3f",
            ),
        },
    )

    fig = px.bar(
        display.iloc[::-1],
        x="Score",
        y="title",
        orientation="h",
        color="Score",
        color_continuous_scale=CINEMA_SCALE,
        hover_data=["genres"],
        title="Recommendation Scores",
    )
    fig.update_layout(coloraxis_showscale=False, yaxis_title="")
    st.plotly_chart(style_fig(fig, height=max(320, 32 * len(display))), use_container_width=True)
    st.caption("Scores are model estimates based on historical MovieLens 100K ratings.")


# Mode 1: Existing User ID — history panel, model fit split, and exclusion rule use `fit_history_df`
if mode == "Existing User ID":
    valid_uids = sorted(fit_history_df["user_id"].unique().tolist())
    col_in, col_info = st.columns([1, 2])
    with col_in:
        uid = st.number_input(
            f"Enter User ID ({min(valid_uids)} – {max(valid_uids)})",
            min_value=int(min(valid_uids)),
            max_value=int(max(valid_uids)),
            value=int(valid_uids[0]),
            step=1,
        )
        exclude_seen = st.checkbox(f"Exclude movies already rated in {split_label}", value=True)
        run_btn = st.button("Get Recommendations", type="primary")

    ok, err = validate_user_id(uid, valid_uids)
    if not ok:
        st.error(err)
        st.stop()

    user_hist = (
        fit_history_df.loc[fit_history_df["user_id"] == int(uid)]
        .merge(items[["movie_id", "title"]], on="movie_id", how="left")
        .sort_values(["rating", "timestamp"], ascending=[False, False])
    )
    with col_info:
        u_row = users.loc[users["user_id"] == int(uid)]
        if not u_row.empty:
            r0 = u_row.iloc[0]
            st.markdown(
                f"**User #{int(uid)}** · Age `{r0['age']}` · Gender `{r0['gender']}` · "
                f"Occupation `{r0['occupation']}` · **{len(user_hist)}** ratings in `{split_label}` "
                f"(mean `{user_hist['rating'].mean():.2f}`)"
            )
        with st.expander(f"View user's highest-rated movies in {split_label} history"):
            st.dataframe(
                user_hist[["title", "rating"]].head(15).rename(columns={"title": "Movie", "rating": "Rating"}),
                use_container_width=True,
                hide_index=True,
            )

    if run_btn or True:
        try:
            recs = get_recommendations_for_user(
                selected_model, int(uid), k=k, items_df=items, exclude_seen=exclude_seen
            )
            _render_results(recs, f"Top-{k} Recommendations for User #{int(uid)} ({selected_entry['spec'].display_name})")
        except Exception as exc:
            st.error("Could not generate recommendations for this user.")
            st.caption(f"Technical detail: {exc}")

# Mode 2: Build Custom Profile
elif mode == "Build Custom Profile":
    st.markdown("Search and pick movies you have seen, then rate them from **1 to 5**.")
    movie_options = items.sort_values("title")["movie_id"].tolist()
    id_to_title = item_lookup["title"].to_dict()

    selected_mids = st.multiselect(
        "Select movies to rate",
        options=movie_options,
        default=movie_options[:3] if len(movie_options) >= 3 else movie_options,
        format_func=lambda mid: f"{id_to_title.get(mid, mid)} (ID {mid})",
    )

    raw_profile: dict[int, float] = {}
    if selected_mids:
        cols = st.columns(min(3, len(selected_mids)))
        for idx, mid in enumerate(selected_mids):
            with cols[idx % len(cols)]:
                raw_profile[mid] = st.slider(
                    f"{id_to_title.get(mid, mid)}",
                    min_value=1,
                    max_value=5,
                    value=4,
                    key=f"profile_rate_{mid}",
                )

    cleaned, warns, errs = validate_profile(
        raw_profile,
        valid_movie_ids=items["movie_id"].unique(),
        model_key=selected_model_key,
    )
    for w in warns:
        st.warning(w)
    for e in errs:
        st.error(e)

    if cleaned and st.button("Recommend for My Profile", type="primary"):
        try:
            recs = get_recommendations_for_profile(selected_model, cleaned, k=k, items_df=items)
            _render_results(recs, f"Top-{k} Recommendations for Your Custom Profile ({selected_entry['spec'].display_name})")
        except NotImplementedError as exc:
            st.warning(f"This model does not yet support custom profiles: {exc}")
        except Exception as exc:
            st.error("Could not compute recommendations for this profile.")
            st.caption(f"Technical detail: {exc}")

# Mode 3: Cold-Start (Favorite Genres) — supports ClusterColdStart or Bayesian Genre Baseline
else:
    st.markdown(
        "Brand-new user with no rating history? Choose your favorite genres to receive "
        "cold-start recommendations."
    )
    genre_choices = [g for g in config.GENRES if g != "unknown"]
    picked_genres = st.multiselect("Favorite Genres", options=genre_choices, default=["Sci-Fi", "Action"])
    cluster_entry = available.get("cluster_cold_start")
    cold_strategy = "Bayesian Genre Popularity"
    if cluster_entry is not None:
        cold_strategy = st.radio(
            "Cold-start strategy",
            options=["Audience Segment (ClusterColdStart)", "Bayesian Genre Popularity"],
            horizontal=True,
        )

    valid_g, g_err = validate_genres(picked_genres)
    if g_err:
        st.warning(g_err)
    elif cold_strategy == "Audience Segment (ClusterColdStart)" and cluster_entry is not None:
        c_model = cluster_entry["model"]
        cid = c_model.assign({"genres": valid_g})
        seg_name = c_model.names_[cid]
        st.info(f"Matched Audience Segment: **Cluster {cid} — {seg_name}**")
        recs = get_recommendations_for_profile(c_model, {"genres": valid_g}, k=k, items_df=items)
        _render_results(recs, f"Top-{k} Segment Cold-Start Recommendations ({seg_name})")
    else:
        train_val_df = pd.concat([train, val], ignore_index=True)
        recs = get_cold_start_genre_recommendations(valid_g, items_df=items, ratings_df=train_val_df, k=k)
        _render_results(recs, f"Top-{k} Cold-Start Recommendations for {', '.join(valid_g)}")
