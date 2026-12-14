"""What-If Analysis Simulator page (Bonus Task 2 — Role 3 + Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import CINEMA_PALETTE, safe_load_all, style_fig  # noqa: E402
from src import config  # noqa: E402
from src.app_helpers import (  # noqa: E402
    build_item_lookup,
    get_available_models,
    get_model_history_df,
    validate_k,
    validate_profile,
)
from src.content_hybrid import HybridRecommender  # noqa: E402
from src.whatif import WHATIF_CAVEAT, run_whatif  # noqa: E402

st.set_page_config(page_title="What-If Simulator | CineMatch", page_icon=":material/tune:", layout="wide")

ratings, items, users, train, val, _, registry = safe_load_all()
available = get_available_models(registry)
item_lookup = build_item_lookup(items)
id_to_title = item_lookup["title"].to_dict()

st.title("What-If Analysis Simulator")
st.caption(
    "Modify ratings, genre preferences, or hybrid blend weight and observe how the trained "
    "recommender updates its Top-K list."
)
st.warning(f"**Important Caveat:** {WHATIF_CAVEAT}")

if not available:
    st.error("No models are available in the registry.")
    st.stop()

with st.sidebar:
    st.header("Simulator Controls")
    model_key = st.selectbox(
        "Model",
        options=list(available.keys()),
        format_func=lambda k: available[k]["spec"].display_name,
    )
    k_raw = st.slider("Top-K", min_value=5, max_value=20, value=10)
    k, _ = validate_k(k_raw)
    min_pop = st.slider("Minimum training ratings filter", min_value=0, max_value=150, value=0, step=10)

selected_entry = available[model_key]
model = selected_entry["model"]
fit_history_df, split_label = get_model_history_df(selected_entry, train, val)
item_counts = fit_history_df.groupby("movie_id").size().to_dict()

orig_alpha = None
mod_alpha = None
if isinstance(model, HybridRecommender):
    with st.sidebar:
        st.divider()
        st.subheader("Hybrid Blend (α)")
        orig_alpha = st.slider("Original α (CF weight)", 0.0, 1.0, float(model.alpha), 0.1)
        mod_alpha = st.slider("Modified α (CF weight)", 0.0, 1.0, float(model.alpha), 0.1)

with st.sidebar:
    st.divider()
    profile_source = st.radio("Starting profile", ["Existing MovieLens user", "Custom profile"])
    if profile_source == "Existing MovieLens user":
        base_uid = st.selectbox(
            f"User ID ({split_label})",
            options=sorted(fit_history_df["user_id"].unique().tolist())[:150],
        )

if profile_source == "Existing MovieLens user":
    user_hist = fit_history_df.loc[fit_history_df["user_id"] == int(base_uid)].sort_values(
        "timestamp", ascending=False
    )
    orig_profile = dict(zip(user_hist["movie_id"].astype(int), user_hist["rating"].astype(float)))
    st.subheader(
        f"Step 1: Modify Profile for User #{int(base_uid)} ({len(orig_profile)} ratings in `{split_label}`)"
    )
else:
    st.subheader("Step 1: Build Original Custom Profile")
    all_mids = items.sort_values("title")["movie_id"].tolist()
    picked_base = st.multiselect(
        "Choose movies for the original profile",
        options=all_mids,
        default=all_mids[:3] if len(all_mids) >= 3 else all_mids,
        format_func=lambda m: f"{id_to_title.get(m, m)} (ID {m})",
    )
    orig_profile = {}
    if picked_base:
        bcols = st.columns(min(3, len(picked_base)))
        for idx, mid in enumerate(picked_base):
            with bcols[idx % len(bcols)]:
                orig_profile[int(mid)] = float(
                    st.slider(f"Original: {id_to_title.get(mid, mid)}", 1, 5, 4, key=f"wi_orig_{mid}")
                )

mod_profile = dict(orig_profile)
col_edit, col_add, col_genre = st.columns(3)

with col_edit:
    st.markdown("**Change or remove existing ratings**")
    editable_mids = list(orig_profile.keys())[:6]
    remove_mids = st.multiselect(
        "Remove movies from modified profile",
        options=list(orig_profile.keys()),
        default=[],
        format_func=lambda m: f"{id_to_title.get(m, m)} ({orig_profile[m]:.0f}★)",
    )
    for m in remove_mids:
        mod_profile.pop(m, None)
    for mid in editable_mids:
        if mid in remove_mids:
            continue
        mod_profile[mid] = float(
            st.slider(
                f"{id_to_title.get(mid, f'Movie {mid}')}",
                min_value=1,
                max_value=5,
                value=int(round(orig_profile[mid])),
                key=f"wi_edit_{mid}",
            )
        )

with col_add:
    st.markdown("**Add new movie ratings**")
    unseen_mids = [m for m in items.sort_values("title")["movie_id"].tolist() if m not in orig_profile]
    add_mids = st.multiselect(
        "Add movies to modified profile",
        options=unseen_mids,
        default=[],
        format_func=lambda m: f"{id_to_title.get(m, m)} (ID {m})",
    )
    for mid in add_mids:
        mod_profile[int(mid)] = float(
            st.slider(f"Rating: {id_to_title.get(mid, mid)}", 1, 5, 5, key=f"wi_add_{mid}")
        )

with col_genre:
    st.markdown("**Genre preference sliders (modified run)**")
    genre_choices = [g for g in config.GENRES if g != "unknown"]
    boost_genres = st.multiselect("Pick genres to boost/penalize", options=genre_choices, default=[])
    genre_prefs: dict[str, float] = {}
    for g in boost_genres:
        genre_prefs[g] = float(
            st.slider(f"{g} boost", min_value=-1.0, max_value=1.0, value=0.3, step=0.1, key=f"wi_g_{g}")
        )

cleaned_orig, _, err_o = validate_profile(orig_profile, items["movie_id"].unique(), model_key=model_key)
cleaned_mod, warns_m, err_m = validate_profile(mod_profile, items["movie_id"].unique(), model_key=model_key)

for w in warns_m:
    st.warning(w)
if err_o or err_m:
    st.error(" ".join(err_o + err_m))
    st.stop()

try:
    result = run_whatif(
        model=model,
        original_profile=cleaned_orig,
        modified_profile=cleaned_mod,
        items_df=items,
        k=k,
        min_popularity=min_pop,
        item_counts=item_counts,
        genre_prefs=genre_prefs if genre_prefs else None,
        orig_hybrid_alpha=orig_alpha,
        mod_hybrid_alpha=mod_alpha,
    )
except NotImplementedError as exc:
    st.warning(f"Selected model does not support profile simulation yet: {exc}")
    st.stop()
except Exception as exc:
    st.error("Could not run the What-If comparison.")
    st.caption(f"Technical detail: {exc}")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Overlap (Jaccard@{k})", f"{result.jaccard_at_k:.2f}")
m2.metric("New Movies Entered", f"{result.n_new}")
m3.metric("Movies Dropped", f"{result.n_dropped}")
m4.metric("Runtime", f"{result.elapsed_seconds * 1000:.0f} ms")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Original Top-K")
    st.dataframe(
        result.original_recs[["rank", "title", "genres", "score"]].rename(
            columns={"rank": "Rank", "title": "Movie", "genres": "Genres", "score": "Score"}
        ),
        use_container_width=True,
        hide_index=True,
    )
with right:
    st.subheader("Modified Top-K")
    st.dataframe(
        result.modified_recs[["rank", "title", "genres", "score"]].rename(
            columns={"rank": "Rank", "title": "Movie", "genres": "Genres", "score": "Score"}
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Rank & Score Changes")
comp_disp = result.comparison.copy()
comp_disp["orig_score"] = comp_disp["orig_score"].round(4)
comp_disp["mod_score"] = comp_disp["mod_score"].round(4)
comp_disp["score_delta"] = comp_disp["score_delta"].round(4)
st.dataframe(
    comp_disp[["title", "status", "orig_rank", "mod_rank", "rank_delta", "orig_score", "mod_score", "score_delta"]],
    use_container_width=True,
    hide_index=True,
)

c_chart1, c_chart2 = st.columns(2)

# Slope chart for retained items
with c_chart1:
    retained = result.comparison[result.comparison["status"].isin(["moved_up", "moved_down", "unchanged"])]
    if not retained.empty:
        fig_slope = go.Figure()
        for row in retained.itertuples(index=False):
            color = "#2e7d32" if row.status == "moved_up" else ("#c62828" if row.status == "moved_down" else "#757575")
            fig_slope.add_trace(
                go.Scatter(
                    x=["Original", "Modified"],
                    y=[row.orig_rank, row.mod_rank],
                    mode="lines+markers+text",
                    name=row.title,
                    text=[f"#{int(row.orig_rank)}", f"#{int(row.mod_rank)} {row.title[:22]}"],
                    textposition=["middle left", "middle right"],
                    line={"color": color, "width": 2},
                    showlegend=False,
                )
            )
        fig_slope.update_yaxes(autorange="reversed", dtick=1, title="Rank (1 = Top)")
        fig_slope.update_layout(title="Rank Movement Slope Chart (Retained Movies)")
        st.plotly_chart(style_fig(fig_slope, height=380), use_container_width=True)
    else:
        st.info("No overlapping movies between Original and Modified Top-K (complete list turnover).")

# Score delta bar chart for retained items
with c_chart2:
    if not retained.empty:
        fig_delta = px.bar(
            retained.sort_values("score_delta"),
            x="score_delta",
            y="title",
            orientation="h",
            color="status",
            color_discrete_map={"moved_up": "#10B981", "moved_down": "#E11D48", "unchanged": "#6B7280"},
            title="Score Deltas (Modified − Original)",
            labels={"score_delta": "Score Delta", "title": ""},
        )
        st.plotly_chart(style_fig(fig_delta, height=380), use_container_width=True)

# Genre mix before vs after
if not result.genre_mix.empty:
    mix_long = pd.melt(
        result.genre_mix,
        id_vars=["genre"],
        value_vars=["original_count", "modified_count"],
        var_name="Scenario",
        value_name="Count",
    )
    mix_long["Scenario"] = mix_long["Scenario"].map(
        {"original_count": "Original", "modified_count": "Modified"}
    )
    fig_mix = px.bar(
        mix_long,
        x="genre",
        y="Count",
        color="Scenario",
        color_discrete_map={"Original": CINEMA_PALETTE[2], "Modified": CINEMA_PALETTE[0]},
        barmode="group",
        title="Genre Mix: Original vs. Modified Top-K",
    )
    st.plotly_chart(style_fig(fig_mix, height=360), use_container_width=True)

st.caption(f"Reminder: {result.caveat}")
