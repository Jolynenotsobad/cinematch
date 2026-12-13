"""What-If Analysis Simulator page (Bonus Task 2 — Role 3 + Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import safe_load_all  # noqa: E402
from src.app_helpers import (  # noqa: E402
    build_item_lookup,
    get_available_models,
    get_model_history_df,
    get_recommendations_for_profile,
    validate_k,
    validate_profile,
)

st.set_page_config(page_title="What-If Simulator | CineMatch", page_icon="🧪", layout="wide")

ratings, items, users, train, val, _, registry = safe_load_all()
available = get_available_models(registry)
item_lookup = build_item_lookup(items)

st.title("🧪 What-If Analysis Simulator")
st.caption(
    "Modify a user's ratings and observe how the real trained recommender updates its Top-K list."
)
st.warning(
    "**Important Caveat:** This simulator shows how the trained recommendation model responds to "
    "changed input ratings. **Model predictions do not establish causation** or guarantee what a real user would enjoy."
)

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

selected_entry = available[model_key]
model = selected_entry["model"]
fit_history_df, split_label = get_model_history_df(selected_entry, train, val)

with st.sidebar:
    base_uid = st.selectbox(
        f"Starting User Profile ({split_label})",
        options=sorted(fit_history_df["user_id"].unique().tolist())[:100],
    )

# Build original profile from the exact split the selected model saw
user_hist = fit_history_df.loc[fit_history_df["user_id"] == int(base_uid)].sort_values(
    "timestamp", ascending=False
)
orig_profile = dict(zip(user_hist["movie_id"].astype(int), user_hist["rating"].astype(float)))
id_to_title = item_lookup["title"].to_dict()

st.subheader(
    f"Step 1: Modify Ratings for User #{int(base_uid)} "
    f"({len(orig_profile)} ratings in `{split_label}`)"
)

col_mod1, col_mod2 = st.columns(2)
mod_profile = dict(orig_profile)

with col_mod1:
    st.markdown("**Adjust existing ratings**")
    editable_mids = list(orig_profile.keys())[:5]
    for mid in editable_mids:
        new_val = st.slider(
            f"{id_to_title.get(mid, f'Movie {mid}')}",
            min_value=1,
            max_value=5,
            value=int(round(orig_profile[mid])),
            key=f"whatif_edit_{mid}",
        )
        mod_profile[mid] = float(new_val)

with col_mod2:
    st.markdown("**Add new movie ratings**")
    unseen_mids = [m for m in items.sort_values("title")["movie_id"].tolist() if m not in orig_profile]
    add_mids = st.multiselect(
        "Add movies to profile",
        options=unseen_mids,
        default=[],
        format_func=lambda m: f"{id_to_title.get(m, m)} (ID {m})",
    )
    for mid in add_mids:
        mod_profile[mid] = float(
            st.slider(f"Rating for {id_to_title.get(mid, mid)}", 1, 5, 5, key=f"whatif_add_{mid}")
        )

cleaned_orig, _, err_o = validate_profile(orig_profile, items["movie_id"].unique(), model_key=model_key)
cleaned_mod, warns_m, err_m = validate_profile(mod_profile, items["movie_id"].unique(), model_key=model_key)

for w in warns_m:
    st.warning(w)
if err_o or err_m:
    st.error(" ".join(err_o + err_m))
    st.stop()

try:
    recs_orig = get_recommendations_for_profile(model, cleaned_orig, k=k, items_df=items)
    recs_mod = get_recommendations_for_profile(model, cleaned_mod, k=k, items_df=items)
except NotImplementedError as exc:
    st.warning(f"Selected model does not support profile simulation yet: {exc}")
    st.stop()
except Exception as exc:
    st.error("Could not run the What-If comparison.")
    st.caption(f"Technical detail: {exc}")
    st.stop()

set_orig = set(recs_orig["movie_id"])
set_mod = set(recs_mod["movie_id"])
union = set_orig | set_mod
jaccard = len(set_orig & set_mod) / len(union) if union else 1.0
new_entries = len(set_mod - set_orig)
dropped_entries = len(set_orig - set_mod)

m1, m2, m3 = st.columns(3)
m1.metric(f"Overlap (Jaccard@{k})", f"{jaccard:.2f}")
m2.metric("New Movies Entered", f"{new_entries}")
m3.metric("Movies Dropped", f"{dropped_entries}")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Original Top-K")
    st.dataframe(
        recs_orig[["title", "genres", "score"]].rename(columns={"title": "Movie", "genres": "Genres", "score": "Score"}),
        use_container_width=True,
        hide_index=True,
    )
with right:
    st.subheader("Modified Top-K")
    st.dataframe(
        recs_mod[["title", "genres", "score"]].rename(columns={"title": "Movie", "genres": "Genres", "score": "Score"}),
        use_container_width=True,
        hide_index=True,
    )


def _genre_counts(df: pd.DataFrame, label: str) -> pd.DataFrame:
    counts: dict[str, int] = {}
    for g_str in df["genres"]:
        for g in str(g_str).split(", "):
            if g and g != "Unknown":
                counts[g] = counts.get(g, 0) + 1
    return pd.DataFrame({"Genre": list(counts.keys()), "Count": list(counts.values()), "Scenario": label})


mix_df = pd.concat([_genre_counts(recs_orig, "Original"), _genre_counts(recs_mod, "Modified")], ignore_index=True)
if not mix_df.empty:
    fig = px.bar(
        mix_df,
        x="Genre",
        y="Count",
        color="Scenario",
        barmode="group",
        title="Genre Mix: Original vs. Modified Recommendations",
    )
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)
