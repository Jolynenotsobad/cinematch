"""CineMatch Streamlit app (Role 6 owns this file). Hello-world skeleton: deploy it on day 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

import streamlit as st  # noqa: E402

from src.data_utils import ensure_data, load_ratings  # noqa: E402

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


@st.cache_data(show_spinner="Loading MovieLens 100K ...")
def get_ratings():
    ensure_data()  # downloads the dataset on first run (it is never committed to Git)
    return load_ratings()


st.title("🎬 CineMatch")
st.caption("Movie recommendations and audience mining on MovieLens 100K")

try:
    ratings = get_ratings()
except Exception as exc:  # friendly message instead of a raw traceback
    st.error("Could not load the dataset. Check the internet connection and try again.")
    st.caption(f"Technical detail: {exc}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Ratings", f"{len(ratings):,}")
c2.metric("Users", f"{ratings['user_id'].nunique():,}")
c3.metric("Movies", f"{ratings['movie_id'].nunique():,}")

st.info(
    "Skeleton app. Planned pages: Overview & EDA, Recommend, Audience segments, "
    "Model comparison, What-If, Assistant, About."
)
