"""About CineMatch: dataset, methodology, limitations, and team roster (Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app._shared import apply_app_style  # noqa: E402

st.set_page_config(page_title="About | CineMatch", page_icon=":material/info:", layout="wide")
apply_app_style()

st.title("About CineMatch")

st.markdown(
    """
**CineMatch** is an end-to-end data mining application developed for **AIE323 Data Mining**
at **Alamein International University** (Project 5: *Movie Recommendation & Audience Mining*).

### Dataset & Citation
- **Dataset:** [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) (GroupLens Research) — 100,000 explicit ratings (1–5) from 943 users on 1,682 movies.
- **Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5(4), Article 19.

### Experimental Protocol
- **Split:** Leak-free per-user chronological **70% train / 10% validation / 20% test** (fixed seed `42`).
- **Metrics:** RMSE & MAE (rating prediction); Precision@K, Recall@K, HitRate@K, NDCG@K, MAP@K with relevance threshold `rating ≥ 4` and headline `K = 10`; Coverage, Diversity, and Novelty.
- **Train/Inference Parity:** Both notebooks and this Streamlit app import the same `src/` classes and preprocessing helpers.

### Disclaimer & Limitations
- Recommendations and segment assignments are **statistical model estimates** trained on 1997–1998 explicit ratings; they do not represent causal relationships or guaranteed personal preferences.
- Explicit ratings suffer from selection and popularity bias, and movie metadata is limited to 19 coarse genres and release dates.
    """
)

st.subheader("Team Members & Roles")
team_df = pd.DataFrame(
    [
        {"Role": "Role 1", "Member": "Abdelrahman Mohamed", "Student ID": "24100577", "Responsibility": "Data & EDA Lead (+ Smart Assistant)", "GitHub": "@abdelrahman77mohammad-ops"},
        {"Role": "Role 2", "Member": "Ziad Khaled", "Student ID": "24100553", "Responsibility": "Collaborative Filtering Lead", "GitHub": "@xZiadBozu"},
        {"Role": "Role 3", "Member": "Abdelrahman Bassem", "Student ID": "24100574", "Responsibility": "Content-Based, Features & What-If Lead", "GitHub": "@Jolynenotsobad"},
        {"Role": "Role 4", "Member": "Youssef Elserafy", "Student ID": "24100476", "Responsibility": "Audience Mining Lead", "GitHub": "@elserafyyousef4-tech"},
        {"Role": "Role 5", "Member": "Eslam Safwat", "Student ID": "24100503", "Responsibility": "Evaluation & Reflection Lead", "GitHub": "@es-lam-ai"},
        {"Role": "Role 6", "Member": "Youssef Gamal", "Student ID": "24100675", "Responsibility": "Deployment & Integration Lead", "GitHub": "@tarnished693-max"},
    ]
)
st.dataframe(team_df, use_container_width=True, hide_index=True)
