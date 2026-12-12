"""Smart Data Mining Assistant page (Bonus Task 1 — Role 1 + Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app._shared import safe_load_all  # noqa: E402
from src import config  # noqa: E402
from src.app_helpers import load_csv_artifact, validate_chat_input  # noqa: E402

st.set_page_config(page_title="Smart Assistant | CineMatch", page_icon="🤖", layout="wide")

ratings, items, users, train, val, test, registry = safe_load_all()

st.title("🤖 Smart Data Mining Assistant")
st.caption(
    "Ask natural-language questions grounded strictly in real CineMatch data, "
    "segments, and evaluation outputs — never invented numbers."
)

if "assistant_history" not in st.session_state:
    st.session_state.assistant_history = []
if "assistant_calls" not in st.session_state:
    st.session_state.assistant_calls = 0


def _local_grounded_fallback(question: str) -> tuple[str, dict]:
    """Deterministic real-data fallback until Role 1's src/assistant.py & src/llm_client.py land."""
    q = question.lower()
    if "genre" in q:
        genre_cols = [g for g in config.GENRES if g != "unknown" and g in items.columns]
        counts = {g: int(items[g].sum()) for g in genre_cols}
        top_g = max(counts, key=counts.get)
        return (
            f"The most common genre in MovieLens 100K is **{top_g}** with **{counts[top_g]:,}** movies.",
            {"tool": "dataset_genre_counts", "top_genre": top_g, "movie_count": counts[top_g]},
        )
    if "sparsity" in q or "size" in q or "how many" in q or "dataset" in q:
        n_u = int(ratings["user_id"].nunique())
        n_m = int(ratings["movie_id"].nunique())
        sp = (1.0 - len(ratings) / (n_u * n_m)) * 100.0
        return (
            f"MovieLens 100K contains **{len(ratings):,}** ratings from **{n_u:,}** users across "
            f"**{n_m:,}** movies (matrix sparsity: **{sp:.2f}%**). Split sizes: "
            f"**{len(train):,}** train / **{len(val):,}** val / **{len(test):,}** test.",
            {"tool": "dataset_stats", "ratings": len(ratings), "users": n_u, "movies": n_m, "sparsity_pct": round(sp, 2)},
        )
    if "model" in q or "ndcg" in q or "rmse" in q or "best" in q:
        comp_df, err = load_csv_artifact(config.RESULTS / "model_comparison.csv")
        if comp_df is None:
            return (
                "Final model comparison metrics are not available yet (`results/model_comparison.csv` has not been generated).",
                {"tool": "model_metrics", "status": "not_available"},
            )
        return (
            f"Loaded evaluation metrics for **{len(comp_df)}** models from `results/model_comparison.csv`.",
            {"tool": "model_metrics", "rows": comp_df.to_dict(orient="records")},
        )
    return (
        "I don't have that information in the currently loaded project artifacts. "
        "Try asking about dataset size, sparsity, most common genres, or model comparison metrics.",
        {"tool": "none", "status": "out_of_scope"},
    )


def _answer_question(question: str) -> tuple[str, dict]:
    """Use Role 1's LLM/tool assistant when implemented, else fall back cleanly."""
    try:
        from src import llm_client  # noqa: E402

        if hasattr(llm_client, "ask_assistant"):
            return llm_client.ask_assistant(question)
    except Exception:
        pass
    return _local_grounded_fallback(question)


# Sample prompt buttons
st.markdown("**Try a sample question:**")
b1, b2, b3 = st.columns(3)
sample_q = None
if b1.button("What is the most common genre?"):
    sample_q = "What is the most common genre?"
if b2.button("What is the dataset size and sparsity?"):
    sample_q = "What is the dataset size and sparsity?"
if b3.button("Which model has the best NDCG@10?"):
    sample_q = "Which model has the best NDCG@10?"

# Render chat history
for item in st.session_state.assistant_history:
    with st.chat_message("user"):
        st.markdown(item["q"])
    with st.chat_message("assistant"):
        st.markdown(item["a"])
        with st.expander("View grounded tool evidence"):
            st.json(item["evidence"])

user_input = st.chat_input("Ask about ratings, genres, user clusters, or model metrics ...")
query = sample_q or user_input

if query:
    ok, msg = validate_chat_input(query, calls_used=st.session_state.assistant_calls)
    if not ok:
        st.warning(msg)
    else:
        st.session_state.assistant_calls += 1
        answer, evidence = _answer_question(query)
        st.session_state.assistant_history.append({"q": query, "a": answer, "evidence": evidence})
        st.rerun()
