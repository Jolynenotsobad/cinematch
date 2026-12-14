"""Smart Data Mining Assistant page (Bonus Task 1 — Role 1 + Role 6)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if sys.path[:1] != [str(ROOT)]:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app._shared import safe_load_all  # noqa: E402
from src import config, llm_client  # noqa: E402
from src.app_helpers import format_assistant_mode, validate_chat_input  # noqa: E402
from src.assistant import AssistantTools  # noqa: E402

st.set_page_config(page_title="Smart Assistant | CineMatch", page_icon="🤖", layout="wide")

ratings, items, users, train, val, test, registry = safe_load_all()


@st.cache_resource(show_spinner="Initializing Assistant Tools ...")
def get_assistant_tools() -> AssistantTools:
    """Build Role 1's grounded tool layer once per server process."""
    return AssistantTools(ratings, items, users, results_dir=config.RESULTS, recommender=registry.get("hybrid", {}).get("model"))


tools = get_assistant_tools()

st.title("🤖 Smart Data Mining Assistant")
st.caption(
    "Ask natural-language questions grounded strictly in real CineMatch data, "
    "segments, and evaluation outputs — verified so no invented, swapped, or rounded numbers can appear."
)

if "assistant_history" not in st.session_state:
    st.session_state.assistant_history = []
if "assistant_calls" not in st.session_state:
    st.session_state.assistant_calls = 0


def _answer_question(question: str) -> tuple[str, dict]:
    """Call Role 1's unified ask_assistant() (Gemini + numeric/entity guards + keyword fallback)."""
    key, model_name = llm_client.api_settings()
    ans = llm_client.ask_assistant(question, tools)
    from_gemini = bool(getattr(ans, "from_gemini", False))
    mode = format_assistant_mode(from_gemini, key, model_name)
    return ans.text, {
        "tool": ans.tool,
        "arguments": ans.arguments,
        "mode": mode,
        "from_gemini": from_gemini,
        "complete": ans.evidence.get("complete", True) if isinstance(ans.evidence, dict) else True,
        "result": ans.evidence,
    }


st.markdown("**Try a sample question:**")
b1, b2, b3, b4 = st.columns(4)
sample_q = None
if b1.button("Most common genre?"):
    sample_q = "What is the most common genre?"
if b2.button("Highest-rated genre?"):
    sample_q = "Which genre has the highest average rating?"
if b3.button("Dataset sparsity?"):
    sample_q = "How sparse is the matrix?"
if b4.button("Best model on NDCG@10?"):
    sample_q = "Which model has the highest NDCG@10?"

b5, b6, b7 = st.columns(3)
if b5.button("Best model on RMSE?"):
    sample_q = "Which model has the best RMSE?"
if b6.button("Hybrid vs Most-Rated significant?"):
    sample_q = "Is the hybrid model significantly better than the most rated baseline?"
if b7.button("Recommend movies like Star Wars"):
    sample_q = "Recommend movies like Star Wars"

for item in st.session_state.assistant_history:
    with st.chat_message("user"):
        st.markdown(item["q"])
    with st.chat_message("assistant"):
        st.markdown(item["a"])
        with st.expander("View grounded tool evidence"):
            st.json(item["evidence"])

user_input = st.chat_input("Ask about ratings, genres, movies, user clusters, or model metrics ...")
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
