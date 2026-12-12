# Deployment & System Integration (Role 6)

**Author:** Youssef Gamal (`24100675`) — Deployment & Integration Lead

## 1. Architecture & Technology Stack
CineMatch is deployed as a multipage **Streamlit** web application (`app/app.py` and `app/pages/`) hosted on **Streamlit Community Cloud** with **Python 3.11** and pinned dependencies (`requirements.txt`). All core recommendation, clustering, evaluation, and validation logic lives in `src/`, ensuring a clean separation between UI rendering and data-mining computation.

## 2. Train–Inference Parity
To prevent training–serving skew:
- Both Jupyter notebooks and the Streamlit app import the exact same `BaseRecommender` subclasses (`src/recommenders.py`), split logic (`src/data_utils.py`), and metadata/formatting helpers (`src/app_helpers.py`).
- All models expose original MovieLens IDs outside their classes, keeping internal matrix index mappings encapsulated.
- Automated consistency tests (`tests/test_consistency.py`) assert that app-level inference helpers return the exact same movie ordering and predicted scores as calling the trained model directly in notebooks.

## 3. Caching, Memory & Reliability
- **Dataset loading:** MovieLens 100K is never committed to Git (respecting GroupLens licensing). `src.data_utils.ensure_data()` downloads `ml-100k.zip` once at startup and caches parsed DataFrames using `@st.cache_data`.
- **Model loading:** Precomputed `float32` artifacts (< 20 MB each) are loaded once per server process via `@st.cache_resource` through `MODEL_REGISTRY` (`src/app_helpers.py`).
- **Graceful degradation:** Missing or unreadable artifacts never crash the app; unavailable models are clearly flagged in the registry, and a live `PopularityRecommender` baseline remains available as a fallback.

## 4. Input Validation & Error Handling
Shared validation functions in `src/app_helpers.py` (tested in `tests/test_app_helpers.py`) guard every user-facing entry point:
- User ID bounds and existence checks (`validate_user_id`).
- Rating range validation in `[1, 5]` and unknown-movie filtering (`validate_rating`, `validate_profile`).
- Collaborative-filtering minimum-history warnings for sparse custom profiles.
- Top-K bounds coercion (`validate_k`) and genre-list validation (`validate_genres`).
- Smart Assistant input length and per-session rate limiting (`validate_chat_input`).
- All UI errors surface as friendly `st.error` / `st.warning` messages with zero raw Python tracebacks.

## 5. Continuous Integration & Deployment Workflow
- GitHub Actions (`.github/workflows/ci.yml`) runs `pytest -q` on Python 3.11 against a lightweight synthetic fixture (`tests/conftest.py`) on every push and Pull Request.
- Branch protection on `main` enforces peer review and green CI before merging, after which Streamlit Community Cloud redeploys automatically.
