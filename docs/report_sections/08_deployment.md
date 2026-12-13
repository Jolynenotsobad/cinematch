# 8. Deployment & System Integration (Role 6)

## 8.1 Architecture & Technology Stack
CineMatch is deployed as a multipage **Streamlit** web application (`app/app.py` and `app/pages/`) hosted on **Streamlit Community Cloud** with **Python 3.11** and pinned dependencies (`requirements.txt`). All core recommendation, clustering, evaluation, and validation logic lives in `src/`, ensuring a clean separation between UI rendering and data-mining computation.

## 8.2 Split Agreement & Train–Inference Parity
To eliminate training–serving skew across notebooks, saved artifacts, and the UI:
- **Verified artifact envelopes (`save_model_artifact`):** Every saved `.joblib` model stores a metadata envelope (`schema_version`, `class_path`, `fit_split`, SHA-256 `split_hash`, `n_ratings`, `seed`, and `relevance_threshold`). At startup, `load_model_registry()` verifies the artifact's `split_hash` and `config` constants against the active split (`train + validation` for final refit models, `train` during tuning) and rejects stale or incompatible pickles instead of serving mismatched predictions.
- **UI/Model split alignment (`get_model_history_df`):** The displayed user-history panel, the seen-item exclusion rule, live baseline fallbacks, and the What-If starting profile all read from the exact split (`train + validation` vs. `train`) recorded in the selected model's metadata.
- **Golden reference consistency (`results/reference_predictions.csv`):** `export_reference_predictions()` exports canonical user and custom-profile rankings during training/notebook runs, and `tests/test_consistency.py` (`verify_registry_against_reference`) asserts that models loaded via `MODEL_REGISTRY` reproduce those exact movie IDs and scores.

## 8.3 Caching, Memory & Reliability
- **Dataset loading:** MovieLens 100K is never committed to Git (respecting GroupLens licensing). `src.data_utils.ensure_data()` downloads `ml-100k.zip` once at startup and caches parsed DataFrames using `@st.cache_data`.
- **Model loading:** Verified `float32` artifacts (< 20 MB each) are loaded once per server process via `@st.cache_resource`.
- **Isolated entrypoint safety:** Every page resolves the repository root independently (`parents[2]` under `app/pages/`, tested in a clean-`sys.path` subprocess) so deep links work even when a subpage loads first on a cold worker.

## 8.4 Input Validation & Anti-Hallucination Guardrails
Shared helpers in `src/app_helpers.py` (tested in `tests/test_app_helpers.py`) guard every user-facing entry point:
- User ID bounds, rating range `[1, 5]`, sparse-profile collaborative filtering warnings, top-K coercion, genre validation, and assistant session rate limits.
- **Anti-hallucination & runtime mode reporting:** `app/pages/6_Assistant.py` delegates directly to Role 1's `llm_client.ask_assistant()`, which runs Gemini tool-calling with entity-attribution and numeric verification guards and falls back to the deterministic keyword router (`AssistantTools` + `answer_with_keywords`) whenever verification fails or no API key is configured. `format_assistant_mode()` surfaces the exact runtime mode (including fallback status), and `verify_grounded_answer()` remains tested in `src/app_helpers.py` as an independent numeric-grounding check.
