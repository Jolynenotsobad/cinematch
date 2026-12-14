# Role 6 — Plain-Language 1-Page Summary & Mock-Viva Q&A

**Owner:** Role 6 (Deployment & Integration Lead)  
**Purpose:** (1) A plain-language 1-page summary of how CineMatch is integrated, verified, and deployed, and (2) answers to Role 6's official Playbook & engineering follow-up viva questions.

---

## Part 1 — Plain-Language 1-Page Summary (For All Teammates)

### What Role 6 Built
1. **Shared Verified Contract (`src/app_helpers.py`):**
   - Wraps all 9 models (`ARTIFACT_MODEL_SPECS`) in `save_model_artifact()` metadata envelopes storing `schema_version`, `class_path`, `fit_split`, SHA-256 `split_hash`, `n_ratings`, `seed=42`, and `relevance_threshold=4`.
   - `load_model_registry()` verifies every `.joblib` file at app boot (and falls back live on `PopularityRecommender` if any artifact is missing/stale instead of crashing).
   - `verify_grounded_answer()`, `format_assistant_mode()`, and input validators (`validate_user_id`, `validate_profile`, `validate_k`, `validate_chat_input`) protect every interactive entry point.
2. **Reproducible End-to-End Training & Parity Pipeline (`src/train_all.py`, `tests/test_consistency.py`):**
   - Reads tuned parameters from `results/best_params.json`, fits models reproducibly (`train` or `train_val`, keeping `cluster_cold_start` aligned with `train` `cluster_profiles.csv` by default), verifies every `.joblib` is `< 20 MB` (`0.11–7.40 MB`), exports `results/reference_predictions.csv`, and asserts `0` mismatches after reload.
3. **Multipage Streamlit Application (`app/app.py` + 7 subpages in `app/pages/`):**
   - `1_Overview_EDA`, `2_Recommend`, `3_Audience_Segments`, `4_Model_Comparison`, `5_What_If`, `6_Assistant`, and `7_About` share cached data/model loading (`app/_shared.py`) and safe root resolution under both `streamlit run app/app.py` and `python -m streamlit run app/app.py`.
4. **Deployment, CI & QA (`docs/deployment_notes.md`, `docs/test_checklist.md`, `.github/workflows/ci.yml`):**
   - GitHub Actions runs `pytest -q` on Python 3.11 for every PR without downloading MovieLens (`conftest.py` synthetic fixture). Full local AppTest smoke tests (`tests/test_app_smoke.py`, `tests/test_segments_page.py`) exercise every page end-to-end on the real artifacts.

---

## Part 2 — Official Playbook Viva Questions (Be Ready to Answer)

### Q1. How do you guarantee the Streamlit app gives the exact same recommendations as the notebooks?
- **Answer:** First, both notebooks and the app import the exact same model classes and preprocessing helpers from `src/` — zero algorithm logic is duplicated inside `app/`. Second, every `.joblib` artifact embeds the SHA-256 `split_hash` and `config` parameters from training, checked on load by `load_model_registry()`. Third, `export_reference_predictions()` saves canonical Top-K movie IDs and scores to `results/reference_predictions.csv`, and `tests/test_consistency.py` (`verify_registry_against_reference`) asserts exact equality after unpickling.

### Q2. Which data split does the app's user history and exclusion rule use?
- **Answer:** On `2_Recommend.py` and `5_What_If.py`, `get_model_history_df(selected_entry, train, val)` dynamically reads `selected_entry["fit_split"]` from the loaded artifact metadata: if the model was refit on `train + validation`, both the displayed rating history panel and the seen-movie exclusion set come from `train + val`; if a model (`cluster_cold_start`) is on `train`, they come from `train`. That guarantees the UI never shows or hides different ratings than the model saw.

### Q3. Why is the MovieLens 100K dataset not committed to Git, and how does Streamlit Cloud handle data + memory?
- **Answer:** GroupLens licensing terms prohibit redistributing the raw files, so `data/` is git-ignored. On first boot in Streamlit Community Cloud, `app/_shared.py` invokes `ensure_data()` to fetch `ml-100k.zip` once and caches the parsed DataFrames with `@st.cache_data`, while `get_model_registry()` caches all 9 compact `float32` models (`0.11–7.40 MB`, total `~20 MB` on disk) once per server process via `@st.cache_resource` inside Streamlit Cloud's `1 GB` RAM budget.

### Q4. Why did `load_model_registry()` refuse a pickle if only `class_path` or `split_hash` changed, and what happens if Gemini fails in production?
- **Answer:** Checking only `isinstance(model, BaseRecommender)` lets stale artifacts or split-mismatched pickles silently serve wrong predictions; verifying `schema_version`, `class_path`, `split_hash`, `seed`, and `relevance_threshold` catches stale artifacts immediately. On the Smart Assistant (`6_Assistant.py`), if `GEMINI_API_KEY` is missing, rate-limited, or fails verification, `llm_client.ask_assistant()` falls back cleanly to `answer_with_keywords()` (and `AssistantTools` reuses the already-cached `hybrid` model so it never reloads all 9 artifacts). `format_assistant_mode()` checks `ans.from_gemini` rather than `bool(api_key)` so the UI honestly labels fallbacks as `deterministic_keyword_router (gemini fallback)`.

### Q5. What would you change to scale to millions of ratings?
- **Answer:** At MovieLens 25M scale (`~162K` users × `62K` movies), a dense `float32` item–item matrix alone would be `62,000^2 × 4 bytes ≈ 15.4 GB` (exceeding GitHub's file limit and Streamlit Cloud's `1 GB` RAM), and scanning dense user–user matrices would breach our `< 100 ms` latency budget. To scale cleanly:
  1. **Sparse / ANN Retrieval + 2-Stage Ranking:** Truncate `ItemKNN` similarities to top-$K$ neighbors per item in CSR format (`~50 MB` vs `15.4 GB`), or index `float32` 64-d factor embeddings in **FAISS / HNSW** (`62K × 64 × 4 ≈ 16 MB`, `< 5 ms` approximate top-200 retrieval), then apply `HybridRecommender` + `MMR` only to those top-200 candidates.
  2. **Decoupled Inference Service & External Artifact Store:** Move model unpickling/serving out of Streamlit into a stateless **FastAPI** service backed by cloud object storage (S3/GCS) + a versioned model registry (keeping Streamlit purely as a thin frontend) and cache hot user/popular slates in **Redis**.
  3. **Partitioned Out-of-Core Data Layer:** Replace full in-memory pandas `read_csv()` / DataFrame merges with partitioned Parquet + **DuckDB** / BigQuery aggregations and offline precomputed EDA/metrics summaries.

---

## Part 3 — Deep Technical Follow-Up Q&As

### Q6. Why did `streamlit run app/app.py` and `python -m streamlit run app/app.py` fail differently on `import app._shared` before the `app/__init__.py` + `sys.path[:1]` fixes?
- **Answer:** First, without `app/__init__.py`, prepending `app/` to `sys.path` caused `import app` to match `app/app.py` (a single module) instead of the `app/` package directory, raising `No module named 'app._shared'`. Second, under `python -m streamlit run app/app.py`, Python puts `ROOT` on `sys.path`, then Streamlit prepends `app/` at index `0` (`[ROOT/app, ROOT, ...]`). Checking `if str(ROOT) not in sys.path:` evaluated `False` because `ROOT` was already at index `1`, leaving `ROOT/app` first! Checking `if sys.path[:1] != [str(ROOT)]: sys.path.insert(0, str(ROOT))` puts `ROOT` at index `0` in **both** launch modes (`tests/test_app_smoke.py`).

### Q7. Why does `src/train_all.py --split train_val` keep `cluster_cold_start` on `train` by default?
- **Answer:** Role 4's `results/cluster_profiles.csv`, `results/user_clusters.csv`, and `tests/test_clustering.py::test_saved_model_matches_the_saved_profiles` expect `cluster_cold_start.joblib` (`names_`, cluster sizes) to match the discovered `train` segments displayed on `3_Audience_Segments.py`. Keeping `TRAIN_ONLY_MODELS = {"cluster_cold_start"}` on `train` by default (while recording per-model `fit_split` / `split_hash` in `reference_predictions.csv`) lets `--split train_val` refit all 8 recommenders cleanly without breaking segment parity unless `--refit-clusters` is explicitly passed.
