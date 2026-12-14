# Deployment Notes — CineMatch (Role 6)

**Hosting Platform:** Streamlit Community Cloud (Free Tier)  
**Repository:** `https://github.com/Jolynenotsobad/cinematch`

---

## 1. Streamlit Community Cloud Settings

| Setting | Value |
| :--- | :--- |
| **Repository** | `Jolynenotsobad/cinematch` |
| **Branch** | `main` |
| **Main file path** | `app/app.py` |
| **Python version** | `3.11` (configured under **Advanced settings**) |
| **Dependencies** | `requirements.txt` (pinned versions compatible with Python 3.11) |

> **Auto-Redeploy:** Every merge into `main` triggers an automatic redeployment on Streamlit Community Cloud. Only reviewed, CI-green Pull Requests should be merged into `main`.

---

## 2. Dataset & Artifact Strategy

- **MovieLens 100K is never committed to Git** (per GroupLens redistribution terms). On first boot, `app/_shared.py` calls `src.data_utils.ensure_data()`, which downloads `ml-100k.zip` into `data/raw/ml-100k` and caches the loaded DataFrames via `@st.cache_data`.
- **Trained model artifacts** are stored in `artifacts/` as compressed `float32` `.joblib` files (each strictly under 20 MB) and loaded once per server process via `@st.cache_resource` in `get_model_registry()`.
- **Graceful fallback:** If an artifact is missing or not yet trained, `load_model_registry()` marks it as pending and fits `PopularityRecommender` live on the chronological training split so the app remains functional at every phase.

---

## 3. Secrets Configuration (Smart Assistant)

Never commit `.streamlit/secrets.toml` or `.env` to Git (both are listed in `.gitignore`).

### Local Development
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your API key:
```toml
GEMINI_API_KEY = "your-key-here"
```

### Streamlit Community Cloud Free-Tier Memory Guard (`~1 GB` RAM)
On Streamlit Cloud's free container, loading both raw DataFrames and all 9 model pickles must stay compact:
- Combined `artifacts/*.joblib` footprint on disk is ~`20 MB` (`most_rated`: `0.11 MB` to `hybrid`: `7.40 MB`, using `float32` similarity/factor matrices and `joblib` `compress=3`).
- `app/pages/6_Assistant.py` passes the already-cached `hybrid` model directly into `AssistantTools(..., recommender=registry.get("hybrid", {}).get("model"))` so the 9 artifacts are never unpickled twice in memory.

### Streamlit Community Cloud
1. Open the app dashboard on Streamlit Community Cloud.
2. Go to **Settings → Secrets**.
3. Paste the same TOML key-value entry and click **Save**.
4. Without a key (or if API quota is exhausted), the Smart Assistant page automatically falls back to its local grounded responder.

---

## 4. Branch Protection & GitHub Setup Checklist

- [x] Verify GitHub Actions workflow `.github/workflows/ci.yml` runs `pytest -q` on Python 3.11 and passes.
- [ ] Enable branch protection on `main` (**Require a pull request before merging** + **Require 1 approval** + **Require status checks to pass: `CI / test`**).
- [ ] Copy the live Streamlit Cloud URL into `README.md` (`**Live App:** ...`) after publishing `main`.

---

## 5. Pre-Discussion Wake-Up Checklist

Streamlit Community Cloud apps go to sleep after periods of inactivity. **15 minutes before the final discussion / viva:**
1. Open the public URL in a browser to wake the container and warm the `@st.cache_data` / `@st.cache_resource` caches.
2. Test one existing-user recommendation, one cold-start genre recommendation, one What-If modification, and one Smart Assistant question.
3. Verify zero tracebacks appear on any page.

---

## 6. Phase 5–6 Bug-Fix Log & Final App Verification Summary

Issues identified during integration testing and code reviews and resolved in codebase:

| Issue Caught | Root Cause | Fix & Verification |
| :--- | :--- | :--- |
| App crashed under `streamlit run app/app.py` (`'app' is not a package`) | Missing `app/__init__.py` caused `import app` to resolve to `app/app.py` | Added `app/__init__.py` + regression test (`tests/test_segments_page.py`, PR #25) |
| `python -m streamlit run app/app.py` still hit `'app' is not a package` | `ROOT` was already at `sys.path[1]` behind `ROOT/app`, so `if str(ROOT) not in sys.path:` skipped re-inserting `ROOT` at index `0` | Updated all 9 `app/` files to `if sys.path[:1] != [str(ROOT)]: sys.path.insert(0, str(ROOT))`, verified across both launch modes + headless server boot (`tests/test_app_smoke.py`) |
| `src/train_all.py` hardcoded pre-Phase-4 `content_based` / `hybrid` params & overwrote `train` clusters on `--split train_val` | Hardcoded `bayes_m=25`, `alpha=0.5`, `MatrixFactorization`; same split applied to all 9 models | Synced `build_models()` to read `best_params.json`, kept `cluster_cold_start` on `train` by default via `TRAIN_ONLY_MODELS`, added per-model `model_fit_splits` in `reference_predictions.csv` (`tests/test_train_all.py`) |
| `6_Assistant.py` mode badge misreported Gemini API fallbacks as `"gemini (...)"` | Mode string checked `bool(api_key)` rather than `ans.from_gemini` | Added `format_assistant_mode()` in `src/app_helpers.py` and wired `"from_gemini"` into `6_Assistant.py` |
| `AssistantTools._model()` risked reloading all 9 `.joblib` files on first `recommend()` | `load_model_registry()` called without reusing Streamlit's cached registry | Passed cached `registry.get("hybrid", {}).get("model")` into `AssistantTools(..., recommender=...)` (PR #28) |

- **8-Page Render & Interactive Smoke Verification (`tests/test_app_smoke.py`):** Verified all 8 Streamlit pages (`app.py` + `1`..`7`) render without exceptions via `AppTest` — both with synthetic `conftest.py` fixtures in CI (`test_all_eight_pages_render_in_ci_with_synthetic_data`) and with full MovieLens 100K artifacts locally (`2_Recommend`, `5_What_If`, `6_Assistant`), totaling `234 passed` across the full `pytest` suite.
