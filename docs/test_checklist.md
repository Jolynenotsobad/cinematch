# Manual QA & Deployment Test Checklist — CineMatch

Run this checklist locally and on the **public Streamlit Community Cloud URL** before the final submission and viva (led jointly by **Role 5 — Evaluation & Reflection Lead** and **Role 6 — Deployment & Integration Lead**).

---

## 1. Environment, Fresh-Clone & CI Verification
- [x] Fresh `git clone` into a clean folder succeeds with zero errors.
- [x] `python -m venv .venv` + `pip install -r requirements.txt` succeeds with zero dependency conflicts.
- [x] `pytest -q` passes 100% on the synthetic fixture (**176 passed**, no MovieLens download or internet required).
- [x] GitHub Actions `CI / test` workflow is green on the target PR / `main`.
- [x] `python -m src.download_data`, `python -m src.make_splits`, `python -m src.train_all --split train_val`, and `streamlit run app/app.py` all execute cleanly end-to-end.

---

## 2. Data Integrity, Split Parity & Security Checks
- [x] Chronological splits exist with zero `(user_id, movie_id)` overlap across `train` (69,963), `val` (10,037), and `test` (20,000).
- [x] `tests/test_consistency.py` passes (all 9 saved `.joblib` artifacts in `MODEL_REGISTRY` match golden `results/reference_predictions.csv` exact movie IDs and scores — 0 mismatches).
- [x] Every artifact in `artifacts/` uses a verified metadata envelope (`save_model_artifact`, `seed=42`, `relevance_threshold=4`, matching `split_hash`) and is strictly **< 20 MB** (largest: `hybrid.joblib` = `7.40 MB`).
- [x] `results/experiments.csv` contains validation tuning logs with `author`, `seed=42`, `params`, and metrics; `results/model_comparison.csv` matches the final held-out test numbers in `notebooks/06_evaluation.ipynb`, `docs/CineMatch_Report.pdf`, and `README.md`.
- [x] No secrets, API keys, `.streamlit/secrets.toml`, `.env`, or raw MovieLens data files are committed to Git.

---

## 3. Core Multipage Streamlit App Functional QA

### 3.1 Home (`app/app.py`)
- [x] Page loads without error or raw traceback on cold start (`tests/test_app_smoke.py`).
- [x] KPI cards display exact verified counts: **100,000 ratings**, **943 users**, **1,682 movies**, **93.7% sparsity**.
- [x] Model Registry status table accurately lists all 9 models (`status == "loaded"`) without crashing when optional artifacts are absent.

### 3.2 Overview & EDA (`app/pages/1_Overview_EDA.py`)
- [x] All interactive Plotly charts render cleanly with readable axis labels, non-overlapping legends, hover tooltips, and concise written interpretations.
- [x] Chart counts/means agree with `docs/report_sections/01_data_eda.md` (mean rating 3.53, 55.4% $\ge$ 4).

### 3.3 Recommend (`app/pages/2_Recommend.py`)
- [x] **Existing User tab:** Valid user ID (e.g., `1`, `196`, `943`) returns exactly `K` unseen movies (zero overlap with the user's displayed fit history), sorted by descending score, with title, year, genres, and explanation.
- [x] **Existing User edge cases:** Out-of-range user ID (e.g., `0`, `-5`, `9999`) or non-integer input displays a friendly validation warning (no Python traceback; tested in `tests/test_app_helpers.py`).
- [x] **Custom Profile tab (sparse):** Rating 1–2 movies with a Collaborative Filtering model triggers the minimum-ratings warning gracefully.
- [x] **Custom Profile tab (normal):** Rating 3–5 movies returns real personalized recommendations strictly excluding the rated movies; changing `K` (e.g., `5`, `10`, `20`) updates list length accurately.
- [x] **Cold Start (Genre Selection) tab:** Selecting 1–3 genres returns real segment (`ClusterColdStart`) or Bayesian genre-matched recommendations; selecting 0 genres displays a friendly prompt instead of crashing.
- [x] Model selector switches cleanly across all 9 models (`hybrid` default) without state corruption.

### 3.4 Audience Segments (`app/pages/3_Audience_Segments.py`)
- [x] Displays cluster profile summary table (cluster ID, persona name, size, mean rating, top over-represented genres) matching `results/cluster_profiles.csv`.
- [x] 2D PCA cluster scatter plot renders cleanly with distinct colors and hover labels.
- [x] Assigning a genre profile to an audience segment works cleanly and displays Top-K `ClusterColdStart` recommendations.

### 3.5 Model Comparison (`app/pages/4_Model_Comparison.py`)
- [x] Displays `results/model_comparison.csv` cleanly with all 9 held-out test models and metrics.
- [x] Primary/Secondary bar charts (`NDCG@10`, `RMSE`, etc.) and Accuracy vs. Beyond-Accuracy scatter plot (`Coverage`, `Diversity`, `Novelty`, `Personalisation`) update interactively when selectors change.
- [x] Hyperparameter tuning log section displays `results/experiments.csv` cleanly.
- [x] Numbers displayed in the UI match `notebooks/06_evaluation.ipynb` to 4 decimal places.

### 3.6 About (`app/pages/7_About.py`)
- [x] Displays Harper & Konstan (2015) citation, split/evaluation protocol (`70/10/20`, `SEED=42`, `rating >= 4`, `K=10`), educational disclaimer, and all 6 team members/roles accurately.

---

## 4. Bonus Feature QA & Independent Role 5 Assistant Verification

### 4.1 Bonus 1 — Smart Data Mining Assistant (`app/pages/6_Assistant.py`)
Independently verified by Role 5 against the final held-out test `results/model_comparison.csv` and dataset artifacts:

| # | Question Asked | Tool Called | Assistant Answer (Verified) | Notebook / CSV Ground Truth | Match? |
| :-: | :--- | :--- | :--- | :--- | :-: |
| 1 | *"What is the most common genre?"* | `genre_stats()` | *"Drama is the most common genre, with 725 movies. Comedy is second with 505."* | Drama = 725, Comedy = 505 (`01_eda.ipynb`) | **Pass** |
| 2 | *"Which cluster rates highest?"* | `cluster_profile()` | *"Cluster 1 (Drama & Romance viewers) has the highest average rating: 3.7."* | Cluster 1 mean = `3.70` (`results/cluster_profiles.csv`) | **Pass** |
| 3 | *"Which model has the best NDCG@10?"* | `model_metrics(metric='NDCG@10')` | *"Most-Rated Baseline (Rating Count) has the highest NDCG@10: 0.09099."* | `0.090987` (`results/model_comparison.csv`, test split) | **Pass** |
| 4 | *"Which model has the best RMSE?"* | `model_metrics(metric='RMSE')` | *"Matrix Factorization (Biased SVD) has the lowest RMSE: 0.9683."* | `0.968269` (`results/model_comparison.csv`, test split) | **Pass** |
| 5 | *"What is the rating of Avatar (2009)?"* | `None` (refusal) | *"I don't have that information..."* (zero fabricated numbers) | MovieLens 100K ends Apr 1998 — not in dataset | **Pass** |

- [x] Dataset stats, genre lookup, cluster lookup, and final test model comparison queries match verified ground truth.
- [x] Out-of-scope refusal (*"Avatar (2009)"*) declines cleanly with zero hallucinated numbers.
- [x] Fallback mode (no API key) works cleanly via the deterministic keyword router and `format_assistant_mode()` reports accurate runtime mode.
- [x] Guardrails (empty prompt, >500 chars, session call limit) verified in `tests/test_app_helpers.py` and `tests/test_assistant.py`.

### 4.2 Bonus 2 — What-If Simulator (`app/pages/5_What_If.py`)
- [x] Loads baseline profile (existing user or custom profile) and shows Original Top-K recommendations.
- [x] Modifying ratings, genre sliders, or hybrid $\alpha$ updates Modified Top-K, rank deltas, Jaccard@K, and genre-mix chart in `< 250 ms` (verified across Scenarios A–D in `docs/whatif_scenarios.md`).
- [x] Resetting edits restores exact original Top-K (`Jaccard@K = 1.0`, verified in `tests/test_whatif.py`).
- [x] Prominent **non-causation caveat** displayed on page and in `docs/whatif_scenarios.md`.

---

## 5. Deep-Link, Browser & Pre-Viva Checks
- [x] Opening any subpage URL directly (cold deep-link) tested in clean-`sys.path` subprocess (`tests/test_app_smoke.py`).
- [ ] Public Streamlit Community Cloud live URL browser QA & viewport check (`1366×768` / `1440×900`) — *run by Role 6 & Role 5 after final merge to `main`*.
- [ ] Public Streamlit Community Cloud container woken up 15 minutes before the final presentation/viva; caches verified warm.

---

## 6. QA Sign-Off Log

| Run # | Date | Environment (Local / Cloud URL) | Tester (Role) | Tests Passed | Open Issues / Notes | Status |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| 1 | 2026-12-14 | Local (`pytest` + `train_all --split train_val` + Assistant verification) | Role 5 | 30 / 32 (all local checks) | 176 pytest tests green; 0 reference mismatches; 5/5 assistant checks verified against final test CSV; 2 public-cloud browser checks pending final merge | **Passed (Local)** |
| 2 | _Pre-Viva_ | Streamlit Community Cloud | Role 5 & Role 6 | _/32_ | Final public-URL check & warm-up before viva | Pending Cloud Deploy |
