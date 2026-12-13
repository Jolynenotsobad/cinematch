# Manual QA & Deployment Test Checklist — CineMatch

Run this checklist locally and on the **public Streamlit Community Cloud URL** before the final submission and viva (led jointly by **Role 5 — Evaluation & Reflection Lead** and **Role 6 — Deployment & Integration Lead**).

---

## 1. Environment, Fresh-Clone & CI Verification
- [ ] Fresh `git clone` into a clean folder succeeds with zero errors.
- [ ] `python -m venv .venv` (Python 3.11) + `pip install -r requirements.txt` succeeds with zero dependency conflicts.
- [ ] `pytest -q` passes 100% on the synthetic fixture (no MovieLens download or internet required).
- [ ] GitHub Actions `CI / test` workflow is green on the target PR / `main`.
- [ ] `python -m src.download_data`, `python -m src.make_splits`, `python -m src.train_all`, and `streamlit run app/app.py` all execute cleanly end-to-end.

---

## 2. Data Integrity, Split Parity & Security Checks
- [ ] Chronological splits exist with zero `(user_id, movie_id)` overlap across `train` (69,963), `val` (10,037), and `test` (20,000).
- [ ] `tests/test_consistency.py` passes (saved `.joblib` artifacts in `MODEL_REGISTRY` match golden `results/reference_predictions.csv` exact movie IDs and scores).
- [ ] Every artifact in `artifacts/` uses a verified metadata envelope (`save_model_artifact`, `seed=42`, `relevance_threshold=4`, matching `split_hash`) and is strictly **< 20 MB**.
- [ ] `results/experiments.csv` contains validation tuning logs with `author`, `seed=42`, `params`, and metrics; `results/model_comparison.csv` matches the final numbers reported in `notebooks/06_evaluation.ipynb` and the report.
- [ ] No secrets, API keys, `.streamlit/secrets.toml`, `.env`, or raw MovieLens data files are committed to Git.

---

## 3. Core Multipage Streamlit App Functional QA

### 3.1 Home (`app/app.py`)
- [ ] Page loads without error or raw traceback on cold start.
- [ ] KPI cards display exact verified counts: **100,000 ratings**, **943 users**, **1,682 movies**, **93.7% sparsity**.
- [ ] Model Registry status table accurately lists every model's status (`loaded`, `fitted_live`, or `missing`) without crashing when optional artifacts are absent.

### 3.2 Overview & EDA (`app/pages/1_Overview_EDA.py`)
- [ ] All interactive Plotly charts render cleanly with readable axis labels, non-overlapping legends, hover tooltips, and concise written interpretations.
- [ ] Chart counts/means agree with `docs/report_sections/01_data_eda.md` (mean rating 3.53, 55.4% $\ge$ 4).

### 3.3 Recommend (`app/pages/2_Recommend.py`)
- [ ] **Existing User tab:** Valid user ID (e.g., `1`, `196`, `943`) returns exactly `K` unseen movies (zero overlap with the user's displayed fit history), sorted by descending score, with title, year, genres, and explanation.
- [ ] **Existing User edge cases:** Out-of-range user ID (e.g., `0`, `-5`, `9999`) or non-integer input displays a friendly validation warning (no Python traceback).
- [ ] **Custom Profile tab (sparse):** Rating 1–2 movies with a Collaborative Filtering model triggers the minimum-ratings warning gracefully.
- [ ] **Custom Profile tab (normal):** Rating 3–5 movies returns real personalized recommendations strictly excluding the rated movies; changing `K` (e.g., `5`, `10`, `20`) updates list length accurately.
- [ ] **Cold Start (Genre Selection) tab:** Selecting 1–3 genres returns real genre-matched recommendations; selecting 0 genres displays a friendly prompt instead of crashing.
- [ ] Model selector switches cleanly between all available models in the registry without state corruption.

### 3.4 Audience Segments (`app/pages/3_Audience_Segments.py`)
- [ ] Displays cluster profile summary table (cluster ID, persona name, size, mean rating, top over-represented genres) matching `results/cluster_profiles.csv`.
- [ ] 2D PCA cluster scatter plot renders cleanly with distinct colors and hover labels.
- [ ] Assigning a custom/existing user profile to an audience segment works cleanly and displays interpretable segment traits.

### 3.5 Model Comparison (`app/pages/4_Model_Comparison.py`)
- [ ] Displays `results/model_comparison.csv` cleanly with every evaluated model and metric.
- [ ] Primary/Secondary bar charts (`NDCG@10`, `RMSE`, etc.) and Accuracy vs. Beyond-Accuracy scatter plot (`Coverage`, `Diversity`, `Novelty`, `Personalisation`) update interactively when selectors change.
- [ ] Hyperparameter tuning log section displays `results/experiments.csv` cleanly.
- [ ] Numbers displayed in the UI match `notebooks/06_evaluation.ipynb` to 4 decimal places.

### 3.6 About (`app/pages/7_About.py`)
- [ ] Displays Harper & Konstan (2015) citation, split/evaluation protocol (`70/10/20`, `SEED=42`, `rating >= 4`, `K=10`), educational disclaimer, and all 6 team members/roles accurately.

---

## 4. Bonus Feature QA

### 4.1 Bonus 1 — Smart Data Mining Assistant (`app/pages/6_Assistant.py`)
- [ ] **Dataset stats query** (e.g., *"How many ratings and users are in MovieLens 100K?"*): Returns exact grounded numbers (100,000 ratings, 943 users, 1,682 movies, 93.7% sparsity) with expandable tool evidence.
- [ ] **Movie / Genre lookup query** (e.g., *"What are the top 5 Sci-Fi movies?"* or *"Tell me about Toy Story"*): Returns exact titles, counts, and averages from `AssistantTools`.
- [ ] **Model comparison query** (e.g., *"Which model has the best NDCG@10?"*): Reports the exact winning model and score from `results/model_comparison.csv` (or clearly states unavailable if missing).
- [ ] **Out-of-scope / missing-entity refusal** (e.g., *"What is the rating of Avatar (2009)?"* or *"Who won the World Cup?"*): Refuses cleanly / states not available in MovieLens 100K without fabricating any numbers.
- [ ] **Fallback mode (no API key):** With `GEMINI_API_KEY` unset, assistant works cleanly via the local keyword router with zero exceptions.
- [ ] **Guardrails:** Empty prompt, prompt > 500 characters, and exceeding session call limit show clean friendly messages.

### 4.2 Bonus 2 — What-If Simulator (`app/pages/5_What_If.py`)
- [ ] Loads a baseline profile (existing user or custom profile) and shows Original Top-K recommendations.
- [ ] Modifying one or more ratings (e.g., flipping a Sci-Fi movie from 5 to 1, or adding a Horror rating of 5) updates **Modified Top-K**, **rank delta indicators**, **Jaccard@K overlap**, and **genre-mix comparison chart** within ~2 seconds.
- [ ] Resetting edits restores the exact original Top-K (`Jaccard@K = 1.0`).
- [ ] **Non-causation caveat** (clearly explaining that outputs show *model sensitivity*, not real-world causal effects) is prominently visible on the page.

---

## 5. Deep-Link, Browser & Pre-Viva Checks
- [ ] Opening any subpage URL directly (cold deep-link to `/Model_Comparison`, `/Recommend`, `/What_If`, `/Assistant`) loads cleanly without `ModuleNotFoundError`.
- [ ] Layout is readable on standard laptop viewport (`1366×768` / `1440×900`) without broken tables or clipped Plotly charts.
- [ ] Public Streamlit Community Cloud container woken up 15 minutes before the final presentation/viva; caches verified warm.

---

## 6. QA Sign-Off Log

| Run # | Date | Environment (Local / Cloud URL) | Tester (Role) | Tests Passed | Open Issues / Notes | Status |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| 1 | _YYYY-MM-DD_ | Local (`localhost:8501`) | Role 5 | _/32_ | _Initial verification_ | Pending |
| 2 | _YYYY-MM-DD_ | Streamlit Community Cloud | Role 5 & Role 6 | _/32_ | _Final pre-submission QA_ | Pending |
