# Manual QA & Deployment Test Checklist — CineMatch

Run this checklist on the **public Streamlit Community Cloud URL** before the final submission (led by Role 5 & Role 6).

## 1. Environment & Fresh-Clone Verification
- [ ] Fresh `git clone` into a clean folder succeeds.
- [ ] `python -m venv .venv` (Python 3.11) + `pip install -r requirements.txt` succeeds with zero conflicts.
- [ ] `pytest -q` passes 100% on the synthetic fixture (no download needed).
- [ ] `python -m src.download_data`, `python -m src.make_splits`, `python -m src.train_all`, and `streamlit run app/app.py` all run cleanly.

## 2. Public App Functional Checks
- [ ] **Home (`app/app.py`):** Loads without error; shows 100,000 ratings, 943 users, 1,682 movies, 93.7% sparsity, and Model Registry status.
- [ ] **Overview & EDA:** All interactive Plotly charts render cleanly with hover tooltips and written interpretations.
- [ ] **Recommend — Existing User:** Valid user returns K unseen movies with scores and explanations; out-of-range user ID shows friendly error (no traceback).
- [ ] **Recommend — Custom Profile:** Rating 1–2 movies with CF displays the minimum-ratings warning; rating 3+ movies returns real recommendations excluding rated movies.
- [ ] **Recommend — Cold Start:** Picking 1+ genres returns real genre-matched recommendations; picking 0 genres shows a friendly warning.
- [ ] **Audience Segments:** Displays cluster profile table and 2D PCA scatter cleanly.
- [ ] **Model Comparison:** Displays `results/model_comparison.csv` and interactive charts matching notebook numbers.
- [ ] **What-If Simulator (Bonus 2):** Modifying ratings updates Modified Top-K, Jaccard@K, and genre-mix chart in ~2 seconds; non-causation caveat is clearly visible.
- [ ] **Smart Assistant (Bonus 1):** Answers ≥ 3 verification questions accurately with expandable tool evidence; refuses or says "not available" for out-of-scope questions; works in fallback mode without API key.
- [ ] **About Page:** Shows Harper & Konstan (2015) citation, protocol, disclaimer, and all 6 team members.

## 3. Parity & Safety Checks
- [ ] `tests/test_consistency.py` passes (app inference == notebook inference).
- [ ] No raw Python tracebacks appear on invalid inputs, empty profiles, or missing artifacts.
- [ ] No secrets, API keys, raw MovieLens files, or >20 MB artifacts are committed to Git.
