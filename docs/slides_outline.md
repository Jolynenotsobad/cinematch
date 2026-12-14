# CineMatch — Presentation Slides Outline (AIE323 Final Demo & Viva)

**Target length:** 12 slides (8–10 minutes presentation + 3–5 minute live Streamlit demo)  
**Theme:** Clean dark-cinema / high-contrast data visual layout; every number sourced from `results/model_comparison.csv`, `results/significance_tests.csv`, and `docs/final_report.md`.

---

## Slide 1 — Title & Team
- **Title:** CineMatch — Movie Recommendation & Audience Mining on MovieLens 100K
- **Subtitle:** End-to-End Recommender Systems, Unsupervised Audience Segmentation, What-If Simulation & Grounded AI Assistant
- **Team & Roles:** Role 1 (Data/EDA/Assistant), Role 2 (CF & Matrix Factorization), Role 3 (Content, Hybrid, MMR & What-If), Role 4 (Audience Clustering), Role 5 (Evaluation, Error Analysis & Report), Role 6 (Deployment & Integration).

## Slide 2 — Problem Statement & Data Snapshot (EDA)
- **Visual:** `docs/figures/eda/03_ratings_per_movie.png` + `docs/figures/eda/15_rating_drift.png`
- **Key numbers:** 100,000 ratings, 943 users, 1,682 movies, **93.7% sparsity**, mean rating **3.53** (55.4% ≥ 4).
- **3 Data Challenges Driving Design:**
  1. **Popularity skew:** Top 10% of movies hold **42.7%** of ratings; 333 movies have `< 5` ratings.
  2. **Chronological rating drift:** `3.60 (train) → 3.42 (val) → 3.33 (test)` (`−0.27★`).
  3. **Coarse metadata:** 49.5% of movies have only 1 genre tag.

## Slide 3 — Leak-Free Experimental Protocol
- **Visual:** Chronological split diagram (`70% train / 10% val / 20% test`; `69,963 / 10,037 / 20,000` ratings).
- **Rules:** Fixed `SEED = 42`, zero `(user_id, movie_id)` overlap, all scalers/means/similarities/clusters fitted on training data only, hyperparameters frozen in `results/best_params.json`, **single-touch held-out test evaluation**.
- **Metrics:** Joint evaluation of Rating (`RMSE`, `MAE`), Ranking (`NDCG@10`, `HitRate@10`, `MAP@10`), and Beyond-Accuracy (`Coverage`, `Diversity`, `Novelty`, `Personalisation`).

## Slide 4 — Collaborative Filtering & Matrix Factorization (Role 2)
- **Visual:** `docs/figures/collab_filtering/03_role2_slide_summary.png` (backup: `01_knn_rmse_vs_k.png`, `02_mf_rmse_vs_factors.png`).
- **Models:** `BiasBaseline`, `User-KNN` (`k=40, shrinkage=10`), Residual `Item-KNN` (`k=40`), `Matrix Factorization` (Biased SVD, `n_factors=64, reg=0.1`).
- **Held-out Test Result:** `Matrix Factorization` wins rating prediction (**RMSE = 0.9683**, `−0.1067` vs Popularity); residual `Item-KNN` achieves best **MAE = 0.7665** and **46.25% catalogue coverage**.

## Slide 5 — Content-Based, Hybrid & MMR Diversity (Role 3)
- **Visual:** `docs/figures/content_hybrid/07_hybrid_alpha_tuning.png` + `09_hybrid_mmr_tradeoff.png`.
- **Feature ablation:** `genre_decade` + Bayesian prior (`m=500, w=0.5`) lifts validation `NDCG@10` from `0.0253 → 0.0540`.
- **Winning Hybrid:** Residual `Item-KNN` + `Content-Based` (`α = 0.2`, `minmax`, switching `< 10` ratings) beats both parents on test `NDCG@10` (**0.0802**, `p = 0.0020` vs Content, `p = 0.0005` vs Item-KNN) with **5×** the coverage of `Most-Rated`.
- **MMR (`λ = 0.5`):** **+39.6% intra-list diversity** (`0.4767 → 0.6653`) with zero accuracy loss (`NDCG@10: 0.0550 → 0.0560`).

## Slide 6 — Unsupervised Audience Mining (Role 4)
- **Visual:** `docs/figures/clustering/03_clusters_pca.png` + `docs/figures/clustering/05_genre_profile.png`.
- **Method:** 21 behavioral features (no demographics in clustering inputs) → K-Means (`K = 4`), compared with Ward Hierarchical Clustering (partial agreement, ARI `0.33`) (*Mystery & Horror*, *Drama & Romance*, *Animation & Children's*, *Adventure & Sci-Fi*).
- **Cold-Start Impact:** `Cluster Cold-Start` reaches **Test NDCG@10 = 0.0904** and best **MAP@10 = 0.0449**, level with popularity (difference not significant) and more varied. The groups overlap (silhouette `0.10`).

## Slide 7 — Final Held-Out Test Comparison & Significance (Role 5)
- **Visual:** `docs/figures/evaluation/01b_test_model_comparison.png` + `02_significance_bootstrap_ci.png`.
- **Core finding:** Rating accuracy (`MF = 0.9683`) and Top-10 ranking (`Most-Rated = 0.0910`, `Cluster = 0.0904`, `Hybrid = 0.0802`) measure fundamentally different objectives — `Hybrid` is the strongest personalized trade-off (`21.34%` coverage, `0.8089` personalisation).

## Slide 8 — Cold-Start Study & Popularity-Bias Audit (Role 5)
- **Visual:** `docs/figures/evaluation/05_user_cold_start_curve.png` + `04_popularity_bias_check.png`.
- **Key numbers:**
  - `Most-Rated` puts **100%** of slots in the top-10% head (`72` unique movies); `Hybrid` expands to **359** movies (`Item-KNN` to **778**).
  - Switching at `n = 10` protects sparse users (`0.0544` vs MF `0.0115`) and beats pure Content at `n = 10` (`0.0412` vs `0.0402`).
  - `Hybrid` wins cold-item (`< 5` ratings) RMSE (**1.1624**) and zero-shot RMSE (**1.2757**).

## Slide 9 — Error Analysis & Failure Modes (Role 5)
- **Visual:** `docs/figures/evaluation/03_error_slicing_diagnostics.png`.
- **Findings (`Matrix Factorization`, 20,000 test ratings):**
  - Positive drift bias **`+0.0664★`** (`+0.4821★` on rare `Q1` movies).
  - 1-star ratings (`RMSE = 1.8262`) and 5-star ratings (`1.1862`) dominate error vs 3-star (`0.5609`).
  - Rare movies (`Q1 = 1.2116` vs `Q4 = 0.9211`) and sparse users (`Q1 = 1.0821` vs `Q4 = 0.9472`) drive the largest residuals.

## Slide 10 — System Architecture & Engineering Quality (Role 6)
- **Visual:** Architecture diagram (`src/` → `train_all.py` → SHA-256 verified `.joblib` envelopes `< 20 MB` → `results/reference_predictions.csv` → 7-page Streamlit App).
- **Quality gates:** Zero train–serving skew (`verify_registry_against_reference()` = 0 mismatches), **176 passing pytest tests**, GitHub Actions CI green.

## Slide 11 — Live Demo Walkthrough (3–5 Minutes)
1. **Home & Overview EDA (`app.py`, `1_Overview_EDA.py`):** Verified KPIs & model registry status.
2. **Recommend (`2_Recommend.py`):** Existing User (`#196`) on `Hybrid`, plus Cold-Start genre onboarding via `ClusterColdStart`.
3. **Audience Segments (`3_Audience_Segments.py`):** 2D PCA cluster map (4 personas) & live segment assignment.
4. **Bonus 2 — What-If Simulator (`5_What_If.py`):** Flipping `α = 0.0 → 1.0` or adding 5★ Sci-Fi ratings (`< 250 ms`, live Jaccard@10 & rank-delta table, non-causation caveat).
5. **Bonus 1 — Smart Assistant (`6_Assistant.py`):** Grounded question (*"Which model has the best RMSE on test?"*) + out-of-scope refusal (*"What is Avatar's rating?"*) with expandable tool evidence.

## Slide 12 — Limitations, Future Work & Q&A
- **Top 3 Concrete Limitations:** 1997–1998 demographic/cultural skew, explicit-only MNAR ratings, coarse 19-genre metadata.
- **Top 3 Testable Next Steps:** (1) TMDB/IMDb plot+cast sentence embeddings (`all-MiniLM-L6-v2`), (2) pairwise implicit ranking loss (`BPR-MF` / Weighted ALS), (3) `timeSVD++` recency bias + online interleaved A/B testing in Streamlit.
