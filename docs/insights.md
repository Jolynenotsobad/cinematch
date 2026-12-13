# Actionable Insights & Reflection Log — CineMatch (Role 5)

**Owner:** Role 5 (Evaluation & Reflection Lead)  
**Format Requirement:** Every insight follows **`Observation -> Evidence (exact metric / figure) -> Actionable Consequence`**.  
**Protocol:** Chronological per-user split (`70% train / 10% val / 20% test`), `SEED = 42`, relevance `rating >= 4`, headline cutoff `K = 10`.

> **Status Note:** Insights 1–3 are grounded in verified EDA and baseline evaluation findings. Insights 4–7 are structured templates ready to be finalized as soon as Roles 2, 3, and 4 merge Collaborative Filtering, Content/Hybrid, and Audience Mining models and the single final test evaluation completes.

---

## Insight 1 — Chronological Rating Drift Creates Systematic Over-Prediction Bias

- **Observation:** User ratings decline steadily over the course of each user's chronological history, causing models fitted strictly on training data to systematically over-predict held-out validation and test ratings.
- **Evidence:** Across the chronological split (`docs/report_sections/01_data_eda.md`, Figure `docs/figures/eda/15_rating_drift.png`), mean rating drops from **3.60** on `train` (69,963 ratings) to **3.42** on `val` (10,037 ratings) and **3.33** on `test` (20,000 ratings) — a **−0.27 star** shift. Movies rated later in a user's history also have lower global average ratings (**3.34** vs **3.60**), confirming that users rate their favorite well-known movies first. On validation residuals (`notebooks/06_evaluation.ipynb`, Figure `03_error_slicing_diagnostics.png`), baseline models exhibit positive mean bias (`[TBD: insert exact val bias after running 06_evaluation.ipynb]`).
- **Actionable Consequence:** (1) Always retain the chronological split rather than a random split so offline RMSE reflects real future-session difficulty; (2) evaluate temporal/recency-weighted user biases or baseline calibration offsets as a targeted post-processing check; and (3) prioritize ranking metrics (`NDCG@10`, `MAP@10`) alongside `RMSE`, since a global downward shift hurts squared error more severely than relative item ordering.

---

## Insight 2 — Extreme Long-Tail Popularity Skew Causes Baselines to Starve 90%+ of the Catalogue

- **Observation:** MovieLens 100K exhibits severe head-item concentration, so non-personalized popularity baselines achieve near-zero catalogue coverage and zero exposure for long-tail movies.
- **Evidence:** The top **10%** of movies capture **42.7%** of all 100,000 ratings, while **333 of 1,682 movies (19.8%)** have fewer than 5 ratings and **107 movies** have zero training ratings (**120** held-out test ratings fall on zero-shot items; `docs/figures/eda/03_ratings_per_movie.png`, `11_popularity_vs_quality.png`). All 10 movies with a perfect 5.0 raw average have 3 ratings or fewer. In validation evaluation (`results/model_comparison.csv`, `04_popularity_bias_check.png`), `Popularity (Bayesian WR)` and `Most-Rated Baseline` concentrate top-10 recommendations heavily in the top-10% head (`Coverage = [TBD]`, `Personalisation = [TBD]`, `cold_exposure@10 = [TBD]`).
- **Actionable Consequence:** (1) Never rank by raw unregularized item average — keep Bayesian smoothing (`m` tuned on validation via `src.evaluation.tune`) as the reference popularity baseline; (2) require every candidate model from Roles 2–4 to be judged jointly on `NDCG@10` **and** beyond-accuracy metrics (`Coverage`, `Diversity`, `Novelty`, `Personalisation`); and (3) introduce explicit content-hybrid blending and MMR diversity re-ranking (Role 3) to lift tail exposure without collapsing ranking accuracy.

---

## Insight 3 — Sparse Matrix & Coarse Genre Metadata Limit Single-Signal Models

- **Observation:** The interaction matrix is highly sparse while half of the catalogue carries only a single coarse genre tag, creating complementary failure modes for pure collaborative filtering and pure content-based filtering.
- **Evidence:** Matrix sparsity is **93.7%** across 943 users × 1,682 movies (`docs/figures/eda/04_sparsity.png`), meaning most user pairs share few co-rated movies; meanwhile, **49.5%** of movies have only one genre flag and mean ratings across the 18 active genres span only **~0.7 stars** (from Fantasy **3.22** to Film-Noir **3.92**; `docs/figures/eda/06_rating_per_genre.png`), producing frequent score ties in genre-only recommenders. User rating means vary widely (**1.49 to 4.87**) with near-zero correlation to user activity (Spearman **−0.06**; `12_user_mean_vs_activity.png`).
- **Actionable Consequence:** (1) Collaborative models (Role 2) must use **mean-centering** and **similarity shrinkage** to handle user scale differences and sparse co-rating counts; (2) content models (Role 3) must use **TF-IDF genre weighting** plus deterministic Bayesian-score tie-breaking; and (3) a **weighted/switching Hybrid** combining CF for warm users/items with Content + Bayesian priors for cold pairs is structurally motivated by the data itself.

---

## Insight 4 — Collaborative Filtering vs. Baselines: Personalisation Gains & Statistical Significance *(Pending Role 2 PR)*

- **Observation:** _[Summarize whether User-KNN, Item-KNN, and Biased SVD outperform Popularity and Bias Baselines on both rating error (`RMSE`/`MAE`) and top-10 ranking (`NDCG@10`), and which CF family wins.]_
- **Evidence:** _[Fill from final `results/model_comparison.csv` and `02_significance_bootstrap_ci.png`: e.g., `Model X` achieves `RMSE = [TBD]` vs Popularity `[TBD]` and `NDCG@10 = [TBD]` vs `[TBD]`, with paired bootstrap 95% CI `[low, high]` and Wilcoxon `p = [TBD]` over `n = [TBD]` evaluated users.]_
- **Actionable Consequence:** _[Recommend which CF model serves as the primary backbone for the Hybrid recommender and default deployed model in `app/pages/2_Recommend.py`, balancing accuracy, inference latency, and artifact size (< 20 MB).]_

---

## Insight 5 — Hybrid Blending & Diversity Re-Ranking Trade-Off *(Pending Role 3 PR)*

- **Observation:** _[Quantify how blending CF + TF-IDF Content and applying MMR diversity re-ranking shifts the Pareto frontier between `NDCG@10` and `Coverage` / `Diversity` / `Novelty`.]_
- **Evidence:** _[Fill from `results/experiments.csv`, `results/model_comparison.csv`, and `01_validation_model_comparison.png`: exact `NDCG@10` change `Δ = [TBD]`, `Coverage` lift `[TBD] -> [TBD]`, `Diversity (ILD)` lift `[TBD] -> [TBD]`, and `Novelty` lift `[TBD] -> [TBD]`.]_
- **Actionable Consequence:** _[Specify the recommended operating point `(alpha, mmr_lambda)` for production deployment and explain how the app can expose a diversity slider or preset for discovery-oriented users.]_

---

## Insight 6 — Cold-Start Crossover Point Across User History Length & Cold Items *(Pending Roles 3 & 4 PRs)*

- **Observation:** _[Identify the exact profile size `n* ∈ {0, 1, 3, 5, 10, 20}` where Collaborative Filtering overtakes Content-Based / `ClusterColdStart` / Popularity, and report whether `ClusterColdStart` beats Popularity for sparse users.]_
- **Evidence:** _[Fill from `05_user_cold_start_curve.png` and `item_cold_df` in `notebooks/06_evaluation.ipynb`: exact `NDCG@10` at `n = 0, 1, 3, 5, 10, 20` and cold-item (`< 5` training ratings) `RMSE`, `cold_exposure@10`, and `cold_Recall@10`.]_
- **Actionable Consequence:** _[Set the switching threshold `min_ratings_for_cf` in the Hybrid router and `app/pages/2_Recommend.py` directly from the empirical crossover point `n*`, rather than an arbitrary heuristic.]_

---

## Insight 7 — Slice-Based Error & `NDCG@10 = 0` Failure Modes *(Finalize on Best Model)*

- **Observation:** _[Identify which user quartiles, item popularity quartiles, true ratings (1–5), and genres drive the largest residuals, and characterize the cohort of users receiving `NDCG@10 = 0`.]_
- **Evidence:** _[Fill from `03_error_slicing_diagnostics.png`, `worst_20`, and `zero_ndcg_users` in `notebooks/06_evaluation.ipynb`: exact `RMSE` on 1-star vs 4-star ratings, `Q1` vs `Q4` popularity RMSE, worst genre RMSE, and exact share `%` of evaluated users with `NDCG@10 == 0`.]_
- **Actionable Consequence:** _[Translate top error modes into concrete model and UX safeguards — e.g., displaying confidence badges on low-support movies (`< 5` ratings), avoiding over-confident extreme predictions, and prioritizing richer item metadata in future iterations.]_
