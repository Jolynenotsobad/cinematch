# Actionable Insights & Reflection Log — CineMatch (Role 5)

**Owner:** Role 5 (Evaluation & Reflection Lead)  
**Format Requirement:** Every insight follows **`Observation -> Evidence (exact metric / figure) -> Actionable Consequence`**.  
**Protocol:** Chronological per-user split (`70% train / 10% val / 20% test`), `SEED = 42`, relevance `rating >= 4`, headline cutoff `K = 10`.

---

## Insight 1 — Chronological Rating Drift Creates Systematic Over-Prediction Bias

- **Observation:** User ratings decline steadily over the course of each user's chronological history, causing models fitted on earlier ratings to systematically over-predict held-out future ratings.
- **Evidence:** Across the chronological split (`docs/report_sections/01_data_eda.md`, `docs/figures/eda/15_rating_drift.png`), mean rating drops from **3.60** on `train` (69,963 ratings) to **3.42** on `val` (10,037 ratings) and **3.33** on `test` (20,000 ratings) — a **−0.27 star** shift. On held-out test residuals (`notebooks/06_evaluation.ipynb`, `docs/figures/evaluation/03_error_slicing_diagnostics.png`), even our best rating model (`Matrix Factorization`, Test `RMSE = 0.9683`) retains a positive mean residual bias of **`+0.0664` stars** (with `bias = +0.4821` on `Q1` rare movies and `+1.7106` on 1-star ratings).
- **Actionable Consequence:** (1) Retain the chronological split rather than a random split so offline RMSE reflects real future-session difficulty; (2) test temporal/recency-weighted user biases (`timeSVD++`) in future iterations to remove drift bias; and (3) evaluate ranking metrics (`NDCG@10`, `MAP@10`) jointly with `RMSE`, since a global downward shift penalizes squared error more severely than relative item ordering.

---

## Insight 2 — Extreme Long-Tail Popularity Skew Causes Baselines to Starve 95%+ of the Catalogue

- **Observation:** MovieLens 100K exhibits severe head-item concentration, so non-personalized popularity baselines achieve near-zero catalogue coverage and zero exposure for long-tail movies despite strong offline `NDCG@10`.
- **Evidence:** The top **10%** of movies capture **42.7%** of all 100,000 ratings, while **333 of 1,682 movies (19.8%)** have fewer than 5 ratings and **107 movies** have zero training ratings (`docs/figures/eda/03_ratings_per_movie.png`). On held-out test (`results/model_comparison.csv`, `results/popularity_bias.csv`, `docs/figures/evaluation/04_popularity_bias_check.png`), `Most-Rated Baseline` (`NDCG@10 = 0.0910`) and `Popularity (Bayesian WR, m=500)` (`0.0866`) place **100.0%** and **98.7%** of all Top-10 slots in the top-10% head (`Coverage = 4.28%` and `4.10%`, `Personalisation = 0.5667` and `0.4832`, `cold_exposure@10 = 0.0000`).
- **Actionable Consequence:** (1) Never judge a recommender on offline `NDCG@10` alone — report `Coverage`, `Diversity`, `Novelty`, and `Personalisation` side by side; (2) keep `Popularity (m=500)` and `Most-Rated` strictly as reference baselines, not production defaults; and (3) deploy `Hybrid` + MMR diversity re-ranking (`λ = 0.5`) to deliver **5×** higher catalogue coverage (`21.34%`) and high personalisation (`0.8089`).

---

## Insight 3 — Sparse Matrix & Coarse Genre Metadata Limit Single-Signal Models

- **Observation:** The interaction matrix is 93.7% sparse while half of the catalogue carries only a single coarse genre tag, creating complementary failure modes for pure collaborative filtering and pure content-based filtering.
- **Evidence:** Matrix sparsity is **93.7%** across 943 users × 1,682 movies, and **49.5%** of movies have only one genre flag with genre means spanning only **~0.7 stars** (Fantasy **3.22** to Film-Noir **3.92**; `docs/figures/eda/06_rating_per_genre.png`). Consequently, pure `Content-Based` without a popularity prior scores only `0.0253` validation `NDCG@10` (`0.0540` with `bayes_m = 500`, `0.0772` on test), while pure `User-KNN` (`0.0120` test `NDCG@10`) suffers from sparse user overlaps.
- **Actionable Consequence:** (1) Collaborative models use **mean-centering / residualization** and **similarity shrinkage**; (2) content models combine **genre + decade** vectors with deterministic Bayesian-prior tie-breaking; and (3) a **weighted/switching Hybrid** structurally outperforms both single-signal families.

---

## Insight 4 — Explicit-Rating CF Wins RMSE (`0.9683`) but Trails on Full-Catalogue Top-10 Ranking

- **Observation:** Collaborative filtering dramatically outperforms popularity baselines on rating prediction (`RMSE`/`MAE`), with `Matrix Factorization (Biased SVD)` winning overall, yet pure explicit-rating CF trails `Content-Based` and `Hybrid` on Top-10 ranking (`NDCG@10`).
- **Evidence:** On held-out test (`results/model_comparison.csv`, `docs/figures/evaluation/01b_test_model_comparison.png`), `Matrix Factorization` achieves **RMSE = 0.9683** (`−0.1067` vs Popularity's `1.0750`) and residual `Item-KNN` achieves **RMSE = 0.9744** (best **MAE = 0.7665**). However, on full-catalogue Top-10 ranking, `Matrix Factorization` (`NDCG@10 = 0.0398`) and `Item-KNN` (`0.0381`) are statistically indistinguishable ($p = 0.5477$) and significantly trail `Hybrid` (`0.0802`, $\Delta = +0.0420$, 95% CI `[+0.0343, +0.0497]`, $p = 0.0005$; `results/significance_tests.csv`). Both CF models expose `18.4%–28.4%` long-tail items (`< 5` ratings) whose high predicted ratings rarely appear in held-out test sets.
- **Actionable Consequence:** (1) Use `Matrix Factorization` / `Item-KNN` for rating estimation and as the CF backbone of the Hybrid; (2) never deploy raw explicit-rating CF for Top-N ranking without blending a popularity/content prior; and (3) in future work, train a pairwise ranking loss (BPR-MF / Implicit ALS) directly aligned with `NDCG@10`.

---

## Insight 5 — Hybrid Blending + MMR Re-Ranking Dominates the Accuracy–Discovery Frontier

- **Observation:** Blending residual `Item-KNN` with `Content-Based` ($\alpha = 0.2$, `minmax`) produces a statistically significant `NDCG@10` lift over both parent models, and applying MMR ($\lambda = 0.5$) boosts intra-list diversity by ~40% with zero accuracy penalty.
- **Evidence:** On held-out test (`results/significance_tests.csv`), `Hybrid` achieves **`NDCG@10 = 0.0802`** vs `Content-Based` **`0.0772`** ($\Delta = +0.0030$, 95% CI `[+0.0012, +0.0048]`, bootstrap $p = 0.0020$, Wilcoxon $p = 0.0002$) and `Item-KNN` **`0.0381`** ($\Delta = +0.0420$, $p = 0.0005$), while delivering **21.34%** catalogue coverage (**5×** `Most-Rated`) and **0.8089** personalisation. On validation (`results/hybrid_mmr_tradeoff.csv`), applying `mmr_rerank()` at $\lambda = 0.5$ raises `NDCG@10` (`0.0550 -> 0.0560`) and `HitRate@10` (`0.2546 -> 0.2627`) while lifting `Diversity@10` by **+39.6%** (`0.4767 -> 0.6653`).
- **Actionable Consequence:** Deploy `Hybrid (Item-KNN + Content, α = 0.2, switching_threshold = 10)` as the default recommender in `app/pages/2_Recommend.py`, with the interactive What-If $\alpha$ and genre sliders in `app/pages/5_What_If.py` exposing the relevance–discovery trade-off transparently.

---

## Insight 6 — Empirical Cold-Start Crossover Justifies Switching at `n = 10` Ratings

- **Observation:** Pure collaborative filtering collapses for sparse users (`n < 10` ratings), whereas switching to `Content-Based` below 10 ratings preserves cold-start accuracy and `Hybrid` wins cold-item and zero-shot rating RMSE across all 9 models.
- **Evidence:** In the 5-fold user cold-start study (`results/cold_start_curves.csv`, `docs/figures/evaluation/05_user_cold_start_curve.png`), `Hybrid` matches `Content-Based` at `n = 0, 1, 3, 5` (`NDCG@10 = 0.0544, 0.0544, 0.0409, 0.0376` vs `MF = 0.0115–0.0156` and `Item-KNN = 0.0211–0.0321`), and once switching activates at **`n = 10`**, `Hybrid` overtakes `Content-Based` (`0.0412` vs `0.0402`). On item cold-start (`results/item_cold_start.csv`), `Hybrid` achieves the **lowest cold-item RMSE (`1.1624`)** and **lowest zero-shot RMSE (`1.2757`)** of all 9 models (vs Popularity `1.4971 / 1.7837` and MF `1.2067 / 1.4266`). `Cluster Cold-Start` also achieves **`0.0904`** test `NDCG@10` (best `MAP@10 = 0.0449`) for genre-only onboarding.
- **Actionable Consequence:** Keep `switching_threshold = 10` in `HybridRecommender` and offer `ClusterColdStart` as the default genre-onboarding strategy in `app/pages/2_Recommend.py` and `app/pages/3_Audience_Segments.py`.

---

## Insight 7 — Extreme Ratings, Rare Items & Low-Activity Users Drive Prediction Errors

- **Observation:** Rating errors concentrate heavily on 1-star and 5-star extremes, rare movies (`Q1` popularity), low-activity users (`Q1`), and niche genres (`Documentary`, `Horror`), while 63.4% of test users have `NDCG@10 == 0` under Top-10 evaluation.
- **Evidence:** On held-out test (`results/error_analysis.csv`, `docs/figures/evaluation/03_error_slicing_diagnostics.png`), `Matrix Factorization` RMSE is **1.8262** on 1-star ratings and **1.1862** on 5-star ratings vs **0.5609** on 3-star ratings; **1.2116** on `Q1` rare items vs **0.9211** on `Q4` popular items (`−0.291` RMSE); **1.0821** on `Q1` sparse users vs **0.9472** on `Q4` power users (`−0.135` RMSE); and worst on `Documentary` (**1.1412**) and `Horror` (**1.0325**) vs `Film-Noir` (**0.7549**). Under `Hybrid`, **574 / 906 test users (`63.4%`)** receive `NDCG@10 == 0`.
- **Actionable Consequence:** (1) Display rating-count confidence context alongside recommendations so users recognize low-support items; (2) prioritize richer semantic item embeddings (plot/cast via TMDB + sentence-transformers) to shrink cold-item error; and (3) adopt pairwise implicit ranking objectives to reduce the zero-hit user cohort.
