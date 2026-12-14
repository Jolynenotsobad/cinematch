# 4. Feature Engineering, Content-Based, Diversity & What-If (Role 3)

## 4.1 Feature Engineering (`src/features.py`)

All rating-derived statistics are computed strictly on the training split (`69,963` ratings, `943` users, `1,575` rated movies out of `1,682` total catalogue movies; `107` movies are unseen in `train`). Metadata attributes (19 genre flags, release year, decade) are computed from `u.item`, with the single missing release date median-imputed.

- **Item feature table (`1,682 × 47`):** multi-hot genres (`19`), TF-IDF weighted genres (`IDF = log(N / (1 + df))`, `19`), `n_genres`, `release_year`, `decade`, plus train-only `n_ratings`, `log_n_ratings`, `mean_rating`, `std_rating`, `share_high`, and Bayesian `bayes_score`. Unseen movies receive `NaN` for rating-derived features and fall back to the global mean (`C`) for `bayes_score`.
- **User feature table (`943 × 46`):** `n_ratings`, `log_n_ratings`, `mean_rating`, `std_rating`, `share_high`, `19` genre exposure shares (`genre_share_*`), `19` genre preference deviations (`genre_mean_dev_*`), Shannon `genre_entropy` (mean `3.305` bits), `time_span_days` (median `0.020` days), and `ratings_per_day`. Demographics are excluded from recommendation inputs.
- **Redundancy check (`|r| > 0.9`):** only two user-feature pairs exceed `0.9`: `mean_rating ↔ share_high` (`r = 0.9449`) and `n_ratings ↔ log_n_ratings` (`r = 0.9113`). Zero features have near-zero variance.

---

## 4.2 Ranking Baselines: Bayesian Popularity Threshold `m`

We compared `MostRatedRecommender` against `PopularityRecommender(m)` on validation (`868` users with ≥ 1 relevant validation item, `rating >= 4`):

| Model | `m` | Validation NDCG@10 | Recall@10 | HitRate@10 | Diversity@10 | Unique Movies |
|---|---:|---:|---:|---:|---:|---:|
| `most_rated` | — | **0.0640** | **0.0803** | **0.2800** | 0.7511 | 66 |
| `popularity_bayes` | 0 | 0.0000 | 0.0000 | 0.0000 | 0.8557 | 11 |
| `popularity_bayes` | 25 | 0.0382 | 0.0485 | 0.2074 | 0.7418 | 57 |
| `popularity_bayes` | 100 | 0.0483 | 0.0551 | 0.2385 | 0.7110 | 62 |
| `popularity_bayes` | 500 | **0.0603** | **0.0651** | **0.2592** | 0.6429 | 65 |

![Popularity baseline tuning](../figures/content_hybrid/01_popularity_m_tuning.png)

At `m = 0`, unsmoothed item means recommend obscure movies with 1–2 five-star ratings (`NDCG@10 = 0.0000`). Increasing `m` shrinks noisy means toward the global average, raising `NDCG@10` monotonically to `0.0603` at `m = 500`.

---

## 4.3 Content-Based Recommender & Feature-Set Comparison

For each user, `ContentBased` constructs an L2-normalised profile `profile(u) = sum((r - mean_u) * item_vec)` so liked movies add to the profile and disliked movies subtract from it. Scores are cosine similarities, with exact ties (common because many movies share identical genre vectors) broken deterministically by `(score desc, bayes_score desc, movie_id asc)`. Users with constant or empty ratings produce a zero profile and fall back cleanly to Bayesian popularity.

Validation comparison across feature sets A–E (`868` users):

| Feature Set | Validation NDCG@10 | Recall@10 | HitRate@10 | Diversity@10 | Unique Movies |
|---|---:|---:|---:|---:|---:|
| Set A: Genre multi-hot (19) | 0.0199 | 0.0214 | 0.1141 | 0.1113 | 739 |
| Set B: Genre + decade | **0.0253** | 0.0277 | 0.1325 | 0.2249 | 811 |
| Set C: TF-IDF genres | 0.0228 | **0.0282** | 0.1233 | 0.1202 | 741 |
| Set D1: TF-IDF + SVD (`k = 5`) | 0.0126 | 0.0165 | 0.0703 | 0.1985 | 668 |
| Set D2: TF-IDF + SVD (`k = 10`) | 0.0204 | 0.0223 | 0.0956 | 0.1608 | 755 |
| Set E: `genre_decade` + Bayes prior (`0.5`) | **0.0540** | **0.0558** | **0.2419** | **0.4645** | 385 |

![Content feature-set comparison](../figures/content_hybrid/02_feature_set_comparison.png)

- **Pure content (A–D):** TF-IDF (`0.0228`) beats raw multi-hot (`0.0199`), and adding release decade (Set B, `0.0253`) wins overall while also doubling intra-list diversity (`0.2249` vs `0.1113`). Truncated SVD (`k=5, 10`) loses accuracy because 19 genres are already compact.
- **Adding Bayesian popularity prior (Set E):** Blending `genre_decade` cosine similarity with normalised `bayes_score` (`prior_weight = 0.5`) lifts `NDCG@10` from `0.0253` to `0.0540` while recommending `385` distinct movies across users (nearly 6× the catalogue coverage of the popularity baselines).

---

## 4.4 Diversity & MMR Re-Ranking

Intra-list diversity is measured as `1 - mean pairwise cosine genre similarity` over the Top-10 list. We applied Maximal Marginal Relevance (`mmr_rerank`) to the top-50 candidates from Set E:

| `lambda` | Validation NDCG@10 | Recall@10 | HitRate@10 | Diversity@10 |
|---:|---:|---:|---:|---:|
| 1.0 (pure relevance) | 0.0540 | 0.0558 | 0.2419 | 0.4645 |
| 0.8 | 0.0543 | 0.0569 | 0.2500 | 0.5145 |
| **0.5 (recommended)** | **0.0546** | **0.0575** | **0.2581** | **0.6354** |
| 0.3 | 0.0521 | 0.0527 | 0.2465 | 0.6858 |
| 0.0 (max diversity) | 0.0506 | 0.0510 | 0.2431 | 0.7005 |

![MMR accuracy vs diversity trade-off](../figures/content_hybrid/03_mmr_tradeoff.png)

At `lambda = 0.5`, intra-list diversity increases by **+36.8%** (`0.4645 → 0.6354`) with **no accuracy loss** (`NDCG@10` edges up slightly from `0.0540` to `0.0546`, `HitRate@10` from `0.2419` to `0.2581`), because breaking genre-monoculture lists avoids wasting all 10 slots on near-duplicate genre vectors.

---

## 4.5 Hybrid Recommender (`HybridRecommender`) — Phase 4 Results

`src/content_hybrid.py` implements both required hybrid strategies:
1. **Weighted blend:** `score = α · norm(CF) + (1 − α) · norm(content)` with per-user `minmax` or `zscore` normalisation over the full unseen catalogue.
2. **Switching hybrid:** uses `ContentBased` for users/profiles with `< 10` training ratings and switches to the weighted hybrid once `>= 10` ratings exist.

### Validation `α` Sweep (`0.0` to `1.0`, `results/hybrid_tuning.csv`)
We tuned `α` on validation (`868` users, `test` untouched) combining Role 2's best CF/MF models (`MatrixFactorization` and residual `ItemKNN`) with `ContentBased` (Set E):

| CF Backbone | Normalisation | `α` | Val RMSE | Val MAE | Val NDCG@10 | HitRate@10 | Coverage | Diversity | Personalisation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure `ContentBased` | — | 0.0 | 1.0706 | 0.8505 | 0.0540 | 0.2419 | 23.19% | 0.4648 | 0.8270 |
| **`ItemKNN` (residual)** | **`minmax`** | **0.2** | 1.0251 | 0.8138 | **0.0550** | **0.2546** | **22.47%** | 0.4772 | 0.8070 |
| `ItemKNN` (residual) | `zscore` | 0.2 | 1.0251 | 0.8138 | **0.0551** | 0.2523 | 22.00% | 0.4751 | 0.8111 |
| `MatrixFactorization` | `zscore` | 0.2 | 1.0230 | 0.8134 | 0.0548 | 0.2488 | 20.21% | 0.4771 | 0.8076 |
| `MatrixFactorization` | `zscore` | 0.6 | **0.9605** | **0.7631** | 0.0547 | 0.2419 | 15.64% | **0.5103** | 0.7661 |
| `MatrixFactorization` | `minmax` | 0.5 | 0.9717 | 0.7724 | 0.0544 | 0.2419 | 15.76% | 0.5054 | 0.7675 |

![Hybrid validation NDCG@10 and RMSE vs alpha](../figures/content_hybrid/07_hybrid_alpha_tuning.png)

- **Selected configuration:** `ItemKNN (residual) + ContentBased`, `minmax`, `α = 0.2`, `switching_threshold = 10` ties `ItemKNN + zscore` (`0.0550` vs `0.0551` `NDCG@10`) while achieving higher `HitRate@10` (`0.2546` vs `0.2523`), higher catalogue coverage (`22.47%` vs `22.00%`, nearly **6×** `MostRated`'s `3.92%`), and bounded `[0, 1]` scores that behave consistently with What-If sliders.
- **Note on RMSE vs. Ranking trade-off:** Higher `α` (e.g., `MF + Content` with `zscore, α = 0.6`) improves rating `RMSE` to `0.9605` at nearly identical `NDCG@10` (`0.0547`), showing why rating error and Top-N ranking must be evaluated jointly.

### Weighted vs. Switching Hybrid on Cold-Start (`results/hybrid_switching_cold_start.csv`)
Evaluated via Role 5's 5-fold `evaluate_user_cold_start()` (200 users, full train history excluded):

| Exposed ratings `n` | Weighted Hybrid (`α = 0.2`) | Switching Hybrid (`< 10 → Content`) | `ContentBased` only |
|---:|---:|---:|---:|
| 0 | 0.0528 | **0.0555** | 0.0555 |
| 1 | 0.0532 | **0.0555** | 0.0555 |
| 3 | 0.0373 | **0.0419** | 0.0419 |
| 5 | 0.0369 | **0.0384** | 0.0384 |
| 10 | **0.0421** | **0.0421** | 0.0413 |
| 20 | **0.0506** | **0.0506** | 0.0506 |

![Weighted vs Switching Hybrid cold-start curve](../figures/content_hybrid/08_hybrid_cold_start.png)

Switching to `ContentBased` below 10 ratings beats the pure weighted blend at every cold-start point (`n = 0, 1, 3, 5`) and matches the weighted hybrid once `n >= 10` (where both outperform `ContentBased` alone at `n = 10`).

### MMR Accuracy vs. Diversity Trade-off on the Winning Hybrid (`results/hybrid_mmr_tradeoff.csv`)
Applying `mmr_rerank()` to the top-50 hybrid candidates at `λ = 0.5` raises `NDCG@10` from **`0.0550` → `0.0560`** (`HitRate@10` from `0.2546` → `0.2627`) while boosting `Diversity@10` by **+39.6%** (`0.4767` → `0.6653`).

![Hybrid MMR accuracy vs diversity trade-off](../figures/content_hybrid/09_hybrid_mmr_tradeoff.png)

### Final Artifacts (`train + val` Refit) & Held-Out Test Verification
Both `artifacts/content_based.joblib` (`0.24 MB`) and `artifacts/hybrid.joblib` (`7.40 MB`) are refit on `train + val` (`80,000` ratings; `test` untouched), saved via `save_model_artifact(..., fit_split="train_val")`, logged in `results/experiments.csv` and `results/best_params.json`, and verified `status == "loaded"` with zero mismatches against `results/reference_predictions.csv`.

In Role 5's single-touch held-out test evaluation (`20,000` ratings, `906` test users, `results/model_comparison.csv` and `results/significance_tests.csv`):
- **`HybridRecommender` (`ItemKNN + ContentBased`, `α = 0.2`, switching `< 10`):** achieves **Test `NDCG@10 = 0.0802`**, `HitRate@10 = 0.3664`, `Coverage = 21.34%` (**5.0×** `MostRated`'s `4.28%`), and `Personalisation = 0.8089`. Paired bootstrap (`2,000` resamples) confirms statistically significant `NDCG@10` gains over **both** parent models: **+0.0030** over `ContentBased` (`0.0772`, $p = 0.0020$ bootstrap / $p = 0.0002$ Wilcoxon) and **+0.0420** over residual `ItemKNN` (`0.0381`, $p = 0.0005$).
- **Cold-item & zero-shot resilience (`results/item_cold_start.csv`):** `HybridRecommender` achieves the **lowest cold-item RMSE (`1.1624`)** and **lowest zero-shot RMSE (`1.2757`)** across all 9 models in the project.
- **Held-out test MMR post-processing check (`λ = 0.5`):** Applying `mmr_rerank()` to the top-50 `Hybrid` candidates on held-out test (`906` users) reproduces and strengthens the validation gain: `NDCG@10` rises from **`0.0802 → 0.0832`** (`+0.0030`), `HitRate@10` rises from **`0.3664 → 0.3918`** (`+2.54 pp`), and `Diversity@10` jumps **+41.8%** (`0.4718 → 0.6688`). In `app/pages/2_Recommend.py`, base `Hybrid` is served by default so UI rankings match `results/reference_predictions.csv` and `results/model_comparison.csv` 1-to-1, while `mmr_rerank()` is available as an explicit post-processing layer in `src/content_hybrid.py`.
- **Strict 5★ relevance check (`results/threshold_sensitivity.csv`):** When only 5★ favorites count as relevant (`rating >= 5`, `702` users), **`Hybrid` (`0.0903`) overtakes `MostRated` (`0.0865`)** on both `NDCG@10` and `HitRate@10` (`0.3177` vs `0.3148`), confirming that `Hybrid` prioritizes movies users genuinely love rather than raw blockbuster watch volume.

---

## 4.6 What-If Simulator Results (Bonus Task 2)

`src/whatif.py` and `app/pages/5_What_If.py` execute the real `recommend_for_profile()` twice (under `250 ms` per scenario) and report Top-K turnover (`Jaccard@10`), rank changes, score deltas, and genre-mix shifts. Four documented MovieLens 100K scenarios are detailed in `docs/whatif_scenarios.md`:
- **Scenario A (Drama fan adds five 5★ Sci-Fi classics):** `Jaccard@10 = 0.11`, 8 new / 8 dropped (`60.1 ms`).
- **Scenario B (Sci-Fi fan rerates three favourite *Star Trek* movies 5★ → 1★):** `Jaccard@10 = 0.43`, 4 new / 4 dropped (`239.7 ms`).
- **Scenario C (Cold-start user grows from 3 → 20 ratings):** `Jaccard@10 = 0.00`, 10 new / 10 dropped (`192.2 ms`).
- **Scenario D (User #196 Hybrid blend `α = 0.0 → 1.0`):** `Jaccard@10 = 0.00`, 10 new / 10 dropped (`98.8 ms`), illustrating how pure CF (`α = 1.0`) surfaces niche high-predicted-rating items while `α = 0.0` favours mainstream genre-matched classics.

*Caveat: The simulator shows how the model responds to changed inputs; it does not establish causation or what the real user would enjoy.*
