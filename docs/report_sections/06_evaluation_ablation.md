# 6. Comprehensive Evaluation, Significance, Error Analysis & Cold-Start Study (Role 5)

**Owner:** Role 5 (Evaluation, Experimental Design & Final Report Lead)  
**Notebook:** `notebooks/06_evaluation.ipynb`  
**Protocol:** Chronological per-user split (`70% train / 10% val / 20% test`; `69,963 / 10,037 / 20,000` ratings), `SEED = 42`, binary relevance `rating >= 4`, cutoffs `K ∈ {5, 10, 20}` (headline `K = 10`). All hyperparameters were frozen strictly on `train -> val` (`results/best_params.json`, `results/experiments.csv`), and all 9 models were refit on `train + val` (`80,000` ratings) and evaluated **once** on the held-out `test.parquet` split.

---

## 6.1 Final Held-Out Test Comparison (`results/model_comparison.csv`)

Evaluated across **20,000 held-out test ratings** and **906 test users** with at least one relevant (`rating >= 4`) held-out movie:

| Model | Test RMSE | Test MAE | Precision@10 | Recall@10 | HitRate@10 | NDCG@10 | MAP@10 | Coverage | Diversity | Novelty | Personalisation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Most-Rated Baseline** | 1.0750 | 0.8603 | **0.0726** | **0.0724** | **0.4183** | **0.0910** | 0.0427 | 4.28% | 0.7490 | 1.2983 | 0.5667 |
| **Audience Segment (Cluster Cold-Start)** | 1.1699 | 0.9634 | 0.0698 | 0.0645 | 0.3720 | 0.0904 | **0.0449** | 6.48% | 0.6409 | 1.9950 | 0.6995 |
| **Popularity Baseline (Bayesian WR, m=500)** | 1.0750 | 0.8603 | 0.0702 | 0.0588 | 0.3753 | 0.0866 | 0.0416 | 4.10% | 0.6469 | 1.7570 | 0.4832 |
| **Hybrid Recommender (Item-KNN + Content)** | 1.0576 | 0.8453 | 0.0639 | 0.0580 | 0.3664 | **0.0802** | 0.0375 | **21.34%** | 0.4718 | 2.3479 | **0.8089** |
| **Content-Based (Genres + Decade + Prior)** | 1.1075 | 0.8855 | 0.0609 | 0.0552 | 0.3576 | 0.0772 | 0.0360 | 23.66% | 0.4556 | 2.3990 | 0.8275 |
| **Bias Baseline ($\mu + b_u + b_i$)** | 0.9989 | 0.7955 | 0.0482 | 0.0437 | 0.3013 | 0.0514 | 0.0213 | 3.39% | **0.7574** | 2.3308 | 0.3758 |
| **Matrix Factorization (Biased SVD)** | **0.9683** | 0.7671 | 0.0340 | 0.0315 | 0.2384 | 0.0398 | 0.0163 | 13.67% | 0.6649 | 4.5455 | 0.6757 |
| **Item-Based CF (Residual Item-KNN)** | 0.9744 | **0.7665** | 0.0353 | 0.0244 | 0.2163 | 0.0381 | 0.0158 | **46.25%** | 0.7419 | 4.9134 | **0.8723** |
| **User-Based CF (User-KNN)** | 0.9878 | 0.7756 | 0.0077 | 0.0067 | 0.0585 | 0.0120 | 0.0055 | 19.08% | 0.6266 | **7.5836** | 0.7836 |

![Held-out test model comparison](../figures/evaluation/01b_test_model_comparison.png)

### Key Takeaways
1. **Rating accuracy vs. Top-N ranking diverge sharply:** `Matrix Factorization (Biased SVD)` wins held-out rating prediction (**RMSE = 0.9683**, `−0.1067` better than Popularity's `1.0750`), closely followed by residual `Item-KNN` (**RMSE = 0.9744**, best **MAE = 0.7665**). Yet pure explicit-rating CF models score poorly on full-catalogue Top-10 ranking (`NDCG@10 = 0.0398` for MF, `0.0381` for Item-KNN) because minimizing squared error on *observed* ratings rewards low-support 5-star niche movies when ranking all ~1,600 unseen items.
2. **Why Hybrid (`Item-KNN + Content`, $\alpha = 0.2$) is the best personalized recommender:** Among personalized models, `Hybrid` achieves the highest `NDCG@10` (**0.0802**), `HitRate@10` (**0.3664**), and `MAP@10` (**0.0375**) while covering **21.34%** of the catalogue (**5.0×** `Most-Rated`'s `4.28%`) with **0.8089** personalisation (vs `0.5667` for `Most-Rated`).
3. **Why non-personalized head baselines score high on offline `NDCG@10`:** Because the top 10% of movies hold 42.7% of all ratings in MovieLens 100K, recommending the most-rated blockbusters (`Most-Rated`, `0.0910`) or segment-specific blockbusters (`Cluster Cold-Start`, `0.0904`, best `MAP@10 = 0.0449`) maximizes offline hits at the cost of recommending only `69–109` unique movies out of `1,682`.

### Relevance-Threshold Sensitivity Check (`results/threshold_sensitivity.csv`)

To verify that model conclusions are not an artifact of the binary relevance cutoff `rating >= 4`, we re-evaluated held-out test `NDCG@10` across `rating >= 3` (`938` users), `rating >= 4` (`906` users), and `rating >= 5` (`702` users):

| Model | `NDCG@10` (`rating >= 3`) | `NDCG@10` (`rating >= 4`, headline) | `NDCG@10` (`rating >= 5`, 5★ only) |
| :--- | ---: | ---: | ---: |
| **Audience Segment (Cluster Cold-Start)** | 0.0925 | 0.0904 | **0.0970** |
| **Popularity Baseline (Bayesian WR, m=500)** | 0.0906 | 0.0866 | 0.0935 |
| **Hybrid Recommender (Item-KNN + Content)** | 0.0817 | 0.0802 | **0.0903** |
| **Most-Rated Baseline** | **0.1039** | **0.0910** | 0.0865 |
| **Content-Based (Genres + Decade + Prior)** | 0.0795 | 0.0772 | 0.0849 |
| **Matrix Factorization (Biased SVD)** | 0.0382 | 0.0398 | 0.0466 |
| **Item-Based CF (Residual Item-KNN)** | 0.0377 | 0.0381 | 0.0416 |

**Finding:** Raising the bar to strict 5-star favorites (`rating >= 5`) flips the top of the leaderboard: **`Hybrid` (`0.0903`) overtakes `Most-Rated` (`0.0865`)** on both `NDCG@10` and `HitRate@10` (`0.3177` vs `0.3148`), because `Most-Rated` surfaces frequently watched 3-star blockbusters whereas `Hybrid`, `Cluster Cold-Start` (`0.0970`), and `Popularity (WR)` (`0.0935`) rank genuinely beloved 5-star titles higher. The relative ordering among personalized models (`Hybrid > Content-Based > MF ≈ Item-KNN`) is invariant across all three thresholds.

---

## 6.2 Statistical Significance (`results/significance_tests.csv`)

Paired bootstrap (`2,000` resamples, `SEED = 42`) and Wilcoxon signed-rank tests across all `906` test users on `NDCG@10`:

| Model A | Model B | Mean A | Mean B | $\Delta$ (A − B) | 95% Bootstrap CI | Bootstrap $p$ | Wilcoxon $p$ | Significant? |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `Hybrid` | `Content-Based` | 0.0802 | 0.0772 | **+0.0030** | `[+0.0012, +0.0048]` | **0.0020** | **0.0002** | **Yes** |
| `Hybrid` | `Item-KNN` | 0.0802 | 0.0381 | **+0.0420** | `[+0.0343, +0.0497]` | **0.0005** | **<0.0001** | **Yes** |
| `Hybrid` | `Most-Rated` | 0.0802 | 0.0910 | −0.0108 | `[−0.0210, −0.0006]` | 0.0385 | 0.0166 | Yes |
| `Matrix Factorization` | `Item-KNN` | 0.0398 | 0.0381 | +0.0016 | `[−0.0038, +0.0070]` | 0.5477 | 0.8229 | No |
| `Cluster Cold-Start` | `Popularity (WR)` | 0.0904 | 0.0866 | +0.0038 | `[−0.0029, +0.0105]` | 0.2689 | 0.3747 | No |

![Paired bootstrap 95% CI across key model pairs](../figures/evaluation/02_significance_bootstrap_ci.png)

- `Hybrid` delivers a **statistically significant** `NDCG@10` improvement over **both** of its constituent models: **+0.0030** over `Content-Based` ($p = 0.0020$ bootstrap, $p = 0.0002$ Wilcoxon) and **+0.0420** over `Item-KNN` ($p = 0.0005$).
- `Matrix Factorization` and `Item-KNN` are statistically indistinguishable on `NDCG@10` ($p = 0.5477$), confirming that both suffer from the same explicit-rating-to-ranking mismatch.

---

## 6.3 Residual & Slice-Based Error Analysis (`results/error_analysis.csv`)

Diagnosed on the best rating model (`Matrix Factorization`, Test RMSE = `0.9683`) across all `20,000` held-out test ratings:

- **Systematic positive drift bias:** Mean residual (`pred − true`) is **`+0.0664` stars**, directly reflecting the chronological rating drop from `3.60` (`train`) to `3.33` (`test`).
- **By true rating (1–5):** Extreme ratings dominate squared error — **1-star** ratings have `RMSE = 1.8262` (`bias = +1.7106`, $n = 1{,}756$) and **5-star** ratings have `RMSE = 1.1862` (`bias = -1.0785`, $n = 3{,}511$), whereas **3-star** (`RMSE = 0.5609`) and **4-star** (`RMSE = 0.6188`) are predicted accurately.
- **By user activity quartile:** RMSE improves monotonically with history length: `Q1` (least active) **`1.0821`** → `Q2` **`0.9917`** → `Q3` **`0.9789`** → `Q4` (most active) **`0.9472`** (`−0.135` RMSE).
- **By item popularity quartile:** RMSE drops sharply with rating support: `Q1` (rarest items) **`1.2116`** (`bias = +0.4821`) → `Q2` **`1.0716`** → `Q3` **`0.9877`** → `Q4` (most popular) **`0.9211`** (`bias = +0.0036`; `−0.291` RMSE).
- **By genre:** Hardest genres are `Documentary` (`RMSE = 1.1412`, $n = 129$), `Horror` (`1.0325`), and `Musical` (`1.0104`); easiest are `Film-Noir` (`0.7549`), `Western` (`0.8583`), and `Mystery` (`0.9320`).
- **Zero-NDCG@10 cohort (`Hybrid`):** **574 / 906 users (`63.4%`)** receive `NDCG@10 == 0` on held-out test (corresponding to `HitRate@10 = 36.6%`), primarily users with very few relevant test items or niche late-session tastes.

![Test error slicing diagnostics](../figures/evaluation/03_error_slicing_diagnostics.png)

---

## 6.4 Popularity-Bias Audit (`results/popularity_bias.csv`)

| Model | Mean Rec Train Ratings | Median Rec Train Ratings | Share Top-10% Head | Share Long-Tail (<5) | Unique Movies Recommended |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Most-Rated Baseline` | 389.61 | 378.0 | **100.0%** | 0.00% | 72 |
| `Popularity (Bayesian WR)` | 292.76 | 258.0 | **98.7%** | 0.00% | 69 |
| `Cluster Cold-Start` | 255.95 | 239.0 | 90.4% | 0.00% | 109 |
| `Hybrid (Item-KNN + Content)` | 220.42 | 217.0 | 80.7% | 0.90% | **359** |
| `Content-Based` | 218.07 | 213.0 | 80.0% | 1.28% | 398 |
| `Bias Baseline` | 212.28 | 222.0 | 74.0% | 0.00% | 57 |
| `Matrix Factorization` | 117.54 | 96.0 | 38.4% | 18.40% | 230 |
| `Item-KNN (Residual)` | 109.56 | 96.0 | 36.2% | 28.43% | **778** |
| `User-KNN` | 28.98 | 4.0 | 8.1% | 64.29% | 321 |

![Popularity bias audit](../figures/evaluation/04_popularity_bias_check.png)

`Most-Rated` and `Popularity` place **98.7%–100.0%** of all Top-10 slots into the top-10% head and expose **0%** of the long tail (`< 5` ratings). `Hybrid` cuts head concentration to `80.7%` and expands unique recommendations **5×** (to `359` movies), while `Item-KNN` exposes `778` unique movies (`28.4%` long-tail).

---

## 6.5 Cold-Start Study (`results/cold_start_curves.csv` & `results/item_cold_start.csv`)

### User Cold-Start (5-Fold, 200 Users, Validation `NDCG@10`)

| Known Ratings `n` | `Most-Rated` | `Popularity (WR)` | `Hybrid (Switching)` | `Content-Based` | `Cluster Cold-Start` | `Matrix Factorization` | `Item-KNN` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | 0.0607 | 0.0544 | **0.0544** | **0.0544** | 0.0000 | 0.0115 | 0.0321 |
| **1** | 0.0607 | 0.0544 | **0.0544** | **0.0544** | 0.0375 | 0.0113 | 0.0300 |
| **3** | 0.0607 | 0.0544 | **0.0409** | **0.0409** | 0.0375 | 0.0142 | 0.0261 |
| **5** | 0.0607 | 0.0544 | **0.0376** | **0.0376** | 0.0377 | 0.0156 | 0.0211 |
| **10** | 0.0607 | 0.0544 | **0.0412** | 0.0402 | 0.0383 | 0.0231 | 0.0120 |
| **20** | 0.0607 | 0.0544 | **0.0510** | **0.0512** | 0.0428 | 0.0233 | 0.0153 |

![User cold-start curve across all model families](../figures/evaluation/05_user_cold_start_curve.png)

- Below `n = 10` ratings, `Hybrid` switches cleanly to `Content-Based`, avoiding the severe cold-start drop of pure CF (`MF = 0.0113–0.0156`, `Item-KNN = 0.0211–0.0321`). At `n = 10`, switching turns on the weighted blend and immediately beats pure `Content-Based` (`0.0412` vs `0.0402`).
- **Why `Item-KNN` drops monotonically from `n = 0` (`0.0321`) to `n = 10` (`0.0120`):** At `n = 0`, `Item-KNN` has no rated items to form neighbour residuals and falls back cleanly to `BiasBaseline` (which ranks globally well-rated movies higher). As `1–10` sparse ratings are revealed, un-smoothed high-residual neighbours push niche, low-support movies to the top of the Top-10 list — items that rarely appear in the user's held-out validation set — illustrating why explicit-rating CF needs content/popularity blending (`Hybrid`) during cold-start.
- `Cluster Cold-Start` rises smoothly from `0.0375` (`n = 1`) to `0.0428` (`n = 20`) once at least one rating or genre preference is supplied.

### Item Cold-Start (`< 5` Train+Val Ratings on Held-Out Test)

- `Hybrid` achieves the **lowest cold-item RMSE (`1.1624`)** and **lowest zero-shot RMSE (`1.2757`)** across all 9 models (beating `Popularity`'s `1.4971` / `1.7837` and `Matrix Factorization`'s `1.2067` / `1.4266`), because its content-based component generalizes to items with zero or sparse collaborative history.
