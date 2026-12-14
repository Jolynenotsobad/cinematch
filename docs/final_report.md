# CineMatch — Movie Recommendation & Audience Mining (AIE323 Final Report)

**Course:** AIE323 Data Mining — Project 5  
**Dataset:** MovieLens 100K (Harper & Konstan, 2015 — 100,000 ratings, 943 users, 1,682 movies, 93.7% sparsity)  
**Protocol:** Leak-free chronological per-user split (`70% train / 10% val / 20% test`), `SEED = 42`, relevance `rating >= 4`, headline cutoff `K = 10`.

---

## Executive Summary

CineMatch is an end-to-end movie recommendation and audience-mining platform built on MovieLens 100K by a 6-member data-mining team. Across **9 verified models** (three baselines, three collaborative-filtering models, a content-based model, a weighted/switching hybrid recommender, and a K-Means audience-segment cold-start model), evaluated once on the held-out chronological test set (**20,000 ratings**, **906 evaluated users**):

- **Best Rating Prediction:** **Matrix Factorization (Biased SVD)** achieves held-out **Test RMSE = 0.9683** (`−0.1067` vs. Popularity), followed by residual **Item-KNN** (**RMSE = 0.9744**, best **MAE = 0.7665**).
- **Best Personalized Top-10 Recommender:** **Hybrid (Residual Item-KNN + Content-Based, α = 0.2, switching < 10 ratings)** achieves **Test NDCG@10 = 0.0802** (statistically significantly beating both `Content-Based` `0.0772`, $p = 0.0020$, and `Item-KNN` `0.0381`, $p = 0.0005$), with **21.34% catalogue coverage** (**5×** `Most-Rated`), **0.8089 personalisation**, and the **lowest cold-item RMSE (`1.1624`) and zero-shot RMSE (`1.2757`)** across all 9 models. Applying **MMR diversity re-ranking (`λ = 0.5`)** lifts intra-list diversity by **+39.6%** with zero accuracy loss.
- **Audience Mining:** **K-Means (`K = 4`)** discovers 4 interpretable viewer personas (*Mystery & Horror*, *Drama & Romance*, *Animation & Children's*, *Adventure & Sci-Fi*) validated against Ward Hierarchical Clustering and PCA; **Cluster Cold-Start** achieves **Test NDCG@10 = 0.0904** (best **MAP@10 = 0.0449**) for new-user genre onboarding.
- **Production App & Bonus Features:** A 7-page **Streamlit** application (`app/app.py`) with SHA-256 split-verified `.joblib` artifacts, golden reference prediction parity (`results/reference_predictions.csv`), a **What-If Sensitivity Simulator** (Bonus 2, `< 250 ms`), and a grounded **Smart Data Mining Assistant** (Bonus 1, Gemini + entity/numeric verification + deterministic fallback), backed by **176 passing automated tests**.

---

# 1. Data Understanding, Preparation and Exploratory Analysis

## 1.1 Dataset

We use MovieLens 100K from GroupLens Research, University of Minnesota (Harper & Konstan, 2015). It holds 100,000 ratings from 943 users on 1,682 movies, collected on the MovieLens website between September 1997 and April 1998. Every user rated at least 20 movies. The dataset may not be redistributed, so the repository contains a download script instead of the data.

| File | Content | Main attributes |
|---|---|---|
| `u.data` | 100,000 ratings | user ID, movie ID, rating (ordinal, 1 to 5), timestamp |
| `u.item` | 1,682 movies | title, release date, 19 binary genre flags (multi-label) |
| `u.user` | 943 users | age (numeric), gender (binary), occupation (nominal, 21 values), zip code |

There are two targets. For rating prediction the target is the rating itself. For top-N recommendation a movie is relevant if its rating is 4 or higher, which holds for 55.4% of the ratings. Audience mining is clustering and has no target.

## 1.2 Cleaning and preparation

| Check | Rows affected | Decision |
|---|---|---|
| Duplicate (user, movie) pairs | 0 | Nothing to remove |
| Ratings outside 1 to 5, unknown IDs | 0 | Nothing to remove |
| `video_release_date` is empty | 1,682 | Drop the column |
| Missing release date | 1 | Keep the movie (ID 267), leave the date empty |
| Titles listed under two IDs | 36 IDs (18 titles) | Keep both, always join on the movie ID |
| Very active users (above Q3 + 1.5 IQR) | 42 | Keep |
| Movies with genre "unknown" | 2 | Keep, leave out of genre charts |

No rating is removed. The 42 very active users hold 17.3% of the ratings. Without them the movie averages stay almost the same (correlation 0.988 for movies with at least 20 ratings), but 105 movies would lose all their ratings. Mean-centering, shrinkage and per-user metrics control their influence instead.

Timestamps are converted to dates, and release year and decade are extracted. Genres are kept as binary flags. Age is grouped into seven ranges, gender is encoded as 0 or 1, and occupation is stored as a category. Scaling is needed only for clustering, where it is fitted on train features.

## 1.3 Split

Each user's ratings are sorted by time. The oldest 70% go to train, the next 10% to validation and the newest 20% to test, because a real system only knows the past when it recommends.

| Split | Ratings | Users | Movies | Mean rating |
|---|---|---|---|---|
| Train | 69,963 | 943 | 1,575 | 3.60 |
| Validation | 10,037 | 943 | 1,274 | 3.42 |
| Test | 20,000 | 943 | 1,506 | 3.33 |

No (user, movie) pair appears in two splits. 107 movies have no training rating, and 120 test ratings are on them, so the models need a fallback for new movies.

## 1.4 Exploratory findings

**Ratings are skewed to the positive side.** 82.5% of the ratings are 3 or higher and the mean is 3.53. A constant guess already looks reasonable on RMSE, so every model is compared with mean baselines.

![Rating distribution](figures/eda/01_rating_distribution.png)

**Popularity follows a long tail.** The top 10% of movies hold 42.7% of the ratings, while 333 movies have fewer than 5. All 10 movies with a perfect average have three ratings or fewer, so ranking by the raw average would be misleading.

![Ratings per movie](figures/eda/03_ratings_per_movie.png)

![Popularity and quality](figures/eda/11_popularity_vs_quality.png)

**The matrix is 93.7% empty.** The most active users and most rated movies form a dense corner (81.7% filled), but most user pairs share few movies. This supports shrinkage in the neighbourhood models and matrix factorization.

![Sparsity](figures/eda/04_sparsity.png)

**Users have personal rating scales.** User averages range from 1.49 to 4.87 and are almost unrelated to activity (Spearman -0.06). This is the reason for mean-centering.

![User average and activity](figures/eda/12_user_mean_vs_activity.png)

**Genre helps, but only a little.** Film-Noir (3.92) and War (3.82) are rated highest, Fantasy (3.22) and Horror (3.29) lowest. The range is about 0.7 stars. 49.5% of the movies have a single genre, so a genre-only model produces many ties.

![Average rating per genre](figures/eda/06_rating_per_genre.png)

**Demographics are weak predictors.** Men and women rate almost the same, and most occupation intervals overlap. One user with 737 ratings and a mean of 1.83 lowers the healthcare average from 3.27 to 2.90, which shows why groups should be compared with per-user averages.

**Later ratings are lower.** The average falls from about 3.6 in the first half of a user's history to 3.30 at the end. The movies rated last also have a lower overall average (3.34 against 3.60), so users rate the well-liked movies first. Models fitted on train will therefore tend to over-predict on test.

![Ratings along the user history](figures/eda/15_rating_drift.png)

## 1.5 Limitations of the data

- The ratings are from 1997 and 1998, and 71% of the users are men, so the sample does not represent today's viewers.
- 67.7% of the users gave all their ratings within one day. The split therefore separates parts of a session more than long-term changes in taste.
- 75.8% of the ratings share their exact second with another rating of the same user. Their real order is unknown, so ties are broken by movie ID to keep the split reproducible.

The full analysis is in `notebooks/01_eda.ipynb` (15 figures) and `notebooks/02_preprocessing.ipynb`.

**Reference:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5(4), Article 19.

---

# 2. Data Cleaning, Preprocessing & Leak-Free Split Protocol (Roles 1 & 3)

While Section 1 summarizes the exploratory findings on MovieLens 100K, all downstream models rely on a single frozen, leak-free preprocessing and splitting pipeline (`src/download_data.py`, `src/data_utils.py`, `src/make_splits.py`, and `notebooks/02_preprocessing.ipynb`):

- **Data cleaning:** Dropped the 100%-empty `video_release_date` column; median-imputed the single movie missing `release_date` (`movie_id = 267`); verified zero duplicate `(user_id, movie_id)` pairs, zero out-of-range ratings outside `[1, 5]`, and zero orphan user/movie IDs; retained all heavy-activity users as genuine behavior (handled downstream via mean-centering and similarity shrinkage); preserved the 18 duplicate titles under their original MovieLens IDs.
- **Feature parsing & encoding:** Converted Unix timestamps to UTC datetimes, parsed 19 binary genre flags into multi-hot and TF-IDF matrices, extracted release year/decade, and kept user demographics (`age`, `gender`, `occupation`) strictly out of recommender and primary clustering inputs.
- **Frozen chronological split (`SEED = 42`):** Per-user chronological `70% / 10% / 20%` split (`train`: `69,963` ratings; `val`: `10,037` ratings; `test`: `20,000` ratings), breaking same-second timestamp ties deterministically by `movie_id`. All means, popularity counts, similarity matrices, scalers, PCA projections, and K-Means centroids are fitted on training data only (`train` during tuning; `train + val` for the single-touch final held-out test run).
- **Shared model contract (`src/recommenders.py`):** Every recommender implements `BaseRecommender` (`fit`, `predict`, `recommend`, `recommend_for_profile`) operating on original MovieLens IDs and serialized via SHA-256 split-verified envelopes (`save_model_artifact`).

---

# 3. Collaborative Filtering & Matrix Factorization (Role 2)

**Protocol:** Sections 3.1 to 3.5 (Phase 3): all models are fitted strictly on `train` (`69,963` ratings) and tuned on `validation` (`10,037` ratings, seed `42`, predictions clipped to `[1, 5]`), so every number there is a validation number. Sections 3.6 to 3.8 (Phase 4, generated by `python -m src.final_cf`): final hyperparameters, refit on `train + validation` (`80,000` ratings), one evaluation on the held-out `test` split (`20,000` ratings) through the Role 5 harness, and the explanation outputs used by the app.

---

## 3.1 Rating Baselines (`src/recommenders.py`)

Four baselines establish the performance floor:
1. **Global Mean (`GlobalMean`):** $\hat{r}(u, i) = \mu$ (`3.5976` on train).
2. **User Mean (`UserMean`):** $\hat{r}(u, i) = \bar{r}_u$ (falls back to $\mu$ for unseen users).
3. **Item Mean (`ItemMean`):** $\hat{r}(u, i) = \bar{r}_i$ (falls back to $\mu$ for unseen movies).
4. **Regularized Bias Baseline (`BiasBaseline`):** $\hat{r}(u, i) = \mu + b_u + b_i$, solved via 10 alternating closed-form shrinkage updates ($\lambda_{\text{item}} = 10.0$, $\lambda_{\text{user}} = 15.0$):
   $$b_i = \frac{\sum_{u \in R(i)} (r_{ui} - \mu - b_u)}{\lambda_{\text{item}} + |R(i)|}, \qquad b_u = \frac{\sum_{i \in R(u)} (r_{ui} - \mu - b_i)}{\lambda_{\text{user}} + |R(u)|}$$

---

## 3.2 Neighbourhood Models (`src/user_knn.py`, `src/item_knn.py`)

### User-Based CF (`UserKNN`)
Mean-centers each user's ratings on train, computes user–user similarity with shrinkage $\text{sim}(u, v) \cdot \frac{n_{\text{common}}}{n_{\text{common}} + \lambda}$, and predicts using the top-$k$ positively similar neighbours who rated movie $i$:
$$\hat{r}(u, i) = \bar{r}_u + \frac{\sum_{v \in N_k^+(u; i)} \text{sim}(u, v)\,(r_{vi} - \bar{r}_v)}{\sum_{v \in N_k^+(u; i)} |\text{sim}(u, v)|}$$
falling back to `BiasBaseline` when no positive neighbour rated $i$. For short cold-start profiles (`recommend_for_profile`), Pearson overlap smoothly relaxes to $\min(\text{min\_overlap}, \text{len}(\text{known}))$ so 3–4 rating profiles still match neighbours.

### Item-Based CF (`ItemKNN` — Residual Formulation)
Computes **adjusted cosine** similarity between movie columns after subtracting each user's training mean (stored as a compact `float32` $1682 \times 1682$ matrix, `6.32 MB` compressed on disk). Crucially, predictions operate on **baseline residuals** rather than raw ratings:
$$\hat{r}(u, i) = b_{ui} + \frac{\sum_{j \in N_k^+(i; u)} \text{sim}(i, j)\,(r_{uj} - b_{uj})}{\sum_{j \in N_k^+(i; u)} |\text{sim}(i, j)|}$$
where $b_{ui} = \mu + b_u + b_i$ comes from `BiasBaseline`. In an ablation without residual centering (`use_residuals=False`), ItemKNN averaged raw neighbour ratings and lost to `BiasBaseline` (`0.9905` vs `0.9805`), because movie-level quality offsets were ignored. Predicting residuals fixes this immediately, improving validation RMSE to **`0.9562`** (`-0.0243` vs `BiasBaseline`, `-0.0343` vs raw ItemKNN).

Both `UserKNN` and `ItemKNN` attach human-readable explanations (`explain_recommendation`) reporting either how many similar users liked the movie or which previously rated movies contributed most.

---

## 3.3 Matrix Factorization (`src/matrix_factorization.py`)

- **Biased FunkSVD (`MatrixFactorization`):** Models $\hat{r}(u, i) = \mu + b_u + b_i + p_u \cdot q_i$ trained via vectorized mini-batch SGD (`batch_size = 128`, `n_epochs = 30`, `seed = 42`). New-user profiles fold into latent space in ~11 ms via closed-form ridge regression $(Q_{\text{known}}^T Q_{\text{known}} + \lambda I)^{-1} Q_{\text{known}}^T (r - \mu - b_u - b_{i,\text{known}})$.
- **TruncatedSVD Sanity Check (`TruncatedSVDBaseline`):** Factorizes the zero-imputed mean-centered training matrix via `sklearn.decomposition.TruncatedSVD`. Because missing entries are treated as zero deviations rather than masked out, it severely underfits/biases predictions (`RMSE = 1.0457`), confirming why observed-only SGD (`MatrixFactorization`) is required.

---

## 3.4 Validation Comparison & Tuning Summary

All runs are saved in `results/knn_tuning.csv`, `results/mf_tuning.csv`, and `results/best_params.json`:

| Model | Best Validation Settings | Val RMSE | Val MAE | Fit Time | Artifact Size |
|---|---|---:|---:|---:|---:|
| `global_mean` | — | 1.1514 | 0.9549 | 0.02 s | — |
| `user_mean` | — | 1.0772 | 0.8577 | 0.02 s | — |
| `item_mean` | — | 1.0518 | 0.8427 | 0.02 s | — |
| `bias_baseline` | `lam_item=10, lam_user=15` | 0.9805 | 0.7776 | 0.07 s | 0.14 MB |
| `truncated_svd` *(sanity check)* | `n_factors=10` | 1.0457 | 0.8258 | 0.43 s | — |
| `user_knn` | `centered_cosine`, `k=40`, `lam=10` | 0.9719 | 0.7630 | 0.12 s | 4.21 MB |
| `item_knn` *(raw ablation)* | `adjusted_cosine`, `k=20`, `lam=0`, `use_residuals=False` | 0.9905 | 0.7749 | 0.16 s | — |
| `item_knn` *(residual)* | `adjusted_cosine`, `k=40`, `lam=0`, `use_residuals=True` | 0.9562 | **0.7492** | 0.16 s | 6.32 MB |
| **`matrix_factorization`** | **`n_factors=64, lr=0.015, reg=0.1, epochs=30`** | **0.9484** | 0.7521 | 3.13 s | 0.93 MB |

### Profile Inference Latency (`recommend_for_profile`, 5-movie profile)
- `BiasBaseline`: **0.40 ms** | `ItemKNN`: **0.96 ms** | `MatrixFactorization`: **11.29 ms** | `UserKNN`: **17.03 ms** (all >100× faster than the 2-second target).

### Cold-Start Fold-In Ridge Sensitivity (3-Rating Profiles on Validation)
Evaluating `recommend_for_profile()` on each validation user's first 3 chronological training ratings shows why short profiles need stronger ridge regularization (`fold_in_reg = 2.0` default for `< 10` ratings):

| `n_factors` | `ridge = 0.1` | `ridge = 0.5` | `ridge = 1.0` | `ridge = 2.0` |
|---:|---:|---:|---:|---:|
| 16 | 1.0764 | 1.0500 | 1.0412 | **1.0368** |
| 32 | 1.0610 | 1.0474 | 1.0418 | **1.0385** |
| 64 | 1.0499 | 1.0425 | 1.0390 | **1.0370** |

### Rating Accuracy (RMSE) vs. Top-10 Ranking (NDCG@10)
Pure rating-prediction CF models optimize squared error on observed ratings, so items with 1–3 high training ratings can receive optimistic predicted scores without support damping (`20.4%` of `MatrixFactorization`, `31.0%` of `ItemKNN`, and `63%` of `UserKNN` Top-10 slots fall on `< 5`-rating items, yielding `NDCG@10` of `0.025`, `0.024`, and `0.009` vs. `0.064` for `MostRated`). For Top-10 ranking in the live app, popularity-regularized `HybridRecommender` (Role 3) or `MostRatedRecommender` should be preferred, while `MatrixFactorization` and residual `ItemKNN` excel at rating prediction (`predict`) and hybrid CF scoring.

---

## 3.5 Strengths & Weaknesses

- **UserKNN:** Easy to explain (*"35 of 40 similar neighbours liked it"*), handles user taste nuances, but degrades when user overlap is sparse and scales as $O(U^2)$ as users grow.
- **Residual ItemKNN:** Compact and stable on MovieLens 100K ($1,682 \ll$ user growth), fast (`< 1 ms` profile inference), and produces concrete *"Because you rated X"* explanations; requires residual centering to beat `BiasBaseline`.
- **Matrix Factorization:** Achieves the best validation RMSE (`0.9484`), captures latent cross-genre patterns without explicit genre tags, and stores compact factor matrices (`0.93 MB`); less directly interpretable than item neighbours and requires ridge fold-in for new users.

---

<!-- PHASE4:BEGIN (generated by `python -m src.final_cf`; do not edit by hand) -->

## 3.6 Final Hyperparameters (Phase 4)

Phase 3 hyperparameters were chosen on validation after fitting on `train`. In Phase 4 each winner was refitted on `train` and its validation RMSE recomputed, which reproduced the stored values (largest gap `4.7e-06`), so the final settings come from the same split and code.

| Model | Final settings | Val RMSE (fit on train) | Val MAE | Changed in Phase 4 |
|---|---|---|---|---|
| `bias_baseline` | `lam_item=10.0`, `lam_user=15.0` | 0.9805 | 0.7776 | no |
| `user_knn` | `k=40`, `shrinkage=10.0`, `similarity=centered_cosine` | 0.9719 | 0.7630 | no |
| `item_knn` | `k=40`, `shrinkage=0.0`, `use_residuals=True` | 0.9562 | 0.7492 | no |
| `matrix_factorization` | `n_factors=64`, `lr=0.015`, `reg=0.1`, `n_epochs=30` | 0.9484 | 0.7520 | no |

**Matrix factorization grid extension.** The Phase 3 winner (`64` factors, `lr=0.015`, `reg=0.1`) sat on the largest value of every axis, so the search was extended on validation only (`37` new fits: `n_factors` in [64, 96, 128], `lr` in [0.015, 0.02, 0.03], `reg` in [0.1, 0.15, 0.2, 0.3], then `n_epochs` in [30, 50, 80]). The best of the new fits reached `0.9490` against `0.9484` for the Phase 3 setting (a gain of at least `0.001` was required), so the **Phase 3 setting is kept** and no better setting was found beyond the old grid edges.

## 3.7 Final Refit and Single Test Evaluation

The four models were refitted on `train + validation` (`80,000` ratings) and evaluated once on the held-out `test` split (`20,000` ratings) with the Role 5 harness (`evaluate_model`): predictions clipped to `[1, 5]`, Top-K over all unseen movies, a test movie is relevant when its rating is `>= 4`, `K = 10`, `906` users with at least one relevant test movie. `GlobalMean`, `UserMean` and `ItemMean` are refitted the same way for context. These numbers are not comparable with the validation table in section 3.4: the split is different and the models saw `validation` while fitting.

| model | RMSE | MAE | Precision@10 | Recall@10 | HitRate@10 | NDCG@10 | Coverage | Fit s | Artifact MB |
|---|---|---|---|---|---|---|---|---|---|
| `bias_baseline` | 0.9989 | 0.7955 | 0.0482 | 0.0437 | 0.3013 | 0.0514 | 0.0339 | 0.08 | 0.15 |
| `user_knn` | 0.9878 | 0.7756 | 0.0077 | 0.0067 | 0.0585 | 0.0120 | 0.1908 | 0.16 | 4.23 |
| `item_knn` | 0.9744 | 0.7665 | 0.0353 | 0.0244 | 0.2163 | 0.0381 | 0.4625 | 0.21 | 6.90 |
| `matrix_factorization` | 0.9683 | 0.7671 | 0.0340 | 0.0315 | 0.2384 | 0.0398 | 0.1367 | 4.48 | 0.96 |
| `global_mean` | 1.2099 | 1.0055 | 0.0733 | 0.0730 | 0.4194 | 0.0915 | 0.0434 | 0.02 | — |
| `user_mean` | 1.1406 | 0.9106 | 0.0733 | 0.0730 | 0.4194 | 0.0915 | 0.0434 | 0.03 | — |
| `item_mean` | 1.0750 | 0.8603 | 0.0009 | 0.0005 | 0.0088 | 0.0008 | 0.0065 | 0.03 | — |

`GlobalMean` and `UserMean` give every movie the same score, so the harness breaks the tie by rating count and their ranking columns are really a most-rated list; they are context for the RMSE and MAE columns.

Lowest test RMSE among the CF models: `matrix_factorization` (`0.9683`). Highest NDCG@10: `bias_baseline` (`0.0514`).

Paired comparison over users (`diff = a - b`; for `MSE` a negative difference means `a` is better, for `NDCG@10` a positive one; 95% paired bootstrap, seed 42; `MSE` is the per-user mean squared error; all metrics and the Wilcoxon test are in `results/cf_significance.csv`):

| model_a | model_b | metric | diff | 95% CI of diff | bootstrap_p | significant |
|---|---|---|---|---|---|---|
| `matrix_factorization` | `item_knn` | MSE | -0.0123 | [-0.0287, 0.0043] | 0.161 | no |
| `matrix_factorization` | `item_knn` | NDCG@10 | +0.0016 | [-0.0038, 0.0070] | 0.548 | no |
| `matrix_factorization` | `user_knn` | MSE | -0.0560 | [-0.0722, -0.0401] | <0.001 | yes |
| `matrix_factorization` | `user_knn` | NDCG@10 | +0.0278 | [0.0218, 0.0338] | <0.001 | yes |
| `item_knn` | `user_knn` | MSE | -0.0436 | [-0.0654, -0.0211] | <0.001 | yes |
| `item_knn` | `user_knn` | NDCG@10 | +0.0261 | [0.0198, 0.0327] | <0.001 | yes |
| `matrix_factorization` | `bias_baseline` | MSE | -0.0392 | [-0.0533, -0.0244] | <0.001 | yes |
| `matrix_factorization` | `bias_baseline` | NDCG@10 | -0.0117 | [-0.0171, -0.0066] | <0.001 | yes |
| `item_knn` | `bias_baseline` | MSE | -0.0268 | [-0.0459, -0.0070] | 0.008 | yes |
| `item_knn` | `bias_baseline` | NDCG@10 | -0.0133 | [-0.0185, -0.0087] | <0.001 | yes |
| `user_knn` | `bias_baseline` | MSE | +0.0168 | [-0.0029, 0.0382] | 0.112 | no |
| `user_knn` | `bias_baseline` | NDCG@10 | -0.0394 | [-0.0466, -0.0329] | <0.001 | yes |

## 3.8 Explanation Outputs for the App

Every CF model returns an `explanation` column that the Recommend page shows as *Why Recommended* (`Movie #id` is replaced by the title in `src/app_helpers.py`). `UserKNN` reports how many of the closest neighbours liked the movie, `ItemKNN` names the rated movies that contributed most (*Because you rated ...*), and `MatrixFactorization` names the rated movies closest in latent space. When there is no positive evidence, the text says that the bias baseline was used instead of inventing a reason.

Share of Top-10 slots that carry real evidence, on `200` seeded random users (`results/cf_explanation_stats.csv`):

| model | n_slots | evidence_share | fallback_share |
|---|---|---|---|
| `user_knn` | 2000 | 100.0% | 0.0% |
| `item_knn` | 2000 | 100.0% | 0.0% |
| `matrix_factorization` | 2000 | 100.0% | 0.0% |

Example for user `1` (all models and users in `results/cf_explanations_sample.csv`):

| model | rank | title | score | explanation |
|---|---|---|---|---|
| `user_knn` | 1 | Hearts and Minds (1996) | 5.00 | Liked (>=4) by 2 of 2 similar neighbours (avg 4.5/5 among top neighbours). |
| `user_knn` | 2 | Boys, Les (1997) | 5.00 | Liked (>=4) by 1 of 2 similar neighbours (avg 3.0/5 among top neighbours). |
| `user_knn` | 3 | Santa with Muscles (1996) | 5.00 | Liked (>=4) by 2 of 2 similar neighbours (avg 5.0/5 among top neighbours). |
| `item_knn` | 1 | Wrong Trousers, The (1993) | 4.90 | Because you rated Wallace & Gromit: The Best of Aardman Animation (1996) (rated 5/5) and Usual Suspects, The (1995) (rated 5/5). |
| `item_knn` | 2 | Close Shave, A (1995) | 4.86 | Because you rated Wallace & Gromit: The Best of Aardman Animation (1996) (rated 5/5) and Usual Suspects, The (1995) (rated 5/5). |
| `item_knn` | 3 | Schindler's List (1993) | 4.73 | Because you rated Shawshank Redemption, The (1994) (rated 5/5) and Amadeus (1984) (rated 5/5). |
| `matrix_factorization` | 1 | When We Were Kings (1996) | 4.93 | Latent taste match with Godfather, The (1972) (rated 5/5) and Hudsucker Proxy, The (1994) (rated 5/5). |
| `matrix_factorization` | 2 | Wrong Trousers, The (1993) | 4.89 | Latent taste match with Hudsucker Proxy, The (1994) (rated 5/5) and Princess Bride, The (1987) (rated 5/5). |
| `matrix_factorization` | 3 | Close Shave, A (1995) | 4.87 | Latent taste match with Brazil (1985) (rated 5/5) and Hudsucker Proxy, The (1994) (rated 5/5). |

<!-- PHASE4:END -->

---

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

![Popularity baseline tuning](figures/content_hybrid/01_popularity_m_tuning.png)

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

![Content feature-set comparison](figures/content_hybrid/02_feature_set_comparison.png)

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

![MMR accuracy vs diversity trade-off](figures/content_hybrid/03_mmr_tradeoff.png)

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

![Hybrid validation NDCG@10 and RMSE vs alpha](figures/content_hybrid/07_hybrid_alpha_tuning.png)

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

![Weighted vs Switching Hybrid cold-start curve](figures/content_hybrid/08_hybrid_cold_start.png)

Switching to `ContentBased` below 10 ratings beats the pure weighted blend at every cold-start point (`n = 0, 1, 3, 5`) and matches the weighted hybrid once `n >= 10` (where both outperform `ContentBased` alone at `n = 10`).

### MMR Accuracy vs. Diversity Trade-off on the Winning Hybrid (`results/hybrid_mmr_tradeoff.csv`)
Applying `mmr_rerank()` to the top-50 hybrid candidates at `λ = 0.5` raises `NDCG@10` from **`0.0550` → `0.0560`** (`HitRate@10` from `0.2546` → `0.2627`) while boosting `Diversity@10` by **+39.6%** (`0.4767` → `0.6653`).

![Hybrid MMR accuracy vs diversity trade-off](figures/content_hybrid/09_hybrid_mmr_tradeoff.png)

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

---

# 5. Audience Mining

## 5.1 Goal and features

We group the 943 users by taste and rating behaviour, describe each group, and test whether the groups help new users. Everything is fitted on train only.

Each user is described by 21 features: the log of the rating count, the mean rating, the standard deviation of the ratings, and the share of their ratings in each of 18 genres. All features are standardised, because K-Means and Ward use distances. The share of ratings of 4 or higher is left out because it repeats the mean rating (correlation 0.94). Age, gender and occupation are used only to describe the groups afterwards.

## 5.2 Choosing the number of clusters

| k | Silhouette | Smallest cluster | Stability (ARI, 100 bootstrap samples) |
|---|---|---|---|
| 2 | 0.118 | 434 | 0.72 |
| 3 | 0.104 | 237 | 0.79 |
| **4** | **0.104** | **155** | **0.76** |
| 5 | 0.097 | 100 | 0.67 |
| 6 | 0.073 | 68 | 0.53 |

![Metrics for each k](figures/clustering/01_compare_k.png)

There is no sharp elbow and silhouette is low for every k, so the groups overlap. From k = 7 the smallest cluster has fewer than 5% of the users.

Our plan asked for a stability of at least 0.8, and no k reaches it. We chose **k = 4**. It is only 0.03 less stable than k = 3, and it separates action and science-fiction viewers from family and animation viewers, which k = 3 puts together. The clusters are therefore a summary of gradual differences in taste, not separate natural groups.

## 5.3 PCA and hierarchical clustering

PCA needs 14 of 21 components for 90% of the variance. K-Means on these components gives almost the same groups (ARI 0.99), so we keep the original features, which are easier to explain.

Ward hierarchical clustering agrees only partly with K-Means (ARI 0.33) and has a lower silhouette (0.075 against 0.104). Ward never undoes a merge, and with overlapping groups this leads to different borders. We use K-Means, which also assigns a new user directly to the nearest centre.

![Clusters on two principal components](figures/clustering/03_clusters_pca.png)

## 5.4 The four segments

Genres are compared with the average user: x2.1 means 2.1 times the average share.

| Segment | Users | Mean rating | Median ratings in train | Over-represented genres | Median age | Women |
|---|---|---|---|---|---|---|
| Mystery & Horror viewers | 221 | 3.54 | 22 | Mystery x2.1, Horror x1.8, Thriller x1.5 | 30 | 30% |
| Drama & Romance viewers | 332 | 3.70 | 56 | Drama x1.2, Romance x1.1, Comedy x1.1 | 36 | 30% |
| Animation & Children's viewers | 235 | 3.59 | 96 | Animation x2.3, Children's x2.1, Musical x1.8 | 29 | 34% |
| Adventure & Sci-Fi viewers | 155 | 3.68 | 38 | Adventure x1.8, Sci-Fi x1.8, Action x1.7 | 28 | 18% |

![Genre share compared with the average user](figures/clustering/05_genre_profile.png)

The names describe a tendency: every group still watches a lot of Drama. The Animation & Children's group holds the most active users, who reach small genres more often because they rate more movies. The Mystery & Horror group holds the lightest raters, and its typical movies are releases of 1997, so part of it may be people who rated the new movies of that time.

## 5.5 Are the segments useful for new users?

`ClusterColdStart` assigns a new user to a segment from a few ratings or chosen genres and recommends the best rated movies of that segment. In a short profile a movie counts for its genres by its stars minus 1, so one loved drama outweighs three disliked action movies. We tested it on validation with users the models had never seen, showing only their first 5 ratings (868 users).

| Model | NDCG@10 | Different movies shown |
|---|---|---|
| Most rated | 0.064 | 66 |
| Popularity, weighted rating (m = 100) | 0.052 | 64 |
| Cluster cold start (m = 100) | 0.053 | 122 |

The segments do not improve accuracy. The cluster model is level with the weighted popularity list and significantly below the most rated list (difference -0.011, 95% interval -0.020 to -0.002). It shows almost twice as many different movies. The segments are useful for understanding the audience and for variety, not for higher accuracy. The final comparison on the test set is in the evaluation section.

## 5.6 Are neighbours from the same segment enough?

User-KNN compares a user with everybody. `ClusterUserKNN` compares only users of the same segment. To see whether the segments help the search, we also used random groups of the same sizes (average of five divisions). All models are fitted on train and measured on validation.

| Neighbours from | RMSE | MAE | User pairs compared |
|---|---|---|---|
| All users | 0.972 | 0.763 | 100% |
| Same segment | 1.011 | 0.791 | 27% |
| Random groups | 1.029 | 0.807 | 27% |

![RMSE and time of the three searches](figures/clustering/06_cluster_knn.png)

Searching inside the segment is about three times faster on Colab but less accurate (RMSE +0.039, 95% interval +0.031 to +0.047), and even the simple bias baseline is better (0.981). The segments still do better than random groups, so users of the same segment are more useful neighbours than random users. A similar user is found for 96.5% of the ratings, so the loss comes mainly from good neighbours who are in another segment. The app therefore keeps the normal user-KNN. The cluster search would make sense with many more users, when comparing everyone takes too long.

## 5.7 Limitations

- The groups overlap and are only fairly stable, so a user near a border could belong to another group.
- The rating count influences the groups, so some differences reflect activity and not only taste.
- 81% of the users gave all their train ratings within one day, so a segment describes one moment and not a long-term taste.

The full analysis is in `notebooks/05_clustering.ipynb`.

---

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

![Held-out test model comparison](figures/evaluation/01b_test_model_comparison.png)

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

![Paired bootstrap 95% CI across key model pairs](figures/evaluation/02_significance_bootstrap_ci.png)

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

![Test error slicing diagnostics](figures/evaluation/03_error_slicing_diagnostics.png)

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

![Popularity bias audit](figures/evaluation/04_popularity_bias_check.png)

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

![User cold-start curve across all model families](figures/evaluation/05_user_cold_start_curve.png)

- Below `n = 10` ratings, `Hybrid` switches cleanly to `Content-Based`, avoiding the severe cold-start drop of pure CF (`MF = 0.0113–0.0156`, `Item-KNN = 0.0211–0.0321`). At `n = 10`, switching turns on the weighted blend and immediately beats pure `Content-Based` (`0.0412` vs `0.0402`).
- **Why `Item-KNN` drops monotonically from `n = 0` (`0.0321`) to `n = 10` (`0.0120`):** At `n = 0`, `Item-KNN` has no rated items to form neighbour residuals and falls back cleanly to `BiasBaseline` (which ranks globally well-rated movies higher). As `1–10` sparse ratings are revealed, un-smoothed high-residual neighbours push niche, low-support movies to the top of the Top-10 list — items that rarely appear in the user's held-out validation set — illustrating why explicit-rating CF needs content/popularity blending (`Hybrid`) during cold-start.
- `Cluster Cold-Start` rises smoothly from `0.0375` (`n = 1`) to `0.0428` (`n = 20`) once at least one rating or genre preference is supplied.

### Item Cold-Start (`< 5` Train+Val Ratings on Held-Out Test)

- `Hybrid` achieves the **lowest cold-item RMSE (`1.1624`)** and **lowest zero-shot RMSE (`1.2757`)** across all 9 models (beating `Popularity`'s `1.4971` / `1.7837` and `Matrix Factorization`'s `1.2067` / `1.4266`), because its content-based component generalizes to items with zero or sparse collaborative history.

---

# 7. Limitations, Critical Reflection & Future Work

**Owner:** Role 5 (Evaluation & Reflection Lead)

---

## 7.1 Concrete Limitations of MovieLens 100K & Our Pipeline

A rigorous evaluation must be transparent about what the data and offline protocol **cannot** prove. Below are six concrete, project-specific limitations grounded in our empirical findings:

### 1. Historical Timeframe & Demographic Skew (1997–1998 Snapshot)
- **What we observe:** All 100,000 ratings were collected between **September 1997 and April 1998** on the early MovieLens web portal (Harper & Konstan, 2015). Roughly **71%** of the 943 users are male, and the pool is heavily skewed toward university students, educators, and technical staff.
- **Why it matters:** Cultural tastes, streaming habits, and modern genres (e.g., superhero franchises, international streaming originals, bingeable series) are absent. Models and audience clusters trained on this cohort do **not** generalize directly to a contemporary, demographically balanced audience.

### 2. Small Catalogue Size & Unresolved Metadata Noise (~1,682 Movies)
- **What we observe:** The catalogue contains only **1,682 movies** (with **18 titles duplicated across 36 separate `movie_id`s** and **1 movie missing its release date**), and **107 movies** have zero ratings in the chronological training split (**120** held-out test interactions fall on completely unseen items).
- **Why it matters:** Small-catalogue metrics (`Catalogue Coverage`, top-K recall) look substantially easier than on real-world streaming catalogues with $10^5$–$10^6$ items. Moreover, because duplicate movie IDs are kept separate to preserve original MovieLens IDs, collaborative models split signal across duplicate entries for those 18 titles.

### 3. Explicit Ratings Only & Selection Bias (Missing Not At Random)
- **What we observe:** MovieLens 100K contains only explicit 1–5 star ratings and **no implicit feedback** (impressions, clicks, watch duration, skips, abandonment, or search queries). Ratings are positively skewed (**82.5% $\ge$ 3**, **55.4% $\ge$ 4**, mean **3.53**), and every user in the dataset has at least **20 ratings**.
- **Why it matters:** Users voluntarily choose which movies to watch and rate (Missing Not At Random — MNAR). Evaluating top-K ranking solely against observed positive test ratings (`rating >= 4`) penalizes models whenever they recommend a genuinely great unseen movie that the user simply never rated in 1997–1998. Conversely, the dataset artificially excludes true cold-start users who leave after 0–5 interactions.

### 4. Coarse Multi-Hot Genres Limit Content-Based Expressiveness
- **What we observe:** Content metadata consists solely of **19 coarse binary genre flags** (18 active + `unknown`) and release year; **49.5%** of movies belong to a single genre, and mean ratings across genres vary by only **~0.7 stars** (3.22 for Fantasy to 3.92 for Film-Noir). There are no synopses, cast/director credits, user tags, reviews, or audio/visual embeddings.
- **Why it matters:** Hundreds of distinct movies share identical genre vectors (e.g., pure `"Drama"` or `"Comedy"`), forcing genre-based content models to break ties via popularity priors rather than fine-grained semantic similarity (such as tone, director style, or sub-genre).

### 5. Popularity Bias, Long-Tail Starvation & Temporal Session Artifacts
- **What we observe:** The top **10%** of movies hold **42.7%** of all ratings, while **333 movies** have fewer than 5 ratings. Furthermore, **67.7%** of users submitted all their ratings within a single day, **75.8%** of ratings share an exact second-level timestamp with another rating from the same user (requiring deterministic `movie_id` tie-breaking), and average ratings drift downward from **3.60** (train) to **3.42** (val) to **3.33** (test).
- **Why it matters:** Both collaborative filtering and popularity models naturally amplify head items, starving long-tail movies and risking filter bubbles. In addition, the per-user chronological split largely captures *within-session ordering* (users rating familiar favorites first) rather than true multi-year taste evolution.

### 6. Offline vs. Online Evaluation Gap & Non-Causal What-If Simulation
- **What we observe:** Every metric in `results/model_comparison.csv` (`RMSE`, `NDCG@10`, `Coverage`, `Diversity`, `Novelty`, `Personalisation`) is computed offline on static historical logs. Likewise, our What-If Simulator (Bonus 2) recomputes model scores under counterfactual user ratings without observing real user reactions.
- **Why it matters:** Offline gains in `RMSE` or `NDCG@10` do not guarantee higher online engagement, long-term retention, or user satisfaction — a model with slightly lower offline accuracy can win online by offering fresher, better-explained recommendations. Similarly, What-If outputs show *model sensitivity* (correlation), not real-world *causal impact*.

---

## 7.2 Specific, Testable Future Improvements

Each proposed improvement below specifies a concrete technical change, a measurable hypothesis, and a falsifiable offline/online validation protocol.

| Priority | Improvement | Concrete Technical Specification | Testable Hypothesis & Validation Protocol | Impact | Feasibility |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **1** | **Enrich Item Metadata with Plot & Cast Embeddings (TMDB / IMDb + Sentence-Transformers)** | Join MovieLens titles/years to TMDB/IMDb synopses, directors, and top-5 cast; encode text with a pretrained sentence embedding (`all-MiniLM-L6-v2`, 384-d, L2-normalized) and replace/augment 19-d genre vectors in the Content & Hybrid models. | **Hypothesis:** Reduces genre-vector tie rate by >90% and improves cold-item (`< 5` ratings) `Recall@10` and `NDCG@10` by $\ge 25\%$ relative to TF-IDF genres under paired bootstrap (`p < 0.05`). | **High** | **High** |
| **2** | **Implicit-Feedback / Pairwise Ranking Optimization (BPR / Weighted ALS)** | Train Bayesian Personalized Ranking (BPR-MF) or Implicit ALS directly on binary relevance (`rating >= 4`) with negative sampling rather than minimizing squared rating error (RMSE). | **Hypothesis:** Lifts held-out `NDCG@10` and `MAP@10` significantly over rating-based Biased SVD (Wilcoxon `p < 0.05`) even without improving RMSE, proving loss-metric alignment. | **High** | **High** |
| **3** | **Popularity Debiasing & Calibrated Re-Ranking (IPS / Exposure Calibration)** | Apply Inverse Propensity Scoring (IPS) weighting during training/evaluation ($w_i \propto \text{pop}(i)^{-\gamma}$, $\gamma$ tuned on val) and calibrated diversity re-ranking (Steck 2018) matching each user's historical genre distribution. | **Hypothesis:** Increases long-tail (`< 5` train ratings) exposure@10 from ~0% to $\ge 10\%$ and doubles `Catalogue Coverage` while keeping `NDCG@10` within 3% of the unconstrained Hybrid. | **High** | **Medium** |
| **4** | **Scale Validation to MovieLens 1M / 25M with True Multi-Month Temporal Splits** | Re-run the exact `src/evaluation.py` harness on MovieLens 1M / 25M using a global timestamp cutoff (separating real future months rather than same-day rating bursts) and sparse ANN retrieval (`FAISS` / `Annoy`). | **Hypothesis:** Eliminates single-day session tie artifacts (75.8% -> <1%) and verifies whether Item-KNN and SVD rankings hold at $10\times$–$250\times$ scale with `< 50 ms` p95 latency. | **High** | **Medium** |
| **5** | **Temporal Decay & Drift-Aware Bias Modeling (TimeSVD++ / Exponential Recency)** | Add exponential decay weights $e^{-\lambda \Delta t}$ to older ratings and session-level user bias drift terms (`timeSVD++`) to account for the observed `3.60 -> 3.33` chronological rating drift. | **Hypothesis:** Reduces mean validation/test residual bias toward `0.00` and improves chronological test `RMSE` over static Biased SVD (paired bootstrap 95% CI excluding 0). | **Medium** | **Medium** |
| **6** | **Online User Study & Interleaved A/B Testing in Streamlit** | Instrument the deployed Streamlit app with opt-in session logging (anonymized clicks, thumbs-up/down, and Team-Draft Interleaving comparing Hybrid vs. Hybrid+MMR) to measure real CTR, satisfaction, and perceived diversity. | **Hypothesis:** Measures whether offline `NDCG@10` and `ILD` gains translate into statistically significant online preference rate (>55% win rate in interleaved tests over $\ge 200$ sessions). | **High** | **Low–Medium** |
| **7** | **Session-Aware / Sequential Neural Recommenders (SASRec / GRU4Rec)** | Model each user's chronologically ordered sequence of liked items with a lightweight self-attentive sequence encoder (SASRec) on larger multi-session MovieLens datasets. | **Hypothesis:** Captures short-term mood shifts and franchise ordering (e.g., sequels), outperforming static Matrix Factorization on next-item `HitRate@10` and `NDCG@10` on multi-session logs. | **Medium–High** | **Low** |

---

## 7.3 Ethical, Fairness & Responsible-AI Considerations

1. **No Demographic Profiling in Core Recommendations:** Demographics (`age`, `gender`, `occupation`) are excluded from recommender scoring and primary clustering inputs (used strictly for post-hoc segment interpretation and group error auditing), preventing stereotypical or discriminatory recommendations.
2. **Transparency of Popularity & Uncertainty:** Surfacing movie rating counts alongside predicted scores in the UI lets users distinguish well-established consensus picks from noisy low-support predictions.
3. **Strict Grounding in the AI Assistant:** Role 1's deterministic tool layer and Role 6's numeric grounding verifier (`verify_grounded_answer`) ensure the assistant never fabricates evaluation numbers or movie facts outside verified dataset and `results/*.csv` artifacts.
4. **Clear Non-Causality Caveats:** The What-If Simulator explicitly labels outputs as *model-sensitivity simulations* rather than causal predictions of real viewer behavior.

---

**Reference:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5(4), Article 19.

---

# 8. Deployment & System Integration (Role 6)

## 8.1 Architecture & Technology Stack
CineMatch is deployed as a multipage **Streamlit** web application (`app/app.py` and `app/pages/`) hosted on **Streamlit Community Cloud** with **Python 3.11** and pinned dependencies (`requirements.txt`). All core recommendation, clustering, evaluation, and validation logic lives in `src/`, ensuring a clean separation between UI rendering and data-mining computation.

## 8.2 Split Agreement & Train–Inference Parity
To eliminate training–serving skew across notebooks, saved artifacts, and the UI:
- **Verified artifact envelopes (`save_model_artifact`):** Every saved `.joblib` model stores a metadata envelope (`schema_version`, `class_path`, `fit_split`, SHA-256 `split_hash`, `n_ratings`, `seed`, and `relevance_threshold`). At startup, `load_model_registry()` verifies the artifact's `split_hash` and `config` constants against the active split (`train + validation` for final refit models, `train` during tuning) and rejects stale or incompatible pickles instead of serving mismatched predictions.
- **UI/Model split alignment (`get_model_history_df`):** The displayed user-history panel, the seen-item exclusion rule, live baseline fallbacks, and the What-If starting profile all read from the exact split (`train + validation` vs. `train`) recorded in the selected model's metadata.
- **Golden reference consistency (`results/reference_predictions.csv`):** `export_reference_predictions()` exports canonical user and custom-profile rankings during training/notebook runs, and `tests/test_consistency.py` (`verify_registry_against_reference`) asserts that models loaded via `MODEL_REGISTRY` reproduce those exact movie IDs and scores.

## 8.3 Caching, Memory & Reliability
- **Dataset loading:** MovieLens 100K is never committed to Git (respecting GroupLens licensing). `src.data_utils.ensure_data()` downloads `ml-100k.zip` once at startup and caches parsed DataFrames using `@st.cache_data`.
- **Model loading:** Verified `float32` artifacts (< 20 MB each) are loaded once per server process via `@st.cache_resource`.
- **Isolated entrypoint safety:** Every page resolves the repository root independently (`parents[2]` under `app/pages/`, tested in a clean-`sys.path` subprocess) so deep links work even when a subpage loads first on a cold worker.

## 8.4 Input Validation & Anti-Hallucination Guardrails
Shared helpers in `src/app_helpers.py` (tested in `tests/test_app_helpers.py`) guard every user-facing entry point:
- User ID bounds, rating range `[1, 5]`, sparse-profile collaborative filtering warnings, top-K coercion, genre validation, and assistant session rate limits.
- **Anti-hallucination & runtime mode reporting:** `app/pages/6_Assistant.py` delegates directly to Role 1's `llm_client.ask_assistant()`, which runs Gemini tool-calling with entity-attribution and numeric verification guards and falls back to the deterministic keyword router (`AssistantTools` + `answer_with_keywords`) whenever verification fails or no API key is configured. `format_assistant_mode()` surfaces the exact runtime mode (including fallback status), and `verify_grounded_answer()` remains tested in `src/app_helpers.py` as an independent numeric-grounding check.

---

# 9. Smart Data Mining Assistant (Bonus)

## 9.1 Goal

The assistant answers questions about the dataset, the movies, the audience segments and the model results in plain language. A language model can invent numbers, so ours never produces one itself: every number comes from a function that reads the project's data, and the app shows that function's result under the answer.

## 9.2 How it works

There are six tools in `src/assistant.py`: dataset statistics, genre statistics, top movies, information about one movie, model scores and audience segments.

1. Gemini reads the question and must choose a tool or refuse. It cannot reply freely at this step.
2. Our code runs the tool. If the information does not exist, we tell the user directly.
3. Gemini writes a short reply from the result, and our code checks the reply before it is shown.

Without an API key, or when Gemini fails, a keyword version chooses the tool from the words of the question and fills a fixed sentence. The app therefore works without any external service.

## 9.3 How we limit wrong answers

| Risk | What we do |
|---|---|
| Invented number | Every number in the reply must be in the tool's result, otherwise the fixed sentence is shown |
| Numbers swapped between two movies, genres, models or segments | Each number must belong to the last name written before it |
| Question outside the data, such as "Who directed Toy Story?" | The assistant refuses |
| Question only partly understood by the keyword version | It refuses. "How many users are from Egypt?" is not answered with the total number of users |
| Best rated movie with very few ratings | `top_movies` uses movies with at least 50 ratings by default |

## 9.4 Verification

`scripts/verify_assistant.py` asks fixed questions and compares the answers with values computed without the assistant's tools. A wrong tool therefore cannot confirm itself. Gemini (`gemini-3.5-flash-lite`) answers 13 of 13 correctly, and the keyword version 11 of 11. The two extra questions compare two items, which only Gemini can do. Examples from Gemini:

| Question | Answer | Checked value |
|---|---|---|
| How sparse is the matrix? | 93.7% | 93.7 |
| Which genre has the highest average rating? | Film-Noir, 3.92 | Film-Noir, 3.92 |
| Which is rated higher, The Godfather or Toy Story? | The Godfather 4.28, Toy Story 3.88 | 4.28, 3.88 |
| Tell me about The Godfather | Rated 4.28 by 413 users | 4.28, 413 |
| Which segment is the largest? | Drama & Romance viewers, 332 users | Drama & Romance viewers, 332 |
| Who directed Toy Story? | Refused | Not in the dataset |

The full table is in `docs/assistant_verification.md`, which also states who answered each question. Testing with the real service found two problems that the tests with a simulated reply had missed. The number check failed on every question about the dataset totals, so the keyword version answered instead. Gemini also refused questions such as "Which cluster rates highest?", because the description of the segments tool was too short. Both are fixed, and the first one has a test. The question about the best model is answered with "not available yet" until the final model comparison is ready.

## 9.5 Limitations

- The checks cover numbers, not words. A reply such as "A is rated higher than B" can still be wrong when both numbers are right.
- The keyword version understands simple questions only. It cannot compare two items or find a segment by its name.
- With Gemini, the question and the tool's result are sent to Google. The result contains group statistics, never the ratings of one user.
- Gemini can still refuse a question that the data could answer. "What kind of people like horror?" gets no answer, although the segments table has a Mystery & Horror group.
- When Google's service is busy, the keyword version answers instead, with simpler sentences.
- Thirteen questions show that the main paths work. They do not measure accuracy on every possible question.

---

