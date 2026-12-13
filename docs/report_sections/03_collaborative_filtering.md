# 3. Collaborative Filtering & Matrix Factorization (Role 2)

**Protocol:** All models are fitted strictly on `train` (`69,963` ratings) and tuned on `validation` (`10,037` ratings, seed `42`, predictions clipped to `[1, 5]`). Held-out `test` (`20,000` ratings) remains untouched until Phase 4 final evaluation.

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
