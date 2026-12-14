# Role 2 — Plain-Language 1-Page Summary & Mock-Viva Q&A

**Owner:** Role 2 — Collaborative Filtering & Matrix Factorization Lead  
**Purpose:** (1) A plain-language 1-page explainer for all teammates to read before the viva (Playbook Section 9.4), and (2) exact answers to the Playbook's viva questions and deep technical follow-ups (Playbook Section 4 & Section 11.7).

---

## Part 1 — Plain-Language 1-Page Summary (For All Teammates)

### What Role 2 Built (4 Models + Evaluation & Explanation Pipeline)
1. **Rating Baselines (`src/recommenders.py`):**
   - Built `GlobalMean` ($\mu = 3.5976$ on train), `UserMean`, `ItemMean`, and `BiasBaseline` ($\hat{r}_{ui} = \mu + b_u + b_i$ solved via 10 alternating shrinkage updates with $\lambda_{\text{item}} = 10$, $\lambda_{\text{user}} = 15$).
   - `BiasBaseline` drops validation RMSE from `1.1514` (`GlobalMean`) to **`0.9805`** and acts as the fallback floor whenever a CF model has no neighbours.
2. **User-Based & Item-Based Collaborative Filtering (`src/user_knn.py`, `src/item_knn.py`):**
   - **`UserKNN`:** Mean-centers each user's training ratings, compares cosine (`centered_cosine`), raw cosine, and Pearson with minimum overlap, applies shrinkage $\text{sim} \cdot \frac{n_{\text{common}}}{n_{\text{common}} + \lambda}$, and averages the top-$k$ positive neighbours' deviations (`k=40, shrinkage=10, centered_cosine` → val RMSE **`0.9719`**, test RMSE **`0.9878`**). In Phase 5, filtering to `s > 0` before `argpartition` cut `_knn_scores` median latency **2.7×** (`33.49 → 12.47 ms`).
   - **Residual `ItemKNN`:** Computes adjusted-cosine similarity across the `1,682` movies (`6.90 MB` compressed artifact) and predicts **baseline residuals** $\hat{r}_{ui} = b_{ui} + \frac{\sum \text{sim}(i,j)(r_{uj} - b_{uj})}{\sum |\text{sim}(i,j)|}$. Predicting residuals around `BiasBaseline` rather than raw ratings drops validation RMSE from `0.9905` (worse than `BiasBaseline`) to **`0.9562`** (test RMSE **`0.9744`**, lowest test MAE **`0.7665`**, highest test coverage **`46.25%`**).
3. **Biased Matrix Factorization (`src/matrix_factorization.py`):**
   - **FunkSVD via mini-batch SGD:** Learns user/item biases plus $64$-dimensional latent taste vectors ($\hat{r}_{ui} = \mu + b_u + b_i + p_u \cdot q_i$, `lr=0.015, reg=0.1, n_epochs=30`) in pure NumPy. Achieved the best validation RMSE (**`0.9484`**) and best held-out test RMSE (**`0.9683`**).
   - **TruncatedSVD sanity check (`TruncatedSVDBaseline`):** Factorizing the zero-imputed mean-centered matrix gave `1.0457` val RMSE, proving why masked observed-only SGD is required.
   - **New-user fold-in:** For `recommend_for_profile()`, solves a tiny $64 \times 64$ ridge system in `~3–12 ms` with stronger ridge regularization (`fold_in_reg = 2.0`) on short (`< 10`) cold-start profiles.
4. **App Explanations & Performance (`src/final_cf.py`, Phase 4 & Phase 5):**
   - Every CF recommendation includes an evidence-based explanation (*"Liked (>=4) by X of Y similar neighbours..."*, *"Because you rated X..."*, or *"Latent taste match with X..."*) with `100.0%` evidence share across 200 seeded users, filtered so disliked (`1/5` or `2/5`) movies are never cited as positive taste matches. All four models run `recommend_for_profile` in **`0.3–47 ms`** (`< 2,000 ms` target).

---

## Part 2 — Official Playbook Viva Questions (Be Ready to Answer)

### Q1. Why mean-center ratings before computing collaborative filtering similarities?
- **Answer:** Different users have different rating scales — a generous user might rate average movies `4★` while a harsh critic rates equally good movies `3★`. Without mean-centering, two users who both hate Movie A and love Movie B can look dissimilar (or two generous users who only rated average movies `4★` look identical). Mean-centering ($r_{ui} - \bar{r}_u$) converts raw stars into **relative preference deviations** (above or below that user's own baseline), separating taste agreement from rater generosity.

### Q2. Why apply shrinkage ($\text{sim} \times \frac{n_{\text{common}}}{n_{\text{common}} + \lambda}$)?
- **Answer:** With cosine or Pearson correlation, two users (or two movies) who share only **1 or 2 co-ratings** can easily achieve an artificial similarity of `+1.0`. Without shrinkage, those noisy low-overlap pairs outrank well-supported neighbours who share 30+ co-ratings. Multiplying by $\frac{n_{\text{common}}}{n_{\text{common}} + \lambda}$ smoothly shrinks similarities toward `0` when $n_{\text{common}}$ is small (e.g. $\lambda = 10$ shrinks `2` common ratings by `2/12 = 0.17×`) while barely touching similarities backed by large overlap (`30/40 = 0.75×`).

### Q3. When does item-based CF beat user-based CF, and why is it cheaper here?
- **Answer:** Item-based CF beats user-based CF whenever **the number of movies changes slowly and users rate enough items** so item–item co-occurrence is dense and stable over time (item profiles change much less often than a single user's tastes). Here, MovieLens 100K has `943` users and `1,682` movies (`1.78×` more items than users), yet `ItemKNN` still beats `UserKNN` on test RMSE (`0.9744` vs `0.9878`, $p < 0.001$) and NDCG@10 (`0.0381` vs `0.0120`) because residual centering + adjusted cosine stabilizes sparse item overlaps. At **profile inference time** (`recommend_for_profile`), `ItemKNN` is also **~10–25× cheaper** (`~1.5 ms` vs `~40 ms`) because the $1682 \times 1682$ item–item similarity matrix is precomputed (`6.90 MB` on disk), so scoring a new user is just slicing `rated_idx` rows instead of computing similarities against all `943` training users and partitioning `(943, 1611)`.

### Q4. What is a latent factor?
- **Answer:** A latent factor is a **hidden numerical taste dimension** learned automatically from the rating matrix (without using genre labels) — for example, *"dark crime drama vs. lighthearted family comedy"* or *"1990s indie vs. blockbuster action"*. Each user $u$ has a 64-dimensional preference vector $p_u$, and each movie $i$ has a 64-dimensional profile vector $q_i$; their dot product $p_u \cdot q_i$ captures how strongly user $u$'s hidden tastes align with movie $i$'s hidden characteristics beyond global user/item biases $\mu + b_u + b_i$.

### Q5. How do you handle a user or movie with no neighbours?
- **Answer:** Both `UserKNN` and `ItemKNN` gracefully fall back to **`BiasBaseline`** ($\hat{r}_{ui} = \mu + b_u + b_i$) whenever zero positively similar neighbours exist for `(u, i)` — and `BiasBaseline` itself shrinks $b_u \to 0$ and $b_i \to 0$ toward the global mean $\mu$ for brand-new users or unseen test movies. Similarly, `MatrixFactorization` folds new user profiles into latent space via ridge regression (or returns $\mu + b_i$ if zero rated movies are in the training catalogue), and never returns `NaN` or out-of-range predictions (all outputs are clipped to `[1, 5]`).

---

## Part 3 — Deep Mock-Viva Follow-Up Questions

### Q6. Why did raw `ItemKNN` lose to `BiasBaseline` (`0.9905` vs `0.9805`) while residual `ItemKNN` improved to `0.9562`?
- **Answer:** Because adjusted cosine compares movies by deviation from user means, **two movies can have high similarity even when one is universally acclaimed (`4.3★`) and the other is mediocre (`2.8★`)**. Averaging raw neighbour ratings $\frac{\sum \text{sim}(i,j) r_{uj}}{\sum |\text{sim}(i,j)|}$ ignores target movie $i$'s baseline quality $b_i$ and user $u$'s bias $b_u$. Switching to residual centering $\hat{r}_{ui} = b_{ui} + \frac{\sum \text{sim}(i,j)(r_{uj} - b_{uj})}{\sum |\text{sim}(i,j)|}$ lets neighbours predict *how much better or worse* user $u$ will like $i$ relative to `BiasBaseline`, dropping val RMSE by `-0.0343` (`0.9905 → 0.9562`).

### Q7. Why did `MatrixFactorization` win test RMSE (`0.9683`) yet lose to `BiasBaseline` (`0.0514`) on pure Top-10 `NDCG@10` (`0.0398`)?
- **Answer:** `MatrixFactorization` is trained to minimize squared error on **observed** ratings, not full-catalogue ranking loss. When asked to rank all `~1,600` unseen movies, rare movies with only `1–4` ratings can receive un-damped high bias/factor estimates and clip to `5.0`, occupying Top-10 slots even though they rarely appear as held-out test positives: on the held-out test split (`results/popularity_bias.csv`, `train + val` counts across `906` test users), **`18.4%`** of `MF`, **`28.4%`** of `ItemKNN`, and **`64.3%`** of `UserKNN` Top-10 slots fall on `< 5`-rating items (`20.4%` / `31.0%` / `63%` in Phase 3's `train`-only validation check). `BiasBaseline` shrinks rare items strongly (`λ_item = 10`, `0.0%` `< 5`-rating slots), keeping popular high-quality items near the top. That is why Role 3's `HybridRecommender` pairs `ItemKNN` with `ContentBased` + Bayesian popularity (`m = 500`) to win personalized Top-10 ranking (`NDCG@10 = 0.0802` on test).

### Q8. In `results/cf_significance.csv`, why do paired bootstrap (`p = 0.161`) and Wilcoxon (`p = 0.0229`) disagree on `MF` vs `ItemKNN` MSE?
- **Answer:** Across all `943` test users, the per-user MSE difference `MSE(MF) − MSE(ItemKNN)` has `mean = −0.0123`, `median = −0.0058`, and `std = 0.2623` (**21× larger** than the mean due to heavy-tailed user outliers like User `#36` `+1.755` vs User `#732` `−2.120`). Paired bootstrap tests the **mean** difference, so large variance makes the 95% CI `[-0.0287, +0.0043]` cross zero (`p = 0.161`). Wilcoxon signed-rank tests the **rank/median direction**, downweighting squared-error outliers, so MF's `52.4%` (`494/943`) user win rate is statistically detectable (`p = 0.0229`). Meanwhile on linear `MAE`, `ItemKNN` (`0.7665`) essentially ties `MF` (`0.7671`, `p = 0.815`) while giving `3.38×` higher coverage (`46.25%` vs `13.67%`).

### Q9. Why did Phase 4 keep the Phase 3 MF hyperparameters (`64` factors, `lr=0.015`, `reg=0.1`) after running 37 extra fits?
- **Answer:** In Phase 3, the winning MF point sat on the boundary of the grid (`64` factors, `lr=0.015`, `reg=0.1`). In Phase 4 (`src/final_cf.py`), we extended the validation-only search beyond every edge (`n_factors ∈ {64, 96, 128}`, `lr ∈ {0.015, 0.02, 0.03}`, `reg ∈ {0.1, 0.15, 0.2, 0.3}`, `n_epochs ∈ {30, 50, 80}`). The best extended point (`96` factors, `lr=0.015`, `reg=0.1`, `30` epochs) reached `0.94898` vs `0.94838` for Phase 3 — failing both to beat `0.94838` and the `min_gain = 0.001` rule, so Phase 3 settings were kept cleanly without overfitting validation.

### Q10. Why does `run_whatif(..., min_popularity=20)` take `71–407 ms` when `2 × recommend_for_profile(k=10)` takes only `0.6–80 ms`?
- **Answer:** Profiling each stage inside `src/whatif.py` shows two non-scoring overheads: (1) `build_item_lookup(items_df)` runs a row-wise Python `.apply(..., axis=1)` over all `1,682` movies once per `run_whatif` call (`~50–58 ms` fixed cost, accounting for most of `BiasBaseline`'s `71–112 ms`), plus `~12–14 ms` for popularity filtering, rank/delta merging, and genre-mix aggregation; and (2) when `min_popularity > 0` or `genre_prefs` is active, `src/whatif.py` passes `fetch_k = 1,682` to `recommend_for_profile()`, causing `ItemKNN` (`~78 ms`) and `UserKNN` (`~312 ms`) to generate `3,222` explanation strings even though `_call_model_profile` discards the `explanation` column (`raw[["movie_id", "score"]]`). Even with that overhead, every model stays well under the `2,000 ms` target (`0.07–0.41 s`).
