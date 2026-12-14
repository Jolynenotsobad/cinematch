# Role 3 — Plain-Language 1-Page Summary & Mock-Viva Q&A

**Owner:** Role 3 — Content-Based, Features, Hybrid, Diversity & What-If Lead  
**Purpose:** (1) A plain-language 1-page explainer for all teammates to read before the viva (Playbook Section 9.4), and (2) exact answers to the Playbook's viva questions and deep technical follow-ups (Playbook Section 5 & Section 11.7).

---

## Part 1 — Plain-Language 1-Page Summary (For All Teammates)

### What Role 3 Built (5 Connected Pieces)
1. **Shared Feature Engineering (`src/features.py`):** Builds clean, train-only feature tables for both movies (`1,682 × 47`: 19 multi-hot genres, 19 TF-IDF genres, release year/decade, rating count, mean/std rating, Bayesian weighted score) and users (`943 × 46`: activity, rating stats, 19 genre shares, 19 genre rating deviations, Shannon genre entropy, time span). Demographics are excluded from recommendation inputs.
2. **Ranking Baselines & `ContentBased` (`src/ranking_baselines.py`, `src/content_hybrid.py`):**
   - Built `MostRatedRecommender` and tuned the Bayesian weighted rating prior (`m = 500`, lifting validation `NDCG@10` from `0.0000` at `m = 0` to `0.0603` at `m = 500`).
   - Built `ContentBased`: represents each user as a mean-centered, L2-normalized weighted sum of the movies they liked (positive weight) minus the movies they disliked (negative weight), scores every unseen movie by cosine similarity, and breaks exact genre ties using Bayesian popularity.
   - Tested 5 feature sets (A–E) on validation: `genre_decade` (`0.0253`) beat raw genres (`0.0199`), TF-IDF (`0.0228`), and SVD-compressed genres (`0.0126–0.0204`), and blending in the Bayesian popularity prior (`prior_weight = 0.5`, Set E) lifted validation `NDCG@10` to **`0.0540`** while covering `385` unique movies (**6×** popularity baselines).
3. **Weighted & Switching `HybridRecommender` (`src/content_hybrid.py`):**
   - Blends collaborative filtering and content scores as `score = α · norm(CF) + (1 − α) · norm(Content)` using per-user min-max normalization over the full unseen catalogue, plus a **switching rule** that routes users with `< 10` ratings straight to `ContentBased`.
   - Swept `α = 0.0..1.0` on validation across both `ItemKNN` and `MatrixFactorization` backbones (`minmax` and `zscore`): **`ItemKNN (residual) + ContentBased`, `α = 0.2`, `minmax`, `switching_threshold = 10`** won validation (`NDCG@10 = 0.0550`, `HitRate@10 = 0.2546`).
   - On Role 5's held-out test set (`20,000` ratings, `906` users), `Hybrid` achieved **`NDCG@10 = 0.0802`** (statistically beating both `ContentBased` `0.0772`, $p = 0.0020$, and `ItemKNN` `0.0381`, $p = 0.0005$), **`21.34%` catalogue coverage** (**5×** `MostRated`), **`0.8089` personalisation**, the **lowest cold-item RMSE (`1.1624`) and zero-shot RMSE (`1.2757`)** of all 9 models, and **overtook `MostRated` (`0.0903` vs `0.0865`) when only 5★ favorites count (`rating >= 5`)**.
4. **MMR Diversity Re-Ranking (`mmr_rerank`):**
   - Measures intra-list diversity as `1 − mean pairwise genre cosine similarity` and re-ranks the top-50 candidates using Maximal Marginal Relevance (`λ · relevance − (1 − λ) · max_sim_to_selected`).
   - At **`λ = 0.5`**, intra-list diversity on the winning Hybrid jumps **+39.6%** (`0.4767 → 0.6653`) while validation `NDCG@10` actually edges **up** (`0.0550 → 0.0560`) and `HitRate@10` rises (`0.2546 → 0.2627`) by breaking genre monoculture.
5. **Bonus Task 2 — What-If Sensitivity Simulator (`src/whatif.py`, `app/pages/5_What_If.py`):**
   - Runs the **real** `recommend_for_profile()` twice (original vs. modified ratings, genre sliders, or hybrid `α`) in **`60–240 ms`** (`< 2 s` target), showing side-by-side Top-K lists, rank deltas, `Jaccard@10` turnover, and genre-mix shifts across 4 documented MovieLens 100K scenarios (`docs/whatif_scenarios.md`), always labeled with a prominent **non-causation caveat**.

---

## Part 2 — Official Playbook Viva Questions (Be Ready to Answer)

### Q1. Why use cosine similarity for user content profiles?
- **Answer:** Users rate very different numbers of movies (from 20 to 737 in MovieLens 100K), so the raw sum `sum((r - mean_u) * item_vec)` has a much larger Euclidean magnitude for heavy raters than for light raters. Cosine similarity divides by the L2 norms of both the user profile and the movie vector, measuring only the **angle (taste direction)** rather than rating volume. Mean-centering before summing ensures liked movies (`r > mean_u`) pull the profile toward their genres/decades while disliked movies (`r < mean_u`) push the profile away.

### Q2. Why did score ties appear in `ContentBased`, and how did you break them?
- **Answer:** MovieLens 100K only has 19 coarse binary genre flags, and **49.5%** of movies belong to a single genre (e.g., hundreds of movies are simply `"Drama"` or `"Comedy"`). Every movie sharing the same genre+decade vector gets the exact same cosine similarity to a user profile. Without tie-breaking, arbitrary order (like `movie_id`) would surface obscure 1-rating movies. We break exact ties deterministically by **`(score desc, bayes_score desc, movie_id asc)`**, preferring well-supported, high-quality movies whenever content similarity is equal, and we also added the Bayesian prior (`prior_weight = 0.5`) directly into Set E.

### Q3. How did you pick `α = 0.2` for the Hybrid recommender?
- **Answer:** Strictly on the **validation split** (`868` users, `test` untouched) by sweeping `α ∈ {0.0, 0.1, ..., 1.0}` across both `ItemKNN` and `MatrixFactorization` backbones and both `minmax` and `zscore` per-user normalisations (`results/hybrid_tuning.csv`, Figure `07_hybrid_alpha_tuning.png`). `ItemKNN + ContentBased` peaked at **`α = 0.2`** (`NDCG@10 = 0.0550`, `HitRate@10 = 0.2546`, `Coverage = 22.47%`; `zscore` tied at `0.0551` with lower HitRate `0.2523` and unbounded scores, so `minmax` was kept for `[0, 1]` scale consistency). When evaluated once on the held-out test set, `α = 0.2` delivered a statistically significant `NDCG@10` lift over both pure Content (`+0.0030`, $p = 0.0020$) and pure ItemKNN (`+0.0420`, $p = 0.0005$).

### Q4. What does the What-If simulator prove — and what does it NOT prove?
- **Answer:** It proves **model sensitivity (counterfactual behaviour of the algorithm)**: given a specific change to a user's input ratings, genre sliders, or hybrid weight `α`, it shows exactly how the real `recommend_for_profile()` ranking shifts (`Jaccard@10`, rank deltas, genre mix). It does **NOT** establish **causation** or prove what a real human viewer would actually watch or enjoy if they had rated those movies differently — only an online A/B test or user study can measure real viewer satisfaction.

---

## Part 3 — Deep Mock-Viva Follow-Up Questions

### Q5. Why did MMR diversity re-ranking at `λ = 0.5` actually *increase* `NDCG@10` — did that gain hold on held-out test, and is MMR active in the app?
- **Answer:** Without MMR, `ContentBased` and `Hybrid` often pack multiple slots of the Top-10 list with near-duplicate movies from the user's single dominant genre. Because users' held-out relevant movies span multiple genres (mean user genre entropy is `3.31` bits), spreading the Top-10 slots across distinct genres at `λ = 0.5` reduces redundant misses:
  - **On validation (`868` users):** `NDCG@10` rises `0.0550 → 0.0560`, `HitRate@10` rises `0.2546 → 0.2627`, and `Diversity@10` jumps **+39.6%** (`0.4767 → 0.6653`).
  - **On held-out test (`906` users):** The gain holds and strengthens — `NDCG@10` rises **`0.0802 → 0.0832`**, `HitRate@10` rises **`0.3664 → 0.3918`**, and `Diversity@10` jumps **+41.8%** (`0.4718 → 0.6688`).
  - **In the Streamlit app (`app/pages/2_Recommend.py`):** Base `Hybrid` (`results/model_comparison.csv`) is served by default so live UI rankings maintain exact 1-to-1 golden parity with `results/reference_predictions.csv`, while `mmr_rerank()` lives in `src/content_hybrid.py` as a clean post-processing re-ranker ready to wire behind an optional diversity slider.

### Q6. Why did you choose `switching_threshold = 10` for the switching hybrid?
- **Answer:** Both by Playbook protocol and empirical validation (`results/hybrid_switching_cold_start.csv` & `results/cold_start_curves.csv`, 5-fold user cold-start). For users with `n ∈ {0, 1, 3, 5}` known ratings, collaborative neighbours are noisy and the pure weighted hybrid trails `ContentBased` at every single point (`0.0369–0.0532` vs `0.0384–0.0555`). At **`n = 10`**, collaborative signals stabilize and the weighted hybrid overtakes pure `ContentBased` (`0.0412` vs `0.0402` on the 7-model study; `0.0421` vs `0.0413` on Role 3's curve), making `n = 10` the exact empirical crossover.

### Q7. Why do pure CF models (`ItemKNN` `0.0381`, `MF` `0.0398`) trail `ContentBased` (`0.0772`) on full-catalogue `NDCG@10` despite winning `RMSE` (`0.9683`)?
- **Answer:** Explicit-rating CF minimizes squared error on *observed* ratings. When asked to rank all ~1,600 unseen movies, it pushes rare movies with 1–3 five-star ratings (e.g., *They Made Me a Criminal*, *Shopping* in What-If Scenario D) to the top of the list. Those niche titles almost never appear in a user's held-out test set. `ContentBased` (Set E) and `Hybrid` anchor those CF signals with genre/decade fit and Bayesian popularity (`m = 500`), eliminating noisy long-tail spikes while keeping `5×` the coverage of `MostRated`.

### Q8. How did you ensure What-If genre preference sliders behave consistently across models with completely different score scales?
- **Answer:** In `src/whatif.py` (`_call_model_profile`), raw model scores vary hugely — `ContentBased` is in `[0, 1]`, `ItemKNN`/`MF` are in `[1, 5]`, and `MostRated` reaches `~500`. Rather than adding raw slider weights directly onto unnormalized scores, we scale each genre boost proportionally to the candidate pool's observed score span (`max(score) - min(score)`, with a safe floor of `1.0` for constant scores), so a `+0.5` Sci-Fi slider produces a comparable relative shift across every model in the registry.

### Q9. How do you know the vectorized fast path (`_blend_vectors`) in `HybridRecommender` produces identical rankings to the table merge (`_blend_tables`)?
- **Answer:** Both paths align CF scores onto the candidate catalogue, impute movies unseen in `train` with `nanmin` of the candidate CF scores prior to `minmax`/`zscore` normalization, and apply the exact same deterministic tie-break `(-score, movie_id)`. `tests/test_content_hybrid.py::test_hybrid_blend_vectors_matches_blend_tables_including_unseen_items` explicitly asserts `assert_frame_equal(..., rtol=1e-6, atol=1e-6)` between both paths across `minmax` and `zscore`, `recommend()`, and `recommend_for_profile()` with `>= 10` ratings — including movies present in `items` but unseen in `train`.

### Q10. Why did SVD-reduced genre features (Set D) perform *worse* than `genre_decade` (Set B)?
- **Answer:** The raw genre space has only 19 dimensions and is already compact and semantically orthogonal. Truncating it to `k = 5` (`0.0126`) or `k = 10` (`0.0204`) throws away fine-grained niche genre signals (like Film-Noir, Horror, or Animation) without solving any curse of dimensionality, whereas adding release decade (`Set B`, `0.0253`) injects orthogonal era preference signal and doubles intra-list diversity (`0.2249` vs `0.1113`).
