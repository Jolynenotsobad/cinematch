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
