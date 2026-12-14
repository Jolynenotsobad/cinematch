# Role 3 — Presentation Slide Assets Index

**Owner:** Role 3 (Content-Based, Features, Hybrid, Diversity & What-If Lead)  
**Target Slides in `docs/CineMatch_Slides.pdf`:** Slide 5 (Content, Hybrid & MMR) and Slide 10 (Bonus 2: What-If Simulator)

| Asset File | Used For | Key Takeaway / Exact Numbers |
| :--- | :--- | :--- |
| `docs/figures/content_hybrid/11_role3_slide_summary.png` | **Executive Slide Asset (2-panel)** | Left: full Role 3 progression from raw genres (`0.0199`) → Set E (`0.0540`) → Hybrid (`0.0550`) → Hybrid+MMR (`0.0560`) + Held-Out Test (`0.0802` at ≥4, `0.0903` at 5★). Right: What-If Scenarios A–D `Jaccard@10` turnover & `< 250 ms` runtime. |
| `docs/figures/content_hybrid/02_feature_set_comparison.png` | Feature Engineering Ablation | `genre_decade` (`0.0253`) beats raw multi-hot (`0.0199`), TF-IDF (`0.0228`), and SVD (`0.0126–0.0204`); adding Bayes prior lifts to `0.0540`. |
| `docs/figures/content_hybrid/07_hybrid_alpha_tuning.png` | Hybrid `α` Sweep (Slide 5) | `ItemKNN + Content` peaks at `α = 0.2` (`0.0550` val `NDCG@10`), balancing accuracy and `22.47%` coverage. |
| `docs/figures/content_hybrid/08_hybrid_cold_start.png` | Switching Hybrid Justification | Switching `< 10` ratings to `ContentBased` beats weighted blend on `n = 0, 1, 3, 5` and beats pure Content at `n = 10`. |
| `docs/figures/content_hybrid/09_hybrid_mmr_tradeoff.png` | MMR Diversity Frontier (Slide 5) | `λ = 0.5` boosts `Diversity@10` by **+39.6%** (`0.4767 → 0.6653`) while lifting `NDCG@10` (`0.0550 → 0.0560`). |
| `docs/figures/content_hybrid/04_whatif_scenario_a.png` – `06_whatif_scenario_c.png`, `10_whatif_scenario_d_alpha.png` | Bonus 2 What-If Scenarios A–D (Slide 10) | Real `recommend_for_profile()` sensitivity in `60–240 ms` with explicit non-causation caveat. |
