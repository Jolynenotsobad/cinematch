# Role 2 — Presentation Slide Assets Index

**Owner:** Role 2 (Collaborative Filtering & Matrix Factorization Lead)  
**Target Slides in `docs/CineMatch_Slides.pdf`:** Slide 4 (Collaborative Filtering & Matrix Factorization) and Slide 10 / 11 (Architecture & Live Demo Walkthrough)

| Asset File | Used For | Key Takeaway / Exact Numbers |
| :--- | :--- | :--- |
| `docs/figures/collab_filtering/03_role2_slide_summary.png` | **Slide 4 Executive Graphic (2-panel)** | Left: Held-out test RMSE progression (`GlobalMean 1.2099 → BiasBaseline 0.9989 → UserKNN 0.9878 → ItemKNN 0.9744 → Matrix Factorization 0.9683`, MAE `0.7665` for ItemKNN). Right: Test catalogue coverage (`ItemKNN 46.25%`, `UserKNN 19.08%`, `MF 13.67%`, `Bias 3.39%`) + warmed-up `recommend_for_profile` speed (`0.3–41.2 ms` vs `2,000 ms` target). |
| `docs/figures/collab_filtering/01_knn_rmse_vs_k.png` | **KNN Tuning & Residual Ablation (Slide 4 / Backup)** | Validation RMSE vs `k ∈ {10, 20, 40, 80}`: residual `ItemKNN` (`k=40, lam=0`, `0.9562`) beats `BiasBaseline` (`0.9805`), `UserKNN` (`centered_cosine, k=40, lam=10`, `0.9719`), and raw non-residual `ItemKNN` (`0.9905`). |
| `docs/figures/collab_filtering/02_mf_rmse_vs_factors.png` | **Latent Factors & Phase 4 Grid Extension (Report / Backup)** | Biased FunkSVD (`64 factors, lr=0.015, reg=0.1, epochs=30`) reaches `0.9484` validation RMSE, outperforming zero-imputed `TruncatedSVD` (`1.0457–1.0554`). Extended Phase 4 grid (`96, 128` factors; `lr` up to `0.03`; `reg` up to `0.3`; `epochs` up to `80`) reaches `0.9490`, keeping Phase 3 settings (`min_gain = 0.001`). |

## Slide 4 Key Talking Points
- **Rating accuracy winner:** `MatrixFactorization` achieves the lowest held-out test **RMSE (`0.9683`)**, beating `BiasBaseline` (`0.9989`, $p < 0.001$) and `UserKNN` (`0.9878`, $p < 0.001$).
- **Best Hybrid backbone:** Residual `ItemKNN` achieves the lowest test **MAE (`0.7665`)**, **3.38× higher catalogue coverage (`46.25%` vs `13.67%`)**, `~2–6 ms` profile inference, and concrete *"Because you rated X"* explanations — making it Role 3's winning Hybrid CF backbone.
- **App readiness:** All four CF `.joblib` artifacts are under `7 MB` (`0.15–6.90 MB`), load via `load_model_registry()`, run `recommend_for_profile` in `< 50 ms` across 1–100 ratings, and never cite disliked (`1/5`, `2/5`) movies as positive evidence.
