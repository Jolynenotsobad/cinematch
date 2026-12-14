# Role 6 — Presentation Slide Assets Index

**Owner:** Role 6 (Deployment & Integration Lead)  
**Target Slides in `docs/CineMatch_Slides.pdf`:** Slide 10 (System Architecture & Engineering Quality) and Slide 11 (Live Demo Walkthrough)

---

## Slide 10 — System Architecture & Engineering Quality

| Verification / Component | Measured Evidence | Target / Gate | Source |
| :--- | :--- | :--- | :--- |
| **Shared Core Package (`src/`)** | Notebooks, `src/train_all.py`, and all 8 Streamlit UI views import the exact same `src/` classes | Zero train–serving skew | `src/app_helpers.py` |
| **Verified `.joblib` Envelopes** | All 9 models saved with `schema_version=1`, `fit_split`, SHA-256 `split_hash`, `seed=42`, `relevance_threshold=4` | Reject stale/mismatched pickles | `src/app_helpers.py` (`load_model_registry`) |
| **Artifact Footprint (`artifacts/`)** | `most_rated` `0.11 MB` to `hybrid` `7.40 MB` (`item_knn` `6.90 MB`, `user_knn` `4.23 MB`) | Every file strictly `< 20 MB` | `artifacts/*.joblib` |
| **Golden Parity Check** | `verify_registry_against_reference()` asserts exact movie IDs & scores (`rtol=1e-5`) | `0` mismatches | `results/reference_predictions.csv` |
| **Profile Inference Speed** | CF models `0.3–47.2 ms` (`recommend_for_profile`), What-If scenarios `60–411 ms` | `< 2,000 ms` target | `src/whatif.py`, `results/cf_final_test.csv` |
| **Automated Quality Gate** | `233 passed` across full `pytest` suite + cold deep-link checks for both `streamlit run` and `python -m streamlit run` + GitHub Actions CI | Green before every merge to `main` | `.github/workflows/ci.yml`, `tests/` |

### Slide 10 Key Talking Points
- **Single source of truth:** Streamlit never re-implements algorithms; it unpickles verified `src/` artifacts and checks SHA-256 `split_hash` against the live splits at startup.
- **No silent UI lies:** User histories, exclusion rules, and What-If baselines automatically match each selected model's `fit_split` (`train + val` vs. `train`); the Smart Assistant reports when Gemini falls back to keywords.
- **Cold deep-link safety:** Both `streamlit run app/app.py` and `python -m streamlit run app/app.py` resolve `app` as a package and load any subpage directly without `ModuleNotFoundError`.

---

## Slide 11 — Live Demo Walkthrough (`docs/demo_script.md`)

1. **Home & Readiness (`app/app.py`):** Show MovieLens 100K KPIs (`100,000` ratings, `943` users, `1,682` movies, `93.7%` sparsity) and `9 / 9` verified models in the **Model Registry Status** table.
2. **Recommend (`2_Recommend.py`):**
   - Existing User (`#1` or `#196`) on `Hybrid` -> Top-10 unseen recommendations + resolved titles in *Why Recommended*.
   - Cold-Start Favorite Genres (`Sci-Fi`, `Thriller`) -> instant onboarded list.
3. **Audience Segments (`3_Audience_Segments.py`):** Show the 4 persona cards, 2D PCA projection, and **Find your segment** interactive rating demo.
4. **Bonus 2 — What-If Simulator (`5_What_If.py`):** Perturb ratings or shift `α = 0.0 → 1.0` -> live `Jaccard@10`, rank-delta slope chart, and non-causation caveat (`< 250 ms`).
5. **Bonus 1 — Smart Assistant (`6_Assistant.py`):** Ask *"Which model has the best RMSE?"* (grounded test result + evidence expander) and *"Who directed Toy Story?"* (clean refusal).
