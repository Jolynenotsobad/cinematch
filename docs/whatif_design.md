# What-If Simulator Design (Role 3, Phase 3 / Bonus Task 2)

Owner: Role 3. UI integration: Role 6 (`app/pages/5_What_If.py`).

## 1. Goal & Scope
Let a user or grader interactively perturb a user profile (add, remove, or change ratings; adjust genre preference boosts; apply a minimum-popularity filter; or vary hybrid `alpha`) and inspect how the **real trained recommender** updates its Top-K list in under 2 seconds.

**Mandatory caveat (shown in UI and all scenario write-ups):**
> *The simulator shows how the model responds to changed inputs; it does not establish causation or what the real user would enjoy.*

## 2. Interface (`src/whatif.py`)

```python
run_whatif(
    model: BaseRecommender,
    original_profile: dict[int, float],
    modified_profile: dict[int, float],
    items_df: pd.DataFrame,
    k: int = 10,
    min_popularity: int = 0,
    item_counts: dict[int, int] | None = None,
    genre_prefs: dict[str, float] | None = None,
    orig_hybrid_alpha: float | None = None,
    mod_hybrid_alpha: float | None = None,
) -> WhatIfResult
```

### Inputs
- **Starting profile:** either an existing MovieLens user's rating history from the model's exact fit split (`train` or `train + val`), or a custom `{movie_id: rating}` profile.
- **Perturbations:** edit ratings (`1..5`), add unseen movies, remove rated movies, add genre-preference boosts (`-1.0..+1.0`), filter by minimum training rating count, change `K`, or vary hybrid `alpha` (`0..1`).

### Execution Guarantee
- Calls the real `model.recommend_for_profile(...)` twice: once for `original_profile` and once for `modified_profile`.
- Uses precomputed matrices (no model refitting per click) so total runtime stays well under 2 seconds (typically < 50 ms for `ContentBased`).

### Outputs (`WhatIfResult`)
| Field | Description |
|---|---|
| `original_recs`, `modified_recs` | Top-K DataFrames (`rank`, `movie_id`, `title`, `release_year`, `genres`, `score`) |
| `comparison` | Full outer join with `status` (`moved_up`, `moved_down`, `unchanged`, `new`, `dropped`), `orig_rank`, `mod_rank`, `rank_delta`, `orig_score`, `mod_score`, `score_delta` |
| `jaccard_at_k` | Overlap `|A ∩ B| / |A ∪ B|` in `[0, 1]` |
| `n_new`, `n_dropped`, `n_retained` | List turnover counts |
| `genre_mix` | Genre counts and shares before vs. after (`original_count`, `modified_count`, `delta_count`) |
| `elapsed_seconds` | Wall-clock runtime of both calls + diff computation |
| `caveat` | Standard non-causality disclaimer |

## 3. Visualizations (`app/pages/5_What_If.py`)
1. **KPI strip:** `Jaccard@K`, New Movies Entered, Movies Dropped, Runtime (ms).
2. **Side-by-side Top-K tables** + **Rank & Score Changes table**.
3. **Rank movement slope chart** (retained movies, colored by moved up / moved down / unchanged).
4. **Score-delta horizontal bar chart** (`mod_score - orig_score`).
5. **Genre-mix grouped bar chart** (Original vs. Modified Top-K).
