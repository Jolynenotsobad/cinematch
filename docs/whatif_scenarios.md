# What-If Simulator Scenarios (Role 3, Bonus Task 2)

> **Mandatory Caveat:** *The simulator shows how the model responds to changed inputs; it does not establish causation or what the real user would enjoy.*

All four scenarios below were executed with `src/whatif.py` (`run_whatif`) calling the real `recommend_for_profile()` twice (before and after each perturbation, `seed = 42`): Scenarios A–C run on `ContentBased` (`train`, `69,963` ratings) and Scenario D runs on `HybridRecommender` (`train + val`, `80,000` ratings). Full reproducible code is in `notebooks/04_content_hybrid.ipynb`.

| Scenario | Starting Profile | Perturbation | Model | `Jaccard@10` | Turnover (New / Dropped) | Runtime |
| :--- | :--- | :--- | :--- | ---: | :---: | ---: |
| **A** | User #696 (Drama fan) | Add five 5★ Sci-Fi classics | `ContentBased` | **0.11** | 8 / 8 | 60.1 ms |
| **B** | User #584 (Sci-Fi fan) | Rerate 3 *Star Trek* films 5★ → 1★ | `ContentBased` | **0.43** | 4 / 4 | 239.7 ms |
| **C** | User #585 (Cold-start) | Grow history 3 → 20 ratings | `ContentBased` | **0.00** | 10 / 10 | 192.2 ms |
| **D** | User #196 (Hybrid) | Shift CF weight `α = 0.0 → 1.0` | `HybridRecommender` | **0.00** | 10 / 10 | 98.8 ms |

*Live `train + val` artifact check (matching `app/pages/5_What_If.py`):* Re-running Scenarios A–C on the committed `train + val` `artifacts/content_based.joblib` confirms the same qualitative shifts and sub-200 ms latency — Scenario A: `Jaccard@10 = 0.18` (7 new / 7 dropped, `175 ms`); Scenario B: `Jaccard@10 = 0.54` (3 new / 3 dropped, `80 ms`); Scenario C: `Jaccard@10 = 0.00` (10 new / 10 dropped, `75 ms`).

---

## Scenario A: Drama-Loving User Adds Five 5★ Sci-Fi Movies
- **Starting user:** User #696 (train history dominated by Drama, ≤ 5% Sci-Fi).
- **Perturbation:** Added five 5★ Sci-Fi classics (*Star Wars (1977)*, *Alien (1979)*, *Blade Runner (1982)*, *The Terminator (1984)*, *2001: A Space Odyssey (1968)*).
- **Quantitative response:**
  - `Jaccard@10` = **0.11** (8 new movies entered, 8 dropped, 2 retained)
  - Runtime: **60.1 ms** (< 2 s target)
- **Top-5 shift:**
  - **Original:** *Schindler's List (1993)*, *Fargo (1996)*, *Amadeus (1984)*, *The Shawshank Redemption (1994)*, *Pulp Fiction (1994)*
  - **Modified:** *Dr. Strangelove (1963)*, *Amadeus (1984)*, *Rear Window (1954)*, *Brazil (1985)*, *A Clockwork Orange (1971)*
- **Interpretation:** Because the five added 5★ ratings sit above the user's mean rating, their positive mean-centered weights pull the user's feature vector toward Sci-Fi and older/classic release decades, introducing classic Sci-Fi and satirical/dystopian titles (*Brazil*, *A Clockwork Orange*, *Dr. Strangelove*) while retaining high-prior classics (*Amadeus*).

![Scenario A genre mix shift](figures/content_hybrid/04_whatif_scenario_a.png)

---

## Scenario B: Sci-Fi Fan Rerates Favourite Anchor Movies from 5★ to 1★
- **Starting user:** User #584 (high Sci-Fi share in train history).
- **Perturbation:** Changed ratings of three favourite *Star Trek* Sci-Fi movies (*Star Trek: The Wrath of Khan (1982)*, *Star Trek IV: The Voyage Home (1986)*, *Star Trek VI: The Undiscovered Country (1991)*) from 4–5★ down to **1★**.
- **Quantitative response:**
  - `Jaccard@10` = **0.43** (4 new movies entered, 4 dropped, 6 retained)
  - Runtime: **239.7 ms** (< 2 s target)
- **Top-5 shift:**
  - **Original:** *Casablanca (1942)*, *The Graduate (1967)*, *Schindler's List (1993)*, *Sense and Sensibility (1995)*, *The Godfather (1972)*
  - **Modified:** *Schindler's List (1993)*, *The Shawshank Redemption (1994)*, *Casablanca (1942)*, *The Silence of the Lambs (1991)*, *Fargo (1996)*
- **Interpretation:** Flipping three Sci-Fi/Adventure movies to 1★ assigns negative mean-centered weights to their genre/decade vectors, penalising Action/Sci-Fi/Adventure candidates and shifting the Top-10 further toward prestige Drama and Thriller titles. Because the user's remaining ratings still anchor the profile, overlap stays moderate (`Jaccard@10 = 0.43`).

![Scenario B genre mix shift](figures/content_hybrid/05_whatif_scenario_b.png)

---

## Scenario C: Cold-Start User Grows from 3 Ratings to 20 Ratings
- **Starting user:** User #585, evaluated with only their first **3** chronological train ratings vs. their first **20** train ratings.
- **Perturbation:** Profile length increased from 3 ratings to 20 ratings.
- **Quantitative response:**
  - `Jaccard@10` = **0.00** (10 new movies entered, 10 dropped, 0 retained — complete list turnover)
  - Runtime: **192.2 ms** (< 2 s target)
- **Top-5 shift:**
  - **Original (3 ratings):** *Star Wars (1977)*, *Casablanca (1942)*, *The Empire Strikes Back (1980)*, *The African Queen (1951)*, *Return of the Jedi (1983)*
  - **Modified (20 ratings):** *Amadeus (1984)*, *Gandhi (1982)*, *Raging Bull (1980)*, *Dead Poets Society (1989)*, *Jean de Florette (1986)*
- **Interpretation:** With only 3 ratings (especially if ratings have low variance), the content profile is weak or near-zero and the Bayesian popularity prior dominates with broadly popular classics (*Star Wars*, *Casablanca*). Once 20 ratings accumulate, a clear 1980s Drama preference emerges and completely replaces the Top-10 list (`Jaccard@10 = 0.00`).

![Scenario C genre mix shift](figures/content_hybrid/06_whatif_scenario_c.png)

---

## Scenario D: Hybrid Blend `α = 0.0 → 1.0` (Pure Content to Pure CF)
- **Starting user:** User #196 (full `train + val` profile on the fitted `HybridRecommender`).
- **Perturbation:** Shifted the hybrid CF weight `α` from `0.0` (pure `ContentBased`) to `1.0` (pure residual `ItemKNN`), keeping the rating profile identical.
- **Quantitative response:**
  - `Jaccard@10` = **0.00** (10 new movies entered, 10 dropped, 0 retained — complete list turnover)
  - Runtime: **98.8 ms** (< 2 s target)
- **Top-5 shift:**
  - **Original (`α = 0.0`, Content + Bayes prior):** *One Flew Over the Cuckoo's Nest (1975)*, *Amadeus (1984)*, *Apocalypse Now (1979)*, *Casablanca (1942)*, *The Godfather (1972)*
  - **Modified (`α = 1.0`, Pure residual ItemKNN):** *They Made Me a Criminal (1939)*, *Aparajito (1956)*, *Shopping (1994)*, *Nemesis 2: Nebula (1995)*, *Ayn Rand: A Sense of Life (1997)*
- **Interpretation:** Pure CF (`α = 1.0`) ranks movies purely by predicted rating (`5.0`), surfacing rarely rated items whose few raters scored them high, whereas `α = 0.0` anchors on genre/decade similarity plus Bayesian popularity. Blending them at `α = 0.2` balances personalisation with reliability.

![Scenario D hybrid alpha shift](figures/content_hybrid/10_whatif_scenario_d_alpha.png)
