# Feature plan (Role 3, Phase 1)

Owner: Role 3. Consumers: Role 4 (clustering), Role 2 (optional model inputs), Role 5 (analysis).
Implementation lands in Phase 2 in `src/features.py`. Nothing here is a result yet; it is the plan we agree on first.

## 1. Rules for every feature

1. **Train only.** Any statistic derived from ratings (counts, means, shares, entropy, popularity) is computed from the training split. Validation and test ratings never enter a feature. For the final run, features are rebuilt from train + validation, and test is still untouched.
2. **Metadata is allowed everywhere.** Genres, release year and user demographics are attributes, not outcomes, so they may be computed on the full item and user tables.
3. **Original MovieLens IDs** are the index of every table (`movie_id`, `user_id`).
4. **Missing values:** one movie has no release date (so no release year). Impute with the median release year of the items and add no extra flag, since a single item is not worth a new column. Users or movies with no training ratings get NaN for rating-derived features, and the consumer must handle that (fallback to global statistics).
5. Every feature in this plan has a one-line reason. A feature with no stated reason is removed.

## 2. Item features (`build_item_features(train, items)`)

| Feature | Definition | Why it is useful | Used by |
|---|---|---|---|
| `genre_*` (19 columns) | Multi-hot flags from `u.item` (includes `unknown`) | The only content signal in the data; core of the content model | Content model, hybrid, diversity |
| `genre_tfidf_*` | Genre flag multiplied by IDF = log(N / (1 + df)), where N is the number of movies and df the number of movies with that genre | Rare genres (Film-Noir, Documentary) tell more about taste than Drama, which covers a huge share of the catalogue | Content model |
| `n_genres` | Number of genres on the movie | Separates single-genre from cross-genre movies | Analysis, diversity |
| `release_year`, `decade` | From `release_date` (median-imputed for the one missing value) | Taste often follows era; used in one feature-set experiment | Content model, EDA |
| `n_ratings`, `log_n_ratings` | Count of training ratings | Popularity signal and reliability of the item mean; the log reduces the long-tail skew | Popularity, hybrid, novelty |
| `mean_rating` | Mean training rating | Quality signal, noisy for rarely rated movies | Baselines, analysis |
| `bayes_score` | Weighted rating WR = v/(v+m)·R + m/(v+m)·C (v = count, R = item mean, C = global mean, m tuned on validation) | Stable quality score that does not over-trust movies with a handful of ratings | Popularity baseline, tie-breaks, hybrid prior |
| `std_rating`, `share_high` | Standard deviation of ratings and share of ratings of 4 or more | Polarising movies vs consensus movies; `share_high` mirrors the relevance threshold | Analysis |

## 3. User features (`build_user_features(train, items)`)

Role 3 owns this function. Role 4 imports it and adds only the clustering-specific steps (log transforms, scaling, selection) in `src/clustering.py`, so there is a single definition of each feature.

| Feature | Definition | Why it is useful | Used by |
|---|---|---|---|
| `n_ratings`, `log_n_ratings` | Number of training ratings | Activity level; strongly skewed, so the log is used for clustering | Clustering, cold-start thresholds |
| `mean_rating`, `std_rating` | Mean and standard deviation of the user's ratings | Rater bias (generous vs harsh) and how much they use the scale | Clustering, bias baselines |
| `share_high` | Share of ratings of 4 or more | How many items the user would count as relevant | Clustering, analysis |
| `genre_share_*` (19) | Share of the user's ratings that fall in each genre | Taste profile by exposure; sums to more than 1 because movies carry several genres, so it is normalised by the user's rating count | Clustering, content profile |
| `genre_mean_dev_*` (19) | User's mean rating in the genre minus the user's overall mean (0 when the user has no ratings in that genre) | Taste by preference, separated from exposure and from rater bias | Content profile, clustering experiment |
| `genre_entropy` | Shannon entropy of the normalised `genre_share_*` | Narrow vs broad taste; also a diversity target for re-ranking | Clustering, diversity analysis |
| `time_span_days`, `ratings_per_day` | Last minus first training timestamp, and activity rate | Casual vs sustained users | Clustering |
| `age_bin`, `gender`, `occupation` | From `u.user` | Interpretation of clusters and group-level error analysis | **Interpretation only**, plus one clearly labelled comparison experiment in Role 4's notebook |

Demographics are not used to make recommendations or to form the main clusters, which avoids circular conclusions and keeps the app from profiling people by demographic group.

## 4. User profile vector for the content model

For user *u*, profile(u) = sum over rated movies of (rating − user mean) × item genre vector, then L2-normalised. Liked movies add to the profile and disliked ones subtract from it. Score = cosine(profile, item vector). The same function builds profiles for new users in the app and in What-If (from a `{movie_id: rating}` dict), so the logic exists once.

Edge cases to handle and test:
- a user whose ratings are all equal to their mean produces a zero profile, so the model falls back to the Bayesian popularity score;
- a movie with a zero genre vector scores 0;
- many movies share a genre vector, which creates exact ties, so ties are broken by `bayes_score`, then by `movie_id`, for a deterministic list.

## 5. Feature-set comparison (Phase 2 to 3)

All sets use the same content model, the same split and the same candidate rule. Selection is made on **validation NDCG@10**, with Recall@10 and intra-list diversity reported next to it. The test set is not used to choose.

| Set | Item representation | Question it answers |
|---|---|---|
| A | Raw genre multi-hot (19) | Baseline for the content model |
| B | A + decade (one-hot) | Does era add anything? |
| C | TF-IDF genre weights | Does down-weighting common genres help? |
| D | C reduced with truncated SVD (k = 5, 10) | Does a compact representation lose or gain accuracy? |
| E | Best of A to D + `bayes_score` as a prior | How much does popularity help a coarse content signal? |

Redundancy checks before modelling: drop one of any user-feature pair with |correlation| above 0.9, and drop features with near-zero variance on the training users.

## 6. Open questions to settle with the team

- **R4:** do you agree that `build_user_features` lives in `src/features.py` and you import it? If not, we split it by feature group before Phase 2 starts.
- **R2:** do you want item features (`log_n_ratings`, `decade`) as inputs to matrix factorization, or only pure ratings?
- **R5:** is `bayes_score` with tuned *m* the popularity baseline we report, with `MostRatedRecommender` as the simpler reference?
- **R1:** please confirm the real counts (items with missing release date, movies with zero genre flags) once the real data has been loaded.
