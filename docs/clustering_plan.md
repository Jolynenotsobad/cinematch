# Clustering plan (Role 4, Audience Mining)

**Goal:** find groups of users with similar taste and activity, describe each group, and use the groups to recommend movies to new users.

**Rule for everything below:** features, scaler, PCA and clusters are fitted on **train only** (69,963 ratings, 943 users). Validation is used to compare options and test only for the final numbers.

## 1. User features

One row per user, built from train by `build_user_features()`.

| Feature | Why |
|---|---|
| `log_count`: log of the number of ratings | Separates light and heavy users. The log reduces the effect of a few very active users. |
| `mean_rating` | Generous or strict rater |
| `rating_std` | Rates everything alike, or uses the whole scale |
| 18 genre shares | Part of the user's ratings in each genre. This is the taste profile. |

The genre "unknown" is left out because only two movies have it. A movie can have several genres, so the shares of one user can add up to more than 1.

**Computed but not used as input**

| Feature | Reason |
|---|---|
| `share_high` (share of ratings 4 or higher) | Correlation of 0.94 with `mean_rating` in train. Keeping both would count the same information twice. |
| `log_span` (days between first and last rating) | Most users gave all their ratings within one day, and a new user in the app has no history to compute it from. |
| Age, gender, occupation | Used only to describe the clusters afterwards. If they were inputs, finding that a cluster is "mostly students" would be circular. One extra experiment adds them. |

## 2. Preprocessing
1. Log-transform the rating count.
2. `StandardScaler`, so that a share between 0 and 1 and a count in the hundreds have the same weight. K-Means and Ward use distances, so the scale matters.
3. Check correlations above 0.9. In train, only `share_high` and `mean_rating` pass this limit.

## 3. Methods

| Method | Settings |
|---|---|
| K-Means | k from 2 to 10, `n_init=10`, seed 42 |
| Hierarchical | Ward linkage, dendrogram, cut at the chosen k |
| PCA | Enough components for 90% of the variance, and 2 components for the plot |

K-Means is run on the scaled features and on the PCA features, and the two results are compared.

## 4. How k will be chosen
The rule is fixed before looking at the final results:

1. Compute inertia (elbow), silhouette, Davies-Bouldin and Calinski-Harabasz for every k.
2. **Stability:** cluster again on 20 bootstrap samples and compare with the Adjusted Rand Index (ARI). Drop any k with an average ARI below 0.8.
3. **Size:** drop any k with a cluster smaller than 5% of the users (47 users).
4. From the remaining values, prefer the one whose clusters are easiest to describe and use, and report its silhouette next to the best one.

Silhouette alone is not enough. It often prefers k = 2, which would only say "two kinds of users" and would not help recommendations.

**What we expect:** a first look at train gives silhouette values of about 0.1 on the scaled features. The groups overlap, because taste changes gradually from one user to another. The clusters are a useful summary, not natural separate groups, and the report must say so.

Silhouette values are compared only inside the same feature space. A higher value after PCA does not by itself mean better clusters, so PCA is also judged by stability and agreement (ARI) with the full features.

## 5. Describing the clusters
For each cluster: size, average rating, activity, demographic mix, favourite movies (with a minimum number of ratings) and top genres by **over-representation** (share in the cluster divided by share over all users). Drama is the top genre by count for many users, so the raw count would give the clusters the same description.

Names come from these results, not before them. Saved as `results/cluster_profiles.csv` with at least the columns `cluster, name, size, mean_rating, top_genres`. The assistant reads this file.

## 6. Using the clusters
- **Cold start (`ClusterColdStart`):** a new user rates a few movies or picks genres, gets the nearest centroid, and receives the top movies of that cluster by Bayesian weighted rating. It follows `BaseRecommender`.
- **Short profiles:** with 3 ratings, the rating count and the standard deviation say nothing about taste. `assign_cluster()` sets them to the train average, so the genres and the mean rating decide.
- **Cluster-aware CF (Phase 4):** search for neighbours only inside the cluster, then compare accuracy and speed with the normal user-KNN. Done in `src/cluster_knn.py`; the result is in section 5.6 of the report.

**Test of usefulness:** `ClusterColdStart` must beat the popularity baseline on NDCG@10 for users with shortened histories. If it does not, we report that.

## 7. Who we depend on

| Needed | From | When |
|---|---|---|
| Split files | Role 1 (`python -m src.make_splits`) | Available |
| Evaluation harness | Role 5 | Phase 4 |
| User-KNN | Role 2 | Phase 4 |
| App pages | Role 6 | Phase 5 |
