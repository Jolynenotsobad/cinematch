# 5. Audience Mining

## 5.1 Goal and features

We group the 943 users by taste and rating behaviour, describe each group, and test whether the groups help new users. Everything is fitted on train only.

Each user is described by 21 features: the log of the rating count, the mean rating, the standard deviation of the ratings, and the share of their ratings in each of 18 genres. All features are standardised, because K-Means and Ward use distances. The share of ratings of 4 or higher is left out because it repeats the mean rating (correlation 0.94). Age, gender and occupation are used only to describe the groups afterwards.

## 5.2 Choosing the number of clusters

| k | Silhouette | Smallest cluster | Stability (ARI, 100 bootstrap samples) |
|---|---|---|---|
| 2 | 0.118 | 434 | 0.72 |
| 3 | 0.104 | 237 | 0.79 |
| **4** | **0.104** | **155** | **0.76** |
| 5 | 0.097 | 100 | 0.67 |
| 6 | 0.073 | 68 | 0.53 |

![Metrics for each k](../figures/clustering/01_compare_k.png)

There is no sharp elbow and silhouette is low for every k, so the groups overlap. From k = 7 the smallest cluster has fewer than 5% of the users.

Our plan asked for a stability of at least 0.8, and no k reaches it. We chose **k = 4**. It is only 0.03 less stable than k = 3, and it separates action and science-fiction viewers from family and animation viewers, which k = 3 puts together. The clusters are therefore a summary of gradual differences in taste, not separate natural groups.

## 5.3 PCA and hierarchical clustering

PCA needs 14 of 21 components for 90% of the variance. K-Means on these components gives almost the same groups (ARI 0.99), so we keep the original features, which are easier to explain.

Ward hierarchical clustering agrees only partly with K-Means (ARI 0.33) and has a lower silhouette (0.075 against 0.104). Ward never undoes a merge, and with overlapping groups this leads to different borders. We use K-Means, which also assigns a new user directly to the nearest centre.

![Clusters on two principal components](../figures/clustering/03_clusters_pca.png)

## 5.4 The four segments

Genres are compared with the average user: x2.1 means 2.1 times the average share.

| Segment | Users | Mean rating | Median ratings in train | Over-represented genres | Median age | Women |
|---|---|---|---|---|---|---|
| Mystery & Horror viewers | 221 | 3.54 | 22 | Mystery x2.1, Horror x1.8, Thriller x1.5 | 30 | 30% |
| Drama & Romance viewers | 332 | 3.70 | 56 | Drama x1.2, Romance x1.1, Comedy x1.1 | 36 | 30% |
| Animation & Children's viewers | 235 | 3.59 | 96 | Animation x2.3, Children's x2.1, Musical x1.8 | 29 | 34% |
| Adventure & Sci-Fi viewers | 155 | 3.68 | 38 | Adventure x1.8, Sci-Fi x1.8, Action x1.7 | 28 | 18% |

![Genre share compared with the average user](../figures/clustering/05_genre_profile.png)

The names describe a tendency: every group still watches a lot of Drama. The Animation & Children's group holds the most active users, who reach small genres more often because they rate more movies. The Mystery & Horror group holds the lightest raters, and its typical movies are releases of 1997, so part of it may be people who rated the new movies of that time.

## 5.5 Are the segments useful for new users?

`ClusterColdStart` assigns a new user to a segment from a few ratings or chosen genres and recommends the best rated movies of that segment. In a short profile a movie counts for its genres by its stars minus 1, so one loved drama outweighs three disliked action movies. We tested it on validation with users the models had never seen, showing only their first 5 ratings (868 users).

| Model | NDCG@10 | Different movies shown |
|---|---|---|
| Most rated | 0.064 | 66 |
| Popularity, weighted rating (m = 100) | 0.052 | 64 |
| Cluster cold start (m = 100) | 0.053 | 122 |

The segments do not improve accuracy. The cluster model is level with the weighted popularity list and significantly below the most rated list (difference -0.011, 95% interval -0.020 to -0.002). It shows almost twice as many different movies. The segments are useful for understanding the audience and for variety, not for higher accuracy. The final comparison on the test set is in the evaluation section.

**How many ratings are needed?** We repeated the test with the shared evaluation tool for profiles of 1 to 20 ratings (NDCG@10 on validation, mean of three divisions of the 868 users, in `results/cold_start_results.csv`).

| Known ratings | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Most rated | 0.062 | 0.062 | 0.062 | 0.062 | 0.062 |
| Popularity, weighted rating | 0.053 | 0.053 | 0.053 | 0.053 | 0.053 |
| Cluster cold start | 0.056 | 0.050 | 0.051 | 0.049 | 0.056 |

![NDCG@10 for each number of known ratings](../figures/clustering/07_cold_start_curve.png)

More ratings lead to the right segment more often: 39% of the users get the same segment as with all their ratings after one rating, and 66% after 20. The score still falls between 3 and 10 ratings. With 5 or 10 ratings, 39% of the users are placed in Mystery & Horror, against 20% with all ratings, and the list of this segment matches the later ratings least. These genres are rare, so a single such movie weighs a lot in a short profile.

Here the test users are kept out of the clustering, as a real new user would be. The evaluation section reports lower values for this model (0.038 to 0.043). Most of this difference comes from the users: it uses a sample of 200, and the same model on all 868 users scores 0.055 after one rating.

## 5.6 Are neighbours from the same segment enough?

User-KNN compares a user with everybody. `ClusterUserKNN` compares only users of the same segment. To see whether the segments help the search, we also used random groups of the same sizes (average of five divisions). All models are fitted on train and measured on validation.

| Neighbours from | RMSE | MAE | User pairs compared |
|---|---|---|---|
| All users | 0.972 | 0.763 | 100% |
| Same segment | 1.011 | 0.791 | 27% |
| Random groups | 1.029 | 0.807 | 27% |

![RMSE and time of the three searches](../figures/clustering/06_cluster_knn.png)

Searching inside the segment is about three times faster on Colab but less accurate (RMSE +0.039, 95% interval +0.031 to +0.047), and even the simple bias baseline is better (0.981). The segments still do better than random groups, so users of the same segment are more useful neighbours than random users. A similar user is found for 96.5% of the ratings, so the loss comes mainly from good neighbours who are in another segment. The app therefore keeps the normal user-KNN. The cluster search would make sense with many more users, when comparing everyone takes too long.

## 5.7 Limitations

- The groups overlap and are only fairly stable, so a user near a border could belong to another group.
- The rating count influences the groups, so some differences reflect activity and not only taste.
- 81% of the users gave all their train ratings within one day, so a segment describes one moment and not a long-term taste.

The full analysis is in `notebooks/05_clustering.ipynb`.
