# Role 4: summary and viva questions

**Owner:** Role 4 (Audience Mining)

## One-page summary for the team

We grouped the 943 users by how they rate and what they watch. Each user is described by 21 numbers: the number of ratings (log), the average rating, the spread of the ratings, and the share of their ratings in each of 18 genres. Only train ratings are used. Age, gender and occupation are not inputs.

K-Means with four groups gives:

| Group | Users | Watches more than average | Median age |
|---|---|---|---|
| Mystery & Horror | 221 | Mystery, Horror, Thriller | 30 |
| Drama & Romance | 332 | Drama, Romance | 36 |
| Animation & Children's | 235 | Animation, Children's, Musical | 29 |
| Adventure & Sci-Fi | 155 | Adventure, Sci-Fi, Action | 28 |

**What the groups are good for:** describing the audience, and giving a new user a more varied list (122 different movies against 64 for popularity on validation; 109 vs 69 on held-out test). **What they are not good for:** higher accuracy. The most rated movies are still the best first answer for a new user on validation.

## Questions from the playbook

**How did you choose k?**
No single metric decides. There is no clear elbow. From k = 7 the smallest group has fewer than 5% of the users. Stability falls from 0.76 at k = 4 to 0.67 at k = 5. k = 3 is slightly more stable (0.79), but it puts action fans and family-movie fans in one group. Four separates them, so we chose four. Our plan asked for a stability of 0.8 and no k reached it; we say so in the report.

**What does a silhouette of this size tell you?**
It is 0.10, which is low. A value near 1 means separate groups and a value near 0 means that they touch. Our groups overlap: they summarise gradual differences in taste.

**Why standardise?**
K-Means uses distances. The number of ratings has a spread of 0.86 and the share of Western movies has 0.02. Without scaling, the first would decide almost everything.

**Why do K-Means and Ward give different results?**
Ward joins users step by step and never undoes a step. K-Means keeps moving users to the nearest centre. When groups overlap, this leads to different borders. The agreement is 0.33, where 1 means identical.

**How do the segments help cold start?**
A new user rates a few movies or picks genres, gets the closest group and sees its best rated movies. The list is more varied than popularity but not more accurate.

**Why must features come from train only?**
The groups would otherwise contain information from the ratings that we later use for testing.

## Likely follow-up questions

**Why is the number of ratings log-transformed?**
A few users have hundreds of ratings. Without the log they would pull the centres towards themselves. The skewness falls from 1.91 to 0.31.

**Why did you not use age and gender?**
We tested it. The groups did not become more stable. We also want groups that describe taste and not who people are.

**Why did you leave out the share of high ratings?**
It repeats the average rating (correlation 0.94), so K-Means would count the same thing twice.

**Did PCA help?**
No. 14 of 21 components are needed for 90% of the variance, and clustering on them gives almost the same groups (ARI 0.99). We kept the original features because they are easier to explain.

**Are neighbours from the same group enough for user-KNN?**
No. The RMSE rises from 0.972 to 1.011. It is about three times faster, because only 27% of the user pairs are compared. Random groups of the same size are worse (1.029), so our groups do carry information.

**Why does a cluster model with few ratings sometimes choose the wrong group?**
After one rating, 39% of the users get the same group as with all their ratings, and after 20 ratings 66%. Mystery and Horror are rare genres, so one such movie weighs a lot in a short profile.

**On the test set your model has the best MAP@10. Is it the best model?**
No. The difference to popularity on NDCG@10 is not significant. It also has the highest RMSE (1.17), because it predicts one score for a whole group.

**Why does `ClusterColdStart` hard-assign a user to 1 of 4 groups instead of soft distance-weighted blending?**
Hard assignment keeps the cold-start story transparent ("you belong to *Drama & Romance*, here are its top picks") and matches the 4 segment cards in the app. Because the groups overlap (silhouette 0.10), soft blending via inverse-distance or softmax weights from `kmeans_.transform()` would smooth out boundary flips on short profiles (reducing the bumpy 1–20 cold-start curve) and slightly improve rating `RMSE` (from `1.17` toward the global bias mean) by averaging across nearby clusters, though at the cost of pulling Top-10 lists slightly back toward global popularity (less segment-specific variety).

**What would you do with more time?**
Use movie descriptions instead of 18 broad genres, or a method that allows a user to belong to several groups.
