# 1. Data Understanding, Preparation and Exploratory Analysis

## 1.1 Dataset

We use MovieLens 100K from GroupLens Research, University of Minnesota (Harper & Konstan, 2015). It holds 100,000 ratings from 943 users on 1,682 movies, collected on the MovieLens website between September 1997 and April 1998. Every user rated at least 20 movies. The dataset may not be redistributed, so the repository contains a download script instead of the data.

| File | Content | Main attributes |
|---|---|---|
| `u.data` | 100,000 ratings | user ID, movie ID, rating (ordinal, 1 to 5), timestamp |
| `u.item` | 1,682 movies | title, release date, 19 binary genre flags (multi-label) |
| `u.user` | 943 users | age (numeric), gender (binary), occupation (nominal, 21 values), zip code |

There are two targets. For rating prediction the target is the rating itself. For top-N recommendation a movie is relevant if its rating is 4 or higher, which holds for 55.4% of the ratings. Audience mining is clustering and has no target.

## 1.2 Cleaning and preparation

| Check | Rows affected | Decision |
|---|---|---|
| Duplicate (user, movie) pairs | 0 | Nothing to remove |
| Ratings outside 1 to 5, unknown IDs | 0 | Nothing to remove |
| `video_release_date` is empty | 1,682 | Drop the column |
| Missing release date | 1 | Keep the movie (ID 267), leave the date empty |
| Titles listed under two IDs | 36 IDs (18 titles) | Keep both, always join on the movie ID |
| Very active users (above Q3 + 1.5 IQR) | 42 | Keep |
| Movies with genre "unknown" | 2 | Keep, leave out of genre charts |

No rating is removed. The 42 very active users hold 17.3% of the ratings. Without them the movie averages stay almost the same (correlation 0.988 for movies with at least 20 ratings), but 105 movies would lose all their ratings. Mean-centering, shrinkage and per-user metrics control their influence instead.

Timestamps are converted to dates, and release year and decade are extracted. Genres are kept as binary flags. Age is grouped into seven ranges, gender is encoded as 0 or 1, and occupation is stored as a category. Scaling is needed only for clustering, where it is fitted on train features.

## 1.3 Split

Each user's ratings are sorted by time. The oldest 70% go to train, the next 10% to validation and the newest 20% to test, because a real system only knows the past when it recommends.

| Split | Ratings | Users | Movies | Mean rating |
|---|---|---|---|---|
| Train | 69,963 | 943 | 1,575 | 3.60 |
| Validation | 10,037 | 943 | 1,274 | 3.42 |
| Test | 20,000 | 943 | 1,506 | 3.33 |

No (user, movie) pair appears in two splits. 107 movies have no training rating, and 120 test ratings are on them, so the models need a fallback for new movies.

## 1.4 Exploratory findings

**Ratings are skewed to the positive side.** 82.5% of the ratings are 3 or higher and the mean is 3.53. A constant guess already looks reasonable on RMSE, so every model is compared with mean baselines.

![Rating distribution](../figures/eda/01_rating_distribution.png)

**Popularity follows a long tail.** The top 10% of movies hold 42.7% of the ratings, while 333 movies have fewer than 5. All 10 movies with a perfect average have three ratings or fewer, so ranking by the raw average would be misleading.

![Ratings per movie](../figures/eda/03_ratings_per_movie.png)

![Popularity and quality](../figures/eda/11_popularity_vs_quality.png)

**The matrix is 93.7% empty.** The most active users and most rated movies form a dense corner (81.7% filled), but most user pairs share few movies. This supports shrinkage in the neighbourhood models and matrix factorization.

![Sparsity](../figures/eda/04_sparsity.png)

**Users have personal rating scales.** User averages range from 1.49 to 4.87 and are almost unrelated to activity (Spearman -0.06). This is the reason for mean-centering.

![User average and activity](../figures/eda/12_user_mean_vs_activity.png)

**Genre helps, but only a little.** Film-Noir (3.92) and War (3.82) are rated highest, Fantasy (3.22) and Horror (3.29) lowest. The range is about 0.7 stars. 49.5% of the movies have a single genre, so a genre-only model produces many ties.

![Average rating per genre](../figures/eda/06_rating_per_genre.png)

**Demographics are weak predictors.** Men and women rate almost the same, and most occupation intervals overlap. One user with 737 ratings and a mean of 1.83 lowers the healthcare average from 3.27 to 2.90, which shows why groups should be compared with per-user averages.

**Later ratings are lower.** The average falls from about 3.6 in the first half of a user's history to 3.30 at the end. The movies rated last also have a lower overall average (3.34 against 3.60), so users rate the well-liked movies first. Models fitted on train will therefore tend to over-predict on test.

![Ratings along the user history](../figures/eda/15_rating_drift.png)

## 1.5 Limitations of the data

- The ratings are from 1997 and 1998, and 71% of the users are men, so the sample does not represent today's viewers.
- 67.7% of the users gave all their ratings within one day. The split therefore separates parts of a session more than long-term changes in taste.
- 75.8% of the ratings share their exact second with another rating of the same user. Their real order is unknown, so ties are broken by movie ID to keep the split reproducible.

The full analysis is in `notebooks/01_eda.ipynb` (15 figures) and `notebooks/02_preprocessing.ipynb`.

**Reference:** F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5(4), Article 19.
