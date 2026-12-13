"""Extra ranking baselines (Role 3).

Kept in its own module so it never conflicts with the rating-baseline classes that
Role 2 adds to src/recommenders.py.
"""
from __future__ import annotations

import pandas as pd

from .recommenders import PopularityRecommender


class MostRatedRecommender(PopularityRecommender):
    """Recommend the movies with the most ratings in the training data.

    Score = number of training ratings. This is the simplest popularity baseline: it
    ignores whether people liked the movie, so comparing it with the Bayesian weighted
    PopularityRecommender shows how much rating quality adds beyond raw popularity.
    Ties are broken by higher mean rating, then by lower movie_id (deterministic).
    """

    name = "most_rated"

    def __init__(self):
        super().__init__(m=0.0)

    def fit(self, train: pd.DataFrame) -> "MostRatedRecommender":
        self.global_mean_ = float(train["rating"].mean())
        stats = train.groupby("movie_id")["rating"].agg(count="count", mean="mean")
        stats["score"] = stats["count"].astype(float)
        stats = stats.reset_index().sort_values(
            ["score", "mean", "movie_id"], ascending=[False, False, True]
        )
        self.item_stats_ = stats.set_index("movie_id")
        self.seen_ = train.groupby("user_id")["movie_id"].agg(set).to_dict()
        return self
