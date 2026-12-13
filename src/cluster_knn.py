"""Cluster-aware user-KNN: look for similar users only inside the user's own cluster (Role 4, Phase 4).

It tests the idea that users of the same segment are enough to predict a rating. Every cluster gets
its own UserKNN (Role 2), so only users of the same cluster are compared. When nobody similar in the
cluster rated the movie, the prediction falls back to the bias baseline of all users, as in UserKNN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .clustering import ClusterColdStart
from .recommenders import BiasBaseline, _RatingBaseline
from .user_knn import UserKNN


class ClusterUserKNN(_RatingBaseline):
    name = "cluster_user_knn"

    def __init__(self, k: int = 40, shrinkage: float = 10.0, labels: pd.Series | None = None):
        """labels: the cluster of every user (index user_id). By default they are fitted on train."""
        self.k = k
        self.shrinkage = shrinkage
        self.labels = labels

    def fit(self, train: pd.DataFrame) -> "ClusterUserKNN":
        super().fit(train)
        self.labels_ = ClusterColdStart().fit(train).labels_ if self.labels is None else self.labels
        self.bias_ = BiasBaseline().fit(train)
        groups = train.groupby(train["user_id"].map(self.labels_))
        self.models_ = {int(c): UserKNN(k=self.k, shrinkage=self.shrinkage).fit(rows) for c, rows in groups}
        # Position of each cluster's movies in the list of all movies.
        self.columns_ = {c: np.searchsorted(self.movie_ids, m.movie_ids) for c, m in self.models_.items()}
        return self

    def has_neighbour(self, user_id: int, movie_id: int) -> bool:
        """True when a similar user of the same cluster rated the movie."""
        return self._from_neighbours(user_id, movie_id) is not None

    def predict(self, user_id: int, movie_id: int) -> float:
        value = self._from_neighbours(user_id, movie_id)
        return self.bias_.predict(user_id, movie_id) if value is None else value

    def _from_neighbours(self, user_id: int, movie_id: int) -> float | None:
        if user_id not in self.labels_.index:
            return None
        knn = self.models_[int(self.labels_[user_id])]
        column = knn._movie_pos.get(int(movie_id))
        if column is None:
            return None
        row = knn._user_pos[int(user_id)]
        value, found = knn._knn_scores(knn.sim[row], float(knn.user_mean_arr[row]), cols=[column])
        return float(value[0]) if found[0] else None

    def _score_all(self, user_id: int) -> np.ndarray:
        scores = np.array(self.bias_._score_all(user_id), dtype=float)
        if user_id in self.labels_.index:
            cluster = int(self.labels_[user_id])
            knn = self.models_[cluster]
            row = knn._user_pos[int(user_id)]
            values, found = knn._knn_scores(knn.sim[row], float(knn.user_mean_arr[row]))
            scores[self.columns_[cluster][found]] = values[found]
        return scores
