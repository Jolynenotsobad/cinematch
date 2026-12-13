"""Audience mining: user features, clustering and the cold-start recommender (Role 4 owns this file).

The plan and the reason for each choice are in docs/clustering_plan.md.
Everything is fitted on train only.
"""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import config
from .recommenders import BaseRecommender

GENRES = [g for g in config.GENRES if g != "unknown"]
BEHAVIOUR = ["log_count", "mean_rating", "rating_std"]
FEATURES = BEHAVIOUR + GENRES  # input of the clustering
K_RANGE = range(2, 11)


def build_user_features(train: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """One row per user (index user_id) with the columns in FEATURES, plus share_high and log_span.

    Genre columns hold the share of the user's ratings that are on movies of that genre.
    """
    raise NotImplementedError("Phase 2")


def scale_features(features: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Standardise the FEATURES columns. Returns the scaled table and the fitted scaler."""
    raise NotImplementedError("Phase 2")


def compare_k(scaled: pd.DataFrame, k_values=K_RANGE) -> pd.DataFrame:
    """One row per k: inertia, silhouette, Davies-Bouldin, Calinski-Harabasz, smallest cluster."""
    raise NotImplementedError("Phase 2")


def stability(scaled: pd.DataFrame, k: int, n_samples: int = 20) -> float:
    """Average Adjusted Rand Index between the clustering and its bootstrap repetitions."""
    raise NotImplementedError("Phase 3")


def fit_kmeans(scaled: pd.DataFrame, k: int) -> KMeans:
    """K-Means with n_init=10 and config.SEED."""
    raise NotImplementedError("Phase 3")


def fit_ward(scaled: pd.DataFrame, k: int) -> pd.Series:
    """Ward hierarchical clustering cut at k. Returns the cluster of each user."""
    raise NotImplementedError("Phase 3")


def profile_clusters(features: pd.DataFrame, labels: pd.Series, users: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster: size, mean rating, activity, over-represented genres and demographics."""
    raise NotImplementedError("Phase 3")


def assign_cluster(profile: dict, items: pd.DataFrame, scaler: StandardScaler, model: KMeans) -> int:
    """Nearest cluster for a new user given as {movie_id: rating}.

    Features that a short profile cannot estimate are set to the train average.
    """
    raise NotImplementedError("Phase 3")


class ClusterColdStart(BaseRecommender):
    """Recommends the top movies of the nearest cluster. Meant for users with few ratings."""

    name = "cluster-cold-start"

    def fit(self, train: pd.DataFrame) -> "ClusterColdStart":
        raise NotImplementedError("Phase 3")

    def predict(self, user_id: int, movie_id: int) -> float:
        raise NotImplementedError("Phase 3")

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        raise NotImplementedError("Phase 3")
