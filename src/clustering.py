"""Audience mining: user features, clustering and the cold-start recommender (Role 4 owns this file).

The plan and the reason for each choice are in docs/clustering_plan.md.
Everything is fitted on train only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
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
    Pass train only: a user without ratings in train gets no row.
    """
    by_user = train.groupby("user_id")
    count = by_user.size()
    span_days = (by_user["timestamp"].max() - by_user["timestamp"].min()) / 86_400
    features = pd.DataFrame({
        "log_count": np.log1p(count),
        "mean_rating": by_user["rating"].mean(),
        "rating_std": by_user["rating"].std().fillna(0.0),  # undefined for a single rating
        "share_high": (train["rating"] >= config.RELEVANCE_THRESHOLD).groupby(train["user_id"]).mean(),
        "log_span": np.log1p(span_days),
    })
    genres = train[["user_id", "movie_id"]].merge(items[["movie_id"] + GENRES], on="movie_id", how="left")
    shares = genres.groupby("user_id")[GENRES].sum().div(count, axis=0)
    return features.join(shares)[FEATURES + ["share_high", "log_span"]]


def scale_features(features: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Standardise the FEATURES columns. Returns the scaled table and the fitted scaler."""
    scaler = StandardScaler().fit(features[FEATURES])
    scaled = pd.DataFrame(scaler.transform(features[FEATURES]), index=features.index, columns=FEATURES)
    return scaled, scaler


def compare_k(scaled: pd.DataFrame, k_values=K_RANGE) -> pd.DataFrame:
    """One row per k: inertia, silhouette, Davies-Bouldin, Calinski-Harabasz, smallest cluster."""
    rows = []
    for k in k_values:
        model = fit_kmeans(scaled, k)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(scaled, model.labels_),
            "davies_bouldin": davies_bouldin_score(scaled, model.labels_),
            "calinski_harabasz": calinski_harabasz_score(scaled, model.labels_),
            "smallest_cluster": int(np.bincount(model.labels_).min()),
        })
    return pd.DataFrame(rows).set_index("k")


def stability(scaled: pd.DataFrame, k: int, n_samples: int = 20) -> float:
    """Average Adjusted Rand Index between the clustering and its bootstrap repetitions."""
    raise NotImplementedError("Phase 3")


def fit_kmeans(scaled: pd.DataFrame, k: int) -> KMeans:
    """K-Means with n_init=10 and config.SEED."""
    return KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit(scaled)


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
