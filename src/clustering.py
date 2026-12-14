"""Audience mining: user features, clustering and the cold-start recommender (Role 4 owns this file).

The plan and the reason for each choice are in docs/clustering_plan.md.
Everything is fitted on train only.

Usage:  python -m src.clustering     # writes artifacts/cluster_cold_start.joblib and results/*.csv
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config
from .app_helpers import save_model_artifact
from .data_utils import load_items, load_splits, load_users
from .recommenders import BaseRecommender

GENRES = [g for g in config.GENRES if g != "unknown"]
BEHAVIOUR = ["log_count", "mean_rating", "rating_std"]
FEATURES = BEHAVIOUR + GENRES  # input of the clustering
K_RANGE = range(2, 11)
CHOSEN_K = 4  # see notebooks/05_clustering.ipynb, section 5
RARE_GENRE = 0.02  # genres below this average share are not used to name a cluster
ARTIFACT = "cluster_cold_start.joblib"  # name expected by the app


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


def stability(scaled: pd.DataFrame, k: int, n_samples: int = 100) -> float:
    """Average Adjusted Rand Index between the clustering and its bootstrap repetitions.

    Each repetition is fitted on users drawn with replacement and then labels all users.
    """
    reference = fit_kmeans(scaled, k).labels_
    rng = np.random.default_rng(config.SEED)
    scores = []
    for _ in range(n_samples):
        sample = scaled.iloc[rng.integers(0, len(scaled), len(scaled))]
        scores.append(adjusted_rand_score(reference, fit_kmeans(sample, k).predict(scaled)))
    return float(np.mean(scores))


def fit_kmeans(scaled: pd.DataFrame, k: int) -> KMeans:
    """K-Means with n_init=10 and config.SEED."""
    return KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit(scaled)


def fit_ward(scaled: pd.DataFrame, k: int) -> pd.Series:
    """Ward hierarchical clustering cut at k. Returns the cluster of each user."""
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(scaled)
    return pd.Series(labels, index=scaled.index, name="ward_cluster")


def over_representation(features: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Genre share in each cluster divided by the share over all users (1 = average)."""
    return features[GENRES].groupby(labels).mean() / features[GENRES].mean()


def name_clusters(features: pd.DataFrame, labels: pd.Series) -> dict[int, str]:
    """Name every cluster after its two most over-represented genres, ignoring rare genres.

    Names are computed, not typed by hand, so they stay correct when the model is refitted.
    """
    common = [g for g in GENRES if features[g].mean() >= RARE_GENRE]
    table = over_representation(features, labels)[common]
    return {int(c): " & ".join(row.nlargest(2).index) + " viewers" for c, row in table.iterrows()}


def profile_clusters(features: pd.DataFrame, labels: pd.Series, users: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster: size, ratings, over-represented genres and demographics."""
    names, over = name_clusters(features, labels), over_representation(features, labels)
    common = [g for g in GENRES if features[g].mean() >= RARE_GENRE]
    people = users.set_index("user_id").loc[features.index]
    rows = []
    for cluster, group in features.groupby(labels):
        who = people.loc[group.index]
        rows.append({
            "cluster": int(cluster),
            "name": names[int(cluster)],
            "size": len(group),
            "mean_rating": round(float(group["mean_rating"].mean()), 2),
            "median_ratings": int(np.expm1(group["log_count"]).round().median()),
            "top_genres": ", ".join(f"{g} x{v:.1f}" for g, v in over.loc[cluster, common].nlargest(4).items() if v >= 1.05),
            "median_age": int(who["age"].median()),
            "percent_women": round(100 * float((who["gender"] == "F").mean())),
            "top_occupation": who["occupation"].mode().iloc[0],
        })
    return pd.DataFrame(rows)


def genre_profile(model: "ClusterColdStart", cluster: int) -> pd.DataFrame:
    """Share of every common genre in one cluster and over all users, and the ratio of the two."""
    common = [g for g in GENRES if model.features_[g].mean() >= RARE_GENRE]
    inside = model.features_.loc[model.labels_ == cluster, common].mean()
    everyone = model.features_[common].mean()
    table = pd.DataFrame({"genre": common, "in_segment": inside.to_numpy(), "all_users": everyone.to_numpy()})
    table["ratio"] = table["in_segment"] / table["all_users"]
    return table.sort_values("ratio", ascending=False, ignore_index=True)


def segment_movies(model: "ClusterColdStart", cluster: int, n: int = 3) -> list[int]:
    """IDs of the best rated movies of one cluster."""
    return model._top_k(cluster, set(), n)["movie_id"].tolist()


def liked_genres(model: "ClusterColdStart", ratings: dict, n: int = 3) -> list[str]:
    """The genres that weigh most in a short profile, strongest first."""
    share = model.genre_share({m: r for m, r in ratings.items() if m in model.genres_.index})
    return share[share > 0].nlargest(n).index.tolist()


class ClusterColdStart(BaseRecommender):
    """Recommends the best rated movies of the nearest cluster. Meant for users with few ratings.

    A movie's score is its average rating inside the cluster, pulled towards the overall mean
    when the cluster has few ratings for it (Bayesian weighted rating with weight m).
    """

    name = "cluster_cold_start"

    def __init__(self, k: int = CHOSEN_K, m: float = 100.0, items: pd.DataFrame | None = None):
        self.k = k
        self.m = m
        self.items = items

    def fit(self, train: pd.DataFrame) -> "ClusterColdStart":
        items = load_items() if self.items is None else self.items
        self.items = None  # only the genre flags are kept, so the saved file stays small
        self.genres_ = items.set_index("movie_id")[GENRES].astype(float)
        self.features_ = build_user_features(train, items)
        scaled, self.scaler_ = scale_features(self.features_)
        self.kmeans_ = fit_kmeans(scaled, self.k)
        self.pca_ = PCA(n_components=2, random_state=config.SEED).fit(scaled)
        self.labels_ = pd.Series(self.kmeans_.labels_, index=scaled.index, name="cluster")
        self.names_ = name_clusters(self.features_, self.labels_)
        self.global_mean_ = float(train["rating"].mean())
        self.seen_ = train.groupby("user_id")["movie_id"].agg(set).to_dict()

        stats = train.groupby([train["user_id"].map(self.labels_).rename("cluster"), "movie_id"])["rating"].agg(["size", "mean"])
        weight = stats["size"] / (stats["size"] + self.m)
        scores = weight * stats["mean"] + (1 - weight) * self.global_mean_
        self.scores_ = scores.unstack("cluster")  # movies x clusters, NaN where the cluster has no rating
        return self

    def assign(self, profile: dict) -> int:
        """Cluster of a new user, given as {movie_id: rating} or {"genres": ["Comedy", ...]}.

        Ratings: the nearest centroid. A movie counts for its genres by its stars minus 1, so one
        loved movie outweighs several disliked ones. This matters in a short profile; the clusters
        themselves count every rating once. Activity and spread, which a short profile cannot
        tell, are set to the train average.
        Genres: the cluster that watches the chosen genres the most compared with the average user.
        Distance is not used here, because most features are unknown and the cluster closest to the
        average user would win almost every time.
        """
        if "genres" in profile:
            chosen = [g for g in profile["genres"] if g in GENRES]
            if not chosen:
                raise ValueError("Choose at least one genre from the dataset.")
            centroids = pd.DataFrame(self.kmeans_.cluster_centers_, columns=FEATURES)
            return int(centroids[chosen].mean(axis=1).idxmax())

        known = {m: r for m, r in profile.items() if m in self.genres_.index}
        if not known:
            raise ValueError("Rate at least one movie from the dataset.")
        row = self.features_[FEATURES].mean()
        row[GENRES] = self.genre_share(known)
        row["mean_rating"] = float(np.mean(list(known.values())))
        scaled = self.scaler_.transform(row[FEATURES].to_frame().T.astype(float))
        return int(self.kmeans_.predict(pd.DataFrame(scaled, columns=FEATURES))[0])

    def genre_share(self, known: dict) -> pd.Series:
        """Share of each genre in a profile, where a movie counts by its stars minus 1."""
        weights = np.array(list(known.values()), dtype=float) - 1
        if weights.sum() == 0:  # only 1-star ratings: nothing is liked, so count them equally
            weights[:] = 1
        return pd.Series(np.average(self.genres_.loc[list(known)], axis=0, weights=weights), index=GENRES)

    def predict(self, user_id: int, movie_id: int) -> float:
        cluster = self.labels_.get(user_id)
        if cluster is None or movie_id not in self.scores_.index or pd.isna(self.scores_.at[movie_id, cluster]):
            return self.global_mean_
        return float(np.clip(self.scores_.at[movie_id, cluster], 1, 5))

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        if user_id not in self.labels_.index:
            raise ValueError(f"User {user_id} is not in the training data. Use recommend_for_profile.")
        return self._top_k(int(self.labels_[user_id]), self.seen_[user_id] if exclude_seen else set(), k)

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        return self._top_k(self.assign(ratings), set(ratings), k)

    def _top_k(self, cluster: int, seen: set, k: int) -> pd.DataFrame:
        table = self.scores_[cluster].dropna().rename("score").reset_index()
        table = table[~table["movie_id"].isin(seen)].sort_values(["score", "movie_id"], ascending=[False, True])
        return table.head(k).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_cluster_model(path: Path = config.ARTIFACTS / ARTIFACT) -> ClusterColdStart:
    """The model saved by save_all(), taken out of its metadata envelope."""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing. Run: python -m src.clustering")
    payload = joblib.load(path)
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"]
    return payload


def assign_cluster(profile: dict, model: ClusterColdStart | None = None) -> str:
    """Name of the segment of a new user. The app calls this with {"genres": [...]} or {movie_id: rating}."""
    model = model or load_cluster_model()
    return model.names_[model.assign(profile)]


class _NewUsers(BaseRecommender):
    """A fitted model that answers for new users through recommend_for_profile."""

    def __init__(self, model: BaseRecommender, profiles: dict[int, dict]):
        self.model = model
        self.profiles = profiles

    def fit(self, train: pd.DataFrame) -> "_NewUsers":
        raise NotImplementedError("Wraps a model that is already fitted.")

    def predict(self, user_id: int, movie_id: int) -> float:
        raise NotImplementedError("Only used for ranking.")

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        if user_id in self.profiles:
            return self.model.recommend_for_profile(self.profiles[user_id], k)
        return self.model.recommend(user_id, k, exclude_seen)

    def recommend_for_profile(self, ratings: dict, k: int = 10) -> pd.DataFrame:
        return self.model.recommend_for_profile(ratings, k)


def new_user_factory(build):
    """Model factory for evaluate_user_cold_start() that keeps the test users out of the fit.

    The harness shortens the history of the test users but leaves them in train, where hundreds of
    very short histories would change the clusters. Here these users are removed before fitting, and
    the model sees them only as a profile, as it would see a real new user.
    """
    def factory(train: pd.DataFrame) -> BaseRecommender:
        new_users = train.attrs["new_users"]
        is_new = train["user_id"].isin(new_users)
        profiles = {int(user): {} for user in new_users}
        profiles.update({int(u): dict(zip(g["movie_id"], g["rating"])) for u, g in train[is_new].groupby("user_id")})
        return _NewUsers(build().fit(train[~is_new]), profiles)

    return factory


def save_all(artifacts: Path = config.ARTIFACTS, results: Path = config.RESULTS) -> ClusterColdStart:
    """Fit on train and write the model, the cluster profiles and the cluster of every user."""
    train, _, _ = load_splits()
    model = ClusterColdStart().fit(train)
    artifacts.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    save_model_artifact(model, artifacts / ARTIFACT, fit_df=train, fit_split="train")
    profile_clusters(model.features_, model.labels_, load_users()).to_csv(results / "cluster_profiles.csv", index=False)

    scaled = pd.DataFrame(model.scaler_.transform(model.features_[FEATURES]), index=model.features_.index, columns=FEATURES)
    position = model.pca_.transform(scaled).round(4)
    pd.DataFrame({
        "user_id": scaled.index,
        "cluster": model.labels_.to_numpy(),
        "cluster_name": model.labels_.map(model.names_).to_numpy(),
        "mean_rating": model.features_["mean_rating"].round(2).to_numpy(),
        "rating_count": np.expm1(model.features_["log_count"]).round().astype(int).to_numpy(),
        "pc1": position[:, 0],
        "pc2": position[:, 1],
        "ward_cluster": fit_ward(scaled, model.k).to_numpy(),
    }).to_csv(results / "user_clusters.csv", index=False)
    return model


if __name__ == "__main__":
    # Import the module by name, so the saved model refers to src.clustering and not to __main__.
    from src import clustering

    fitted = clustering.save_all()
    print(f"Saved {fitted.k} clusters of {len(fitted.labels_)} users to {ARTIFACT} and results/")
