import numpy as np
import pandas as pd
import pytest

from src import config
from src.clustering import (
    ARTIFACT,
    FEATURES,
    ClusterColdStart,
    assign_cluster,
    build_user_features,
    compare_k,
    fit_ward,
    load_cluster_model,
    name_clusters,
    new_user_factory,
    profile_clusters,
    scale_features,
    stability,
)
from src.data_utils import chronological_split
from src.evaluation import evaluate_user_cold_start
from src.ranking_baselines import MostRatedRecommender


@pytest.fixture
def items() -> pd.DataFrame:
    """40 movies: odd IDs are Comedy, even IDs are Drama, and multiples of 5 are also War."""
    table = pd.DataFrame(0, index=range(40), columns=config.GENRES)
    table["movie_id"] = range(1, 41)
    table["Comedy"] = (table["movie_id"] % 2 == 1).astype(int)
    table["Drama"] = (table["movie_id"] % 2 == 0).astype(int)
    table["War"] = (table["movie_id"] % 5 == 0).astype(int)
    return table


def test_features_of_one_user_match_a_hand_calculation(items):
    train = pd.DataFrame({
        "user_id": [7, 7, 7, 7], "movie_id": [1, 3, 5, 2], "rating": [5, 4, 2, 1],
        "timestamp": [0, 0, 0, 86_400],
    })
    row = build_user_features(train, items).loc[7]
    assert row["log_count"] == pytest.approx(np.log(5))
    assert row["mean_rating"] == 3.0
    assert row["rating_std"] == pytest.approx(np.std([5, 4, 2, 1], ddof=1))
    assert row["share_high"] == 0.5
    assert row["log_span"] == pytest.approx(np.log(2))
    assert (row["Comedy"], row["Drama"], row["War"], row["Horror"]) == (0.75, 0.25, 0.25, 0.0)


def test_features_use_train_only(ratings, items):
    """Changing validation and test ratings must not change the features."""
    train, val, test = chronological_split(ratings)
    changed = ratings.merge(train[["user_id", "movie_id"]], on=["user_id", "movie_id"], how="left", indicator=True)
    later = changed["_merge"] == "left_only"
    assert later.sum() == len(val) + len(test)
    changed.loc[later, "rating"] = 1
    new_train, _, _ = chronological_split(changed.drop(columns="_merge"))
    pd.testing.assert_frame_equal(build_user_features(train, items), build_user_features(new_train, items))


def test_every_user_has_complete_features(ratings, items):
    train, _, _ = chronological_split(ratings)
    features = build_user_features(train, items)
    assert set(features.index) == set(train["user_id"])
    assert not features.isna().any().any()
    assert features[["Comedy", "Drama", "War"]].to_numpy().max() <= 1


def test_single_rating_gives_zero_spread(items):
    train = pd.DataFrame({"user_id": [1], "movie_id": [1], "rating": [4], "timestamp": [0]})
    assert build_user_features(train, items).loc[1, "rating_std"] == 0


def test_demographics_are_not_inputs():
    assert not {"age", "gender", "occupation", "zip_code"} & set(FEATURES)


def test_scaled_features_have_mean_zero_and_unit_spread(ratings, items):
    train, _, _ = chronological_split(ratings)
    scaled, scaler = scale_features(build_user_features(train, items))
    assert list(scaled.columns) == FEATURES
    np.testing.assert_allclose(scaled.mean(), 0, atol=1e-9)
    spread = scaled.std(ddof=0)
    np.testing.assert_allclose(spread[spread > 0], 1)
    assert scaler.n_features_in_ == len(FEATURES)


def test_compare_k_reports_every_k(ratings, items):
    train, _, _ = chronological_split(ratings)
    scaled, _ = scale_features(build_user_features(train, items))
    table = compare_k(scaled, [2, 3, 4])
    assert table.index.tolist() == [2, 3, 4]
    assert table["inertia"].is_monotonic_decreasing
    assert table["silhouette"].between(-1, 1).all()
    pd.testing.assert_frame_equal(table, compare_k(scaled, [2, 3, 4]))  # fixed seed


@pytest.fixture
def two_tastes(items) -> pd.DataFrame:
    """Users 1 to 10 watch Comedy and like it, users 11 to 20 watch Drama and like it."""
    rows = []
    for user in range(1, 21):
        first = 1 if user <= 10 else 2
        for i, movie in enumerate(range(first, 31, 2)):
            rows.append((user, movie, 4 + i % 2, 1000 + i))
        rows.append((user, 2 if user <= 10 else 1, 1, 2000))  # one disliked movie of the other genre
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


@pytest.fixture
def model(two_tastes, items) -> ClusterColdStart:
    return ClusterColdStart(k=2, m=1, items=items).fit(two_tastes)


def test_clear_groups_are_found_and_stable(two_tastes, items, model):
    labels = model.labels_
    assert labels.loc[1:10].nunique() == labels.loc[11:20].nunique() == 1
    assert labels[1] != labels[11]
    scaled, _ = scale_features(model.features_)
    assert stability(scaled, 2, n_samples=5) == pytest.approx(1)
    assert fit_ward(scaled, 2).loc[1:10].nunique() == 1


def test_names_and_profiles_follow_the_genres(model):
    names = name_clusters(model.features_, model.labels_)
    assert "Comedy" in names[model.labels_[1]] and "Drama" in names[model.labels_[11]]
    users = pd.DataFrame({"user_id": range(1, 21), "age": 30, "gender": ["F"] * 10 + ["M"] * 10, "occupation": "artist"})
    table = profile_clusters(model.features_, model.labels_, users).set_index("cluster")
    assert table["size"].tolist() == [10, 10]
    assert table.loc[model.labels_[1], "percent_women"] == 100
    assert {"name", "size", "mean_rating", "top_genres"} <= set(table.columns)


def test_new_users_get_the_matching_cluster(model):
    assert model.assign({1: 5, 3: 4, 7: 5}) == model.labels_[1]
    assert model.assign({"genres": ["Drama"]}) == model.labels_[11]
    assert "Drama" in assign_cluster({"genres": ["Drama"]}, model)


def test_a_loved_movie_outweighs_disliked_ones(model):
    assert model.assign({1: 1, 3: 1, 7: 1, 2: 5}) == model.labels_[11]  # three disliked comedies, one loved drama
    assert model.assign({1: 1, 3: 1}) in model.names_  # only dislikes: still assigned


def test_cluster_artifact_verifies_in_app_registry(two_tastes, items, tmp_path):
    from src.app_helpers import load_model_registry, save_model_artifact

    fitted = ClusterColdStart(k=2, m=1, items=items).fit(two_tastes)
    save_model_artifact(fitted, tmp_path / ARTIFACT, fit_df=two_tastes, fit_split="train")
    registry = load_model_registry(train_df=two_tastes, artifacts_dir=tmp_path, strict_metadata=True)
    entry = registry["cluster_cold_start"]
    assert entry["status"] == "loaded"
    assert entry["model"] is not None
    assert len(entry["model"].recommend_for_profile({1: 5, 3: 4}, k=3)) == 3


@pytest.mark.parametrize("profile", [{}, {999: 5}, {"genres": []}, {"genres": ["Cooking"]}])
def test_empty_or_unknown_profiles_are_rejected(model, profile):
    with pytest.raises(ValueError):
        model.assign(profile)


def test_recommendations_follow_the_shared_interface(model):
    recs = model.recommend(1, k=5)
    assert list(recs.columns) == ["movie_id", "score"]
    assert recs["score"].is_monotonic_decreasing
    assert not set(recs["movie_id"]) & model.seen_[1]
    profile = {1: 5, 3: 4}
    recs = model.recommend_for_profile(profile, k=5)
    assert len(recs) == 5 and not set(profile) & set(recs["movie_id"])
    assert (recs["movie_id"] % 2 == 1).all()  # Comedy movies for a Comedy profile
    with pytest.raises(ValueError):
        model.recommend(999)


def test_predictions_stay_in_range(model):
    assert 1 <= model.predict(1, 1) <= 5
    assert model.predict(1, 999_999) == model.global_mean_
    assert model.predict(999, 1) == model.global_mean_


def test_saved_model_matches_the_saved_profiles():
    """The app loads these files, so they must belong to the same run."""
    saved = load_cluster_model(config.ARTIFACTS / ARTIFACT)
    app_helpers = pytest.importorskip("src.app_helpers")  # added to main by Role 6
    entry = app_helpers.load_model_registry()["cluster_cold_start"]  # the app's own loader, with its strict checks
    assert entry["status"] == "loaded" and entry["fit_split"] == "train"
    profiles = pd.read_csv(config.RESULTS / "cluster_profiles.csv")
    users = pd.read_csv(config.RESULTS / "user_clusters.csv")
    assert profiles.set_index("cluster")["name"].to_dict() == saved.names_
    assert users["cluster"].value_counts().to_dict() == profiles.set_index("cluster")["size"].to_dict()
    assert {"user_id", "cluster", "cluster_name", "pc1", "pc2"} <= set(users.columns)
    assert "Sci-Fi" in assign_cluster({"genres": ["Sci-Fi"]})
    assert "Children" in assign_cluster({"genres": ["Children's"]})
    assert "Drama" in assign_cluster({"genres": ["Drama"]})


def test_new_user_factory_keeps_test_users_out_of_the_fit(two_tastes, items):
    """User 1 is shortened, user 2 keeps every rating, and user 3 has no rating yet. All are new."""
    train = pd.concat([two_tastes[two_tastes["user_id"] == 1].head(3), two_tastes[~two_tastes["user_id"].isin([1, 3])]])
    train.attrs["new_users"] = [1, 2, 3]
    model = new_user_factory(lambda: ClusterColdStart(k=2, m=1, items=items))(train)
    assert not {1, 2, 3} & set(model.model.labels_.index) and len(model.model.labels_) == 17
    pd.testing.assert_frame_equal(model.recommend(1, 5), model.model.recommend_for_profile({1: 4, 3: 5, 5: 4}, 5))
    assert len(model.profiles[2]) == 16 and model.profiles[3] == {}
    pd.testing.assert_frame_equal(model.recommend(4, 5), model.model.recommend(4, 5))  # a known user


def test_the_harness_names_every_new_user(ratings, items):
    train, val, _ = chronological_split(ratings)
    seen = []
    size = train.groupby("user_id").size().max()  # nobody is shortened with this profile size

    def factory(data):
        seen.append(data.attrs["new_users"])
        return MostRatedRecommender().fit(data)

    evaluate_user_cold_start(factory, train, val, profile_sizes=(int(size),), n_folds=2)
    tested = val.loc[val["rating"] >= config.RELEVANCE_THRESHOLD, "user_id"]
    assert sorted(u for users in seen for u in users) == sorted(tested.unique())
