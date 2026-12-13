import numpy as np
import pandas as pd
import pytest

from src import config
from src.clustering import FEATURES, build_user_features, compare_k, scale_features
from src.data_utils import chronological_split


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
