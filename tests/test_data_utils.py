import numpy as np
import pandas as pd

from src import config
from src.data_utils import (
    build_id_maps,
    build_matrix,
    chronological_split,
    prepare_items,
    prepare_ratings,
    prepare_users,
)


def test_split_covers_everything_without_overlap(ratings):
    train, val, test = chronological_split(ratings)
    assert len(train) + len(val) + len(test) == len(ratings)
    keys = lambda d: set(zip(d["user_id"], d["movie_id"]))  # noqa: E731
    assert not keys(train) & keys(val)
    assert not keys(train) & keys(test)
    assert not keys(val) & keys(test)


def test_split_is_chronological_per_user(ratings):
    train, val, test = chronological_split(ratings)
    for user in ratings["user_id"].unique():
        assert train.loc[train.user_id == user, "timestamp"].max() <= val.loc[val.user_id == user, "timestamp"].min()
        assert val.loc[val.user_id == user, "timestamp"].max() <= test.loc[test.user_id == user, "timestamp"].min()


def test_every_user_in_all_splits(ratings):
    train, val, test = chronological_split(ratings)
    users = set(ratings["user_id"])
    assert set(train.user_id) == set(val.user_id) == set(test.user_id) == users


def test_split_is_deterministic(ratings):
    a = chronological_split(ratings)
    b = chronological_split(ratings.sample(frac=1, random_state=1))
    for x, y in zip(a, b):
        assert x.reset_index(drop=True).equals(y.reset_index(drop=True))


def test_matrix_shape_and_values(ratings):
    train, _, _ = chronological_split(ratings)
    u2i, m2i = build_id_maps(ratings)
    mat = build_matrix(train, u2i, m2i)
    assert mat.shape == (len(u2i), len(m2i))
    assert mat.nnz == len(train)
    assert mat.max() <= 5 and mat.data.min() >= 1
    assert mat.dtype == np.float32


def test_matrix_values_match_ratings(ratings):
    u2i, m2i = build_id_maps(ratings)
    mat = build_matrix(ratings, u2i, m2i)
    for row in ratings.head(50).itertuples():
        assert mat[u2i[row.user_id], m2i[row.movie_id]] == row.rating


def test_prepare_ratings_converts_time():
    df = pd.DataFrame({"user_id": [1], "movie_id": [1], "rating": [5], "timestamp": [0]})
    assert prepare_ratings(df)["rated_at"].iloc[0] == pd.Timestamp("1970-01-01")


def test_prepare_items_adds_decade_and_genres():
    items = pd.DataFrame(0, index=[0, 1], columns=config.GENRES)
    items["release_year"] = [1995.0, np.nan]
    items.loc[0, ["Comedy", "Drama"]] = 1
    out = prepare_items(items)
    assert out["release_decade"].iloc[0] == 1990
    assert pd.isna(out["release_decade"].iloc[1])
    assert out["genre_list"].tolist() == [["Comedy", "Drama"], []]


def test_prepare_users_groups_and_encodes():
    users = pd.DataFrame({"age": [17, 18, 56], "gender": ["F", "M", "F"], "occupation": ["artist", "doctor", "artist"]})
    out = prepare_users(users)
    assert out["age_group"].tolist() == ["Under 18", "18-24", "56+"]
    assert out["is_female"].tolist() == [1, 0, 1]
    assert isinstance(out["occupation"].dtype, pd.CategoricalDtype)
