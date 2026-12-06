import numpy as np

from src.data_utils import build_id_maps, build_matrix, chronological_split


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
