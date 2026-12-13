import numpy as np
import pandas as pd
import pytest

from src.cluster_knn import ClusterUserKNN
from src.user_knn import UserKNN


@pytest.fixture
def train() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [(u, m, int(rng.integers(1, 6)), u * 100 + m) for u in range(1, 21) for m in range(1, 16) if rng.random() < 0.6]
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


def test_one_cluster_gives_the_same_result_as_user_knn(train):
    labels = pd.Series(0, index=range(1, 21))
    ours, normal = ClusterUserKNN(labels=labels).fit(train), UserKNN().fit(train)
    for user in (1, 7, 20):
        np.testing.assert_allclose(ours._score_all(user), normal._score_all(user), rtol=1e-5)
        assert ours.predict(user, 3) == pytest.approx(normal.predict(user, 3), rel=1e-5)
        assert ours.recommend(user, 5)["movie_id"].tolist() == normal.recommend(user, 5)["movie_id"].tolist()


def test_other_clusters_have_no_influence(train):
    labels = pd.Series([0] * 10 + [1] * 10, index=range(1, 21))
    changed = train.copy()
    other = changed["user_id"] > 10
    changed.loc[other, "rating"] = 6 - changed.loc[other, "rating"]
    before, after = ClusterUserKNN(labels=labels).fit(train), ClusterUserKNN(labels=labels).fit(changed)
    pairs = [(u, m) for u in range(1, 11) for m in range(1, 16) if before.has_neighbour(u, m)]
    assert pairs
    assert all(before.predict(*p) == pytest.approx(after.predict(*p)) for p in pairs)


def test_falls_back_when_the_cluster_does_not_know_the_movie_or_user(train):
    extra = pd.DataFrame({"user_id": [20], "movie_id": [99], "rating": [5], "timestamp": [9999]})
    labels = pd.Series([0] * 10 + [1] * 10, index=range(1, 21))
    model = ClusterUserKNN(labels=labels).fit(pd.concat([train, extra], ignore_index=True))
    assert not model.has_neighbour(1, 99)
    assert model.predict(1, 99) == model.bias_.predict(1, 99)
    assert 1 <= model.predict(999, 3) <= 5
    assert not set(model.recommend(1, 5)["movie_id"]) & model.seen_[1]
