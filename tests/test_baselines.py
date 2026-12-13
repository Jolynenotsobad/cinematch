import numpy as np
import pandas as pd
import pytest

from src.recommenders import (
    BiasBaseline, GlobalMean, ItemMean, PopularityRecommender, UserMean,
)

MODELS = [GlobalMean, UserMean, ItemMean, BiasBaseline]


@pytest.fixture
def train_df():
    """Tiny synthetic data: 30 users x 40 movies, ~40% filled, with real bias."""
    rng = np.random.default_rng(42)
    user_bias = rng.normal(0, 0.6, 30)
    item_bias = rng.normal(0, 0.6, 40)
    rows = []
    for u in range(30):
        for i in range(40):
            if rng.random() < 0.4:
                r = 3.5 + user_bias[u] + item_bias[i] + rng.normal(0, 0.3)
                rows.append((u + 1, i + 1, int(np.clip(round(r), 1, 5))))
    df = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])
    df["timestamp"] = 881250949
    return df


@pytest.mark.parametrize("Model", MODELS)
def test_prediction_in_range(Model, train_df):
    m = Model().fit(train_df)
    for u, i in [(1, 1), (2, 5), (999, 1), (1, 999), (999, 999)]:  # incl. unknown
        assert 1.0 <= m.predict(u, i) <= 5.0


@pytest.mark.parametrize("Model", MODELS)
def test_seen_movies_excluded(Model, train_df):
    m = Model().fit(train_df)
    seen = set(train_df[train_df.user_id == 1].movie_id)
    recs = m.recommend(1, k=10)
    assert len(recs) == 10
    assert list(recs.columns) == ["movie_id", "score"]
    assert not (set(recs.movie_id) & seen)


@pytest.mark.parametrize("Model", MODELS)
def test_profile_for_new_user(Model, train_df):
    m = Model().fit(train_df)
    profile = {1: 5, 2: 4, 3: 1}
    recs = m.recommend_for_profile(profile, k=5)
    assert len(recs) == 5
    assert not (set(recs.movie_id) & set(profile))


def test_bias_beats_global_mean_on_train(train_df):
    def rmse(model):
        p = [model.predict(u, i) for u, i in zip(train_df.user_id, train_df.movie_id)]
        return float(np.sqrt(np.mean((np.array(p) - train_df.rating) ** 2)))

    assert rmse(BiasBaseline().fit(train_df)) < rmse(GlobalMean().fit(train_df))


def test_global_mean_value(train_df):
    m = GlobalMean().fit(train_df)
    assert m.predict(1, 1) == pytest.approx(train_df.rating.mean())
