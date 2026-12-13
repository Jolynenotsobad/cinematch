import numpy as np
import pandas as pd

from src.recommenders import BiasBaseline, GlobalMean
from src.item_knn import ItemKNN


def make_data(seed=42):
    """60 users x 50 movies in 2 taste groups: group A likes movies 1-25,
    group B likes movies 26-50."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, 61):
        group = 0 if u <= 30 else 1
        for i in range(1, 51):
            if rng.random() < 0.5:
                likes = (i <= 25) == (group == 0)
                r = (4.4 if likes else 2.0) + rng.normal(0, 0.5)
                rows.append((u, i, int(np.clip(round(r), 1, 5)), 0))
    df = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    test = df.sample(frac=0.2, random_state=1)
    return df.drop(test.index), test


def rmse(model, test):
    p = np.array([model.predict(u, i) for u, i in zip(test.user_id, test.movie_id)])
    return float(np.sqrt(np.mean((p - test.rating.to_numpy()) ** 2)))


def test_prediction_in_range():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    for u, i in [(1, 1), (40, 3), (999, 1), (1, 999), (999, 999)]:
        assert 1.0 <= m.predict(u, i) <= 5.0


def test_seen_movies_excluded():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    seen = set(train[train.user_id == 1].movie_id)
    recs = m.recommend(1, k=10)
    assert len(recs) == 10 and list(recs.columns) == ["movie_id", "score"]
    assert not (set(recs.movie_id) & seen)


def test_recommend_scores_match_predict():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    recs = m.recommend(3, k=5)
    for mid, score in zip(recs.movie_id, recs.score):
        assert abs(m.predict(3, mid) - score) < 1e-4


def test_similarity_matrix_is_symmetric_and_shrunk():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    assert np.allclose(m.sim, m.sim.T, atol=1e-5)
    assert np.all(np.diag(m.sim) == 0)
    assert np.abs(m.sim).max() <= 1.0


def test_beats_global_mean_and_bias_on_held_out():
    train, test = make_data()
    e = rmse(ItemKNN().fit(train), test)
    assert e < rmse(GlobalMean().fit(train), test)
    assert e < rmse(BiasBaseline().fit(train), test)


def test_new_user_profile_gets_matching_group():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    profile = {1: 5, 2: 5, 3: 4, 4: 5, 30: 1, 31: 1}
    recs = m.recommend_for_profile(profile, k=5)
    assert len(recs) == 5 and not (set(recs.movie_id) & set(profile))
    assert all(mid <= 25 for mid in recs.movie_id)


def test_empty_profile_falls_back():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    assert len(m.recommend_for_profile({}, k=5)) == 5


def test_unknown_user_uses_bias_baseline():
    train, _ = make_data()
    m = ItemKNN().fit(train)
    assert m.predict(999, 1) == m.bias_.predict(999, 1)


def test_zero_shrinkage_gives_no_nan():
    train, _ = make_data()
    m = ItemKNN(shrinkage=0.0).fit(train)
    assert not np.isnan(m.sim).any()
    assert 1.0 <= m.predict(1, 1) <= 5.0
