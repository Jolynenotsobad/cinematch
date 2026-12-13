import numpy as np
import pandas as pd

from src.recommenders import GlobalMean
from src.mf import MatrixFactorization, TruncatedSVDRecommender


def make_data(seed=42):
    """60 users x 50 movies in 2 taste groups (A likes movies 1-25, B likes 26-50)."""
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


def fast_mf(**kw):
    params = dict(n_factors=5, n_epochs=30)
    params.update(kw)
    return MatrixFactorization(**params)


# ---------------------------------------------------------------- MF
def test_mf_prediction_in_range():
    train, _ = make_data()
    m = fast_mf().fit(train)
    for u, i in [(1, 1), (40, 3), (999, 1), (1, 999), (999, 999)]:  # incl. unknown
        assert 1.0 <= m.predict(u, i) <= 5.0


def test_mf_seen_movies_excluded():
    train, _ = make_data()
    m = fast_mf().fit(train)
    seen = set(train[train.user_id == 1].movie_id)
    recs = m.recommend(1, k=10)
    assert len(recs) == 10 and list(recs.columns) == ["movie_id", "score"]
    assert not (set(recs.movie_id) & seen)


def test_mf_recommend_scores_match_predict():
    train, _ = make_data()
    m = fast_mf().fit(train)
    recs = m.recommend(3, k=5)
    for mid, score in zip(recs.movie_id, recs.score):
        assert abs(m.predict(3, mid) - score) < 1e-4


def test_mf_beats_global_mean_on_held_out():
    train, test = make_data()
    assert rmse(fast_mf().fit(train), test) < rmse(GlobalMean().fit(train), test)


def test_mf_history_has_one_value_per_epoch_and_improves():
    train, test = make_data()
    m = fast_mf(n_epochs=15).fit(train, val=test)
    assert len(m.history_) == 15
    assert m.history_[-1] < m.history_[0]


def test_mf_same_seed_same_result():
    train, _ = make_data()
    a = fast_mf(n_epochs=5).fit(train)
    b = fast_mf(n_epochs=5).fit(train)
    assert np.allclose(a.P, b.P) and np.allclose(a.bi, b.bi)


def test_mf_new_user_profile_gets_matching_group():
    train, _ = make_data()
    m = fast_mf().fit(train)
    profile = {1: 5, 2: 5, 3: 4, 4: 5, 30: 1, 31: 1}
    recs = m.recommend_for_profile(profile, k=5)
    assert len(recs) == 5 and not (set(recs.movie_id) & set(profile))
    assert all(mid <= 25 for mid in recs.movie_id)


def test_mf_empty_profile_and_unknown_user_work():
    train, _ = make_data()
    m = fast_mf().fit(train)
    assert len(m.recommend_for_profile({}, k=5)) == 5
    assert len(m.recommend(999, k=5)) == 5


# -------------------------------------------------------------- SVD
def test_svd_basics():
    train, test = make_data()
    m = TruncatedSVDRecommender(n_factors=5).fit(train)
    for u, i in [(1, 1), (999, 1), (1, 999)]:
        assert 1.0 <= m.predict(u, i) <= 5.0
    seen = set(train[train.user_id == 1].movie_id)
    recs = m.recommend(1, k=10)
    assert len(recs) == 10 and not (set(recs.movie_id) & seen)
    assert rmse(m, test) < rmse(GlobalMean().fit(train), test)


def test_svd_profile_and_empty_profile():
    train, _ = make_data()
    m = TruncatedSVDRecommender(n_factors=5).fit(train)
    recs = m.recommend_for_profile({1: 5, 2: 5, 3: 4, 4: 5, 30: 1, 31: 1}, k=5)
    assert len(recs) == 5
    assert all(mid <= 25 for mid in recs.movie_id)
    assert len(m.recommend_for_profile({}, k=5)) == 5
