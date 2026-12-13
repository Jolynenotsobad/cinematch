import numpy as np
import pandas as pd

from src.recommenders import BiasBaseline, GlobalMean
from src.user_knn import UserKNN


def make_data(seed=42):
    """60 users x 50 movies in 2 taste groups: group A likes movies 1-25,
    group B likes movies 26-50. Gives KNN something real to find."""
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
    m = UserKNN().fit(train)
    for u, i in [(1, 1), (40, 3), (999, 1), (1, 999), (999, 999)]:  # incl. unknown
        assert 1.0 <= m.predict(u, i) <= 5.0


def test_seen_movies_excluded():
    train, _ = make_data()
    m = UserKNN().fit(train)
    seen = set(train[train.user_id == 1].movie_id)
    recs = m.recommend(1, k=10)
    assert len(recs) == 10 and list(recs.columns) == ["movie_id", "score"]
    assert not (set(recs.movie_id) & seen)


def test_recommend_scores_match_predict():
    train, _ = make_data()
    m = UserKNN().fit(train)
    recs = m.recommend(3, k=5)
    for mid, score in zip(recs.movie_id, recs.score):
        assert abs(m.predict(3, mid) - score) < 1e-4


def test_beats_global_mean_on_held_out():
    train, test = make_data()
    assert rmse(UserKNN().fit(train), test) < rmse(GlobalMean().fit(train), test)


def test_beats_bias_baseline_when_taste_groups_exist():
    train, test = make_data()
    assert rmse(UserKNN().fit(train), test) < rmse(BiasBaseline().fit(train), test)


def test_new_user_profile_gets_matching_group():
    train, _ = make_data()
    m = UserKNN().fit(train)
    # a brand-new user who loves the first group's movies
    profile = {1: 5, 2: 5, 3: 4, 4: 5, 30: 1, 31: 1}
    recs = m.recommend_for_profile(profile, k=5)
    assert len(recs) == 5 and not (set(recs.movie_id) & set(profile))
    assert all(mid <= 25 for mid in recs.movie_id)  # same taste group


def test_empty_or_constant_profile_falls_back():
    train, _ = make_data()
    m = UserKNN().fit(train)
    assert len(m.recommend_for_profile({}, k=5)) == 5
    assert len(m.recommend_for_profile({1: 4, 2: 4, 3: 4}, k=5)) == 5


def test_unknown_user_uses_bias_baseline():
    train, _ = make_data()
    m = UserKNN().fit(train)
    assert m.predict(999, 1) == m.bias_.predict(999, 1)


def test_raw_cosine_option_runs():
    train, test = make_data()
    assert 0 < rmse(UserKNN(similarity="cosine").fit(train), test) < 2


def test_pearson_matches_numpy_on_common_movies():
    train, _ = make_data()
    m = UserKNN(similarity="pearson", shrinkage=0.0, min_overlap=2).fit(train)
    a, b = 1, 2
    ra = train[train.user_id == a].set_index("movie_id").rating
    rb = train[train.user_id == b].set_index("movie_id").rating
    common = ra.index.intersection(rb.index)
    expected = np.corrcoef(ra[common], rb[common])[0, 1]
    got = m.sim[m._user_pos[a], m._user_pos[b]]
    assert abs(got - expected) < 1e-4


def test_pearson_min_overlap_zeroes_small_overlaps():
    train, _ = make_data()
    m = UserKNN(similarity="pearson", shrinkage=0.0, min_overlap=10_000).fit(train)
    assert np.all(m.sim == 0)


def test_pearson_runs_and_beats_global_mean():
    train, test = make_data()
    assert rmse(UserKNN(similarity="pearson").fit(train), test) < rmse(GlobalMean().fit(train), test)
    recs = UserKNN(similarity="pearson").fit(train).recommend_for_profile({1: 5, 2: 5, 3: 4, 30: 1}, k=5)
    assert len(recs) == 5


def test_zero_shrinkage_gives_no_nan():
    train, _ = make_data()
    for sim in ("centered_cosine", "cosine", "pearson"):
        m = UserKNN(shrinkage=0.0, similarity=sim).fit(train)
        assert not np.isnan(m.sim).any()
        assert 1.0 <= m.predict(1, 1) <= 5.0
