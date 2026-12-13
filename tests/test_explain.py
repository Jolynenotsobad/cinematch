import numpy as np
import pandas as pd

from src.explain import explanation_sentence
from src.item_knn import ItemKNN
from src.mf import MatrixFactorization
from src.user_knn import UserKNN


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
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


def unseen_movie(train, user):
    seen = set(train[train.user_id == user].movie_id)
    return next(m for m in range(1, 26) if m not in seen)  # a movie of user 1's own taste group


TITLES = {i: f"Movie {i}" for i in range(1, 51)}


# ------------------------------------------------------------ ItemKNN
def test_item_explain_uses_only_movies_the_user_rated():
    train = make_data()
    m = ItemKNN().fit(train)
    movie = unseen_movie(train, 1)
    e = m.explain(movie, user_id=1, n=3)
    own = train[train.user_id == 1].set_index("movie_id").rating
    t = e["because_you_rated"]
    assert not e["fallback"] and 1 <= len(t) <= 3
    for r in t.itertuples():
        assert r.movie_id in own.index and r.user_rating == own[r.movie_id]
        assert r.movie_id <= 25                       # same taste group as the target movie
    assert (t.weight_share > 0).all() and t.weight_share.sum() <= 1.0 + 1e-6
    assert abs(e["predicted"] - m.predict(1, movie)) < 1e-6


def test_item_explain_profile_and_fallbacks():
    train = make_data()
    m = ItemKNN().fit(train)
    e = m.explain(3, ratings={1: 5, 2: 5, 4: 4, 30: 1})
    assert not e["fallback"] and set(e["because_you_rated"].movie_id) <= {1, 2, 4, 30}
    assert m.explain(999, user_id=1)["fallback"]       # unknown movie
    assert m.explain(3, user_id=999)["fallback"]       # unknown user
    assert m.explain(3, ratings={})["fallback"]        # empty profile


# ------------------------------------------------------------ UserKNN
def test_user_explain_counts_are_consistent():
    train = make_data()
    m = UserKNN().fit(train)
    movie = unseen_movie(train, 1)
    e = m.explain(movie, user_id=1, n=3)
    assert not e["fallback"]
    assert 0 < e["n_liked"] <= e["n_neighbors"] <= m.k
    assert abs(e["share_liked"] - e["n_liked"] / e["n_neighbors"]) < 1e-9
    assert e["n_liked"] / e["n_neighbors"] > 0.5      # same taste group -> most neighbours liked it
    rated_it = set(train[train.movie_id == movie].user_id)
    assert set(e["neighbors"].user_id) <= rated_it     # every shown neighbour really rated it
    assert abs(e["predicted"] - m.predict(1, movie)) < 1e-6


def test_user_explain_profile_and_fallbacks():
    train = make_data()
    m = UserKNN().fit(train)
    e = m.explain(3, ratings={1: 5, 2: 5, 4: 4, 30: 1, 31: 1})
    assert not e["fallback"] and e["n_liked"] <= e["n_neighbors"]
    assert m.explain(999, user_id=1)["fallback"]
    assert m.explain(3, user_id=999)["fallback"]
    assert m.explain(3, ratings={})["fallback"]


# ------------------------------------------------------------ MF
def test_mf_explain_parts_add_up_to_the_prediction():
    train = make_data()
    m = MatrixFactorization(n_factors=5, n_epochs=30).fit(train)
    movie = unseen_movie(train, 1)
    e = m.explain(movie, user_id=1)
    total = e["global_mean"] + e["user_bias"] + e["movie_bias"] + e["taste_match"]
    assert abs(np.clip(total, 1, 5) - e["predicted"]) < 1e-6
    assert abs(e["predicted"] - m.predict(1, movie)) < 1e-4
    own = set(train[train.user_id == 1].movie_id)
    assert set(e["similar_rated"].movie_id) <= own


def test_mf_explain_profile_and_fallbacks():
    train = make_data()
    m = MatrixFactorization(n_factors=5, n_epochs=30).fit(train)
    e = m.explain(3, ratings={1: 5, 2: 5, 4: 4, 30: 1})
    assert 1.0 <= e["predicted"] <= 5.0 and set(e["similar_rated"].movie_id) <= {1, 2, 4, 30}
    assert m.explain(999, user_id=1)["fallback"]
    assert m.explain(3, user_id=999)["predicted"] >= 1.0


# ------------------------------------------------------------ sentences
def test_sentences_are_readable_and_use_titles():
    train = make_data()
    movie = unseen_movie(train, 1)
    s1 = explanation_sentence(ItemKNN().fit(train).explain(movie, user_id=1), TITLES)
    s2 = explanation_sentence(UserKNN().fit(train).explain(movie, user_id=1), TITLES)
    s3 = explanation_sentence(MatrixFactorization(n_factors=5, n_epochs=30).fit(train).explain(movie, user_id=1), TITLES)
    assert "Because you rated" in s1 and "Movie " in s1
    assert "users with tastes similar" in s2 and " of " in s2
    assert "taste" in s3
    fb = explanation_sentence(ItemKNN().fit(train).explain(999, user_id=1), TITLES)
    assert "average" in fb
