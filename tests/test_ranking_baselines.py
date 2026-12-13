import pandas as pd

from src.data_utils import chronological_split
from src.ranking_baselines import MostRatedRecommender
from src.recommenders import PopularityRecommender


def _frame(rows):
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


def test_most_rated_orders_by_rating_count():
    # movie 3 rated by 3 users, movie 1 by 2, movie 2 by 1
    train = _frame([(1, 3, 2, 1), (2, 3, 2, 2), (3, 3, 2, 3), (1, 1, 5, 4), (2, 1, 5, 5), (3, 2, 5, 6)])
    model = MostRatedRecommender().fit(train)
    recs = model.recommend_for_profile({}, k=3)
    assert list(recs["movie_id"]) == [3, 1, 2]
    assert list(recs["score"]) == [3.0, 2.0, 1.0]


def test_most_rated_excludes_seen_and_returns_k(ratings):
    train, _, _ = chronological_split(ratings)
    model = MostRatedRecommender().fit(train)
    recs = model.recommend(user_id=1, k=7)
    seen = set(train.loc[train.user_id == 1, "movie_id"])
    assert list(recs.columns) == ["movie_id", "score"]
    assert len(recs) == 7
    assert not set(recs["movie_id"]) & seen
    assert recs["score"].is_monotonic_decreasing


def test_most_rated_ties_break_by_mean_then_movie_id():
    # movies 1, 2, 3 all have 2 ratings; means are 3.0, 5.0, 5.0 -> expected order 2, 3, 1
    train = _frame([(1, 1, 2, 1), (2, 1, 4, 2), (1, 2, 5, 3), (2, 2, 5, 4), (1, 3, 5, 5), (2, 3, 5, 6)])
    recs = MostRatedRecommender().fit(train).recommend_for_profile({}, k=3)
    assert list(recs["movie_id"]) == [2, 3, 1]


def test_most_rated_predict_uses_item_mean_with_global_fallback(ratings):
    train, _, _ = chronological_split(ratings)
    model = MostRatedRecommender().fit(train)
    assert 1 <= model.predict(1, 1) <= 5
    assert model.predict(1, 999_999) == model.global_mean_


def test_most_rated_is_independent_of_row_order(ratings):
    train, _, _ = chronological_split(ratings)
    a = MostRatedRecommender().fit(train).recommend(1, k=10)
    b = MostRatedRecommender().fit(train.sample(frac=1, random_state=3)).recommend(1, k=10)
    assert a.equals(b)


def test_popularity_ties_are_deterministic_by_movie_id():
    # every movie has identical stats -> a pure tie; order must be ascending movie_id
    rows = [(u, m, 4, 1000 + m) for u in range(1, 6) for m in range(1, 301)]
    shuffled = _frame(rows).sample(frac=1, random_state=11)
    model = PopularityRecommender().fit(shuffled)
    assert list(model.item_stats_.index) == sorted(model.item_stats_.index)
    recs = model.recommend_for_profile({1: 5}, k=3)
    assert list(recs["movie_id"]) == [2, 3, 4]
