from src.data_utils import chronological_split
from src.evaluation import mae, rmse
from src.recommenders import PopularityRecommender


def test_popularity_recommend_excludes_seen_and_returns_k(ratings):
    train, _, _ = chronological_split(ratings)
    model = PopularityRecommender().fit(train)
    recs = model.recommend(user_id=1, k=5)
    seen = set(train.loc[train.user_id == 1, "movie_id"])
    assert list(recs.columns) == ["movie_id", "score"]
    assert len(recs) == 5
    assert not set(recs["movie_id"]) & seen
    assert recs["score"].is_monotonic_decreasing


def test_popularity_profile_and_predict_range(ratings):
    train, _, _ = chronological_split(ratings)
    model = PopularityRecommender().fit(train)
    recs = model.recommend_for_profile({1: 5, 2: 4}, k=3)
    assert not {1, 2} & set(recs["movie_id"])
    assert 1 <= model.predict(1, 999_999) <= 5   # unseen movie -> global mean fallback
    assert 1 <= model.predict(1, 1) <= 5


def test_error_metrics():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0
    assert mae([1, 3], [2, 5]) == 1.5
