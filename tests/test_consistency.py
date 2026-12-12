"""Train/inference parity tests (Role 6): app outputs must match notebook outputs."""
import joblib
import numpy as np

from src.app_helpers import (
    get_recommendations_for_profile,
    get_recommendations_for_user,
    load_model_registry,
)
from src.data_utils import chronological_split
from src.recommenders import PopularityRecommender


def test_app_user_recommendations_match_direct_model(ratings, items, tmp_path):
    train, _, _ = chronological_split(ratings)
    direct_model = PopularityRecommender(m=25.0).fit(train)
    joblib.dump(direct_model, tmp_path / "popularity.joblib")

    registry = load_model_registry(train_df=train, artifacts_dir=tmp_path)
    app_model = registry["popularity"]["model"]

    for uid in [1, 5, 10]:
        direct_recs = direct_model.recommend(user_id=uid, k=5, exclude_seen=True)
        app_recs = get_recommendations_for_user(app_model, user_id=uid, k=5, items_df=items, exclude_seen=True)

        assert list(app_recs["movie_id"]) == list(direct_recs["movie_id"])
        assert np.allclose(app_recs["score"].to_numpy(), direct_recs["score"].to_numpy())


def test_app_profile_recommendations_match_direct_model(ratings, items, tmp_path):
    train, _, _ = chronological_split(ratings)
    direct_model = PopularityRecommender(m=25.0).fit(train)
    joblib.dump(direct_model, tmp_path / "popularity.joblib")

    registry = load_model_registry(train_df=train, artifacts_dir=tmp_path)
    app_model = registry["popularity"]["model"]

    profile = {1: 5.0, 2: 4.0, 3: 2.0}
    direct_recs = direct_model.recommend_for_profile(profile, k=5)
    app_recs = get_recommendations_for_profile(app_model, profile, k=5, items_df=items)

    assert list(app_recs["movie_id"]) == list(direct_recs["movie_id"])
    assert np.allclose(app_recs["score"].to_numpy(), direct_recs["score"].to_numpy())
