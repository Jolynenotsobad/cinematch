"""Unit tests for Role 6 shared validation helpers and MODEL_REGISTRY."""
import joblib
import pandas as pd

from src.app_helpers import (
    get_available_models,
    get_cold_start_genre_recommendations,
    load_csv_artifact,
    load_model_registry,
    validate_chat_input,
    validate_genres,
    validate_k,
    validate_profile,
    validate_rating,
    validate_user_id,
)
from src.data_utils import chronological_split
from src.recommenders import PopularityRecommender


def test_validate_user_id():
    ok, msg = validate_user_id(5, [1, 2, 5, 10])
    assert ok and msg == ""

    ok, msg = validate_user_id(999, [1, 2, 5, 10])
    assert not ok and "not found" in msg.lower()

    ok, msg = validate_user_id("abc", [1, 2, 5])
    assert not ok and "whole number" in msg.lower()


def test_validate_rating_and_k():
    assert validate_rating(4)[0] is True
    assert validate_rating(1.0)[0] is True
    assert validate_rating(5.0)[0] is True
    assert validate_rating(0)[0] is False
    assert validate_rating(6)[0] is False
    assert validate_rating("bad")[0] is False

    assert validate_k(10) == (10, None)
    assert validate_k(0)[0] == 1
    assert validate_k(100)[0] == 50
    assert validate_k("bad")[0] == 10


def test_validate_profile_warnings_and_errors():
    valid_movies = [1, 2, 3, 4, 5]

    # Empty profile -> error
    cleaned, warns, errs = validate_profile({}, valid_movies, model_key="user_knn")
    assert not cleaned and errs

    # Unknown movie + out-of-range rating -> warnings, valid movie kept, CF low-count warning
    cleaned, warns, errs = validate_profile(
        {1: 5, 999: 4, 2: 9}, valid_movies, model_key="user_knn", min_ratings_for_cf=3
    )
    assert cleaned == {1: 5.0}
    assert not errs
    assert len(warns) >= 3  # unknown movie, bad rating, and <3 ratings for CF


def test_validate_genres_and_chat_input():
    valid, err = validate_genres(["Action", "FakeGenre", "Sci-Fi"])
    assert valid == ["Action", "Sci-Fi"] and err is None

    valid, err = validate_genres(["NotAGenre"])
    assert valid == [] and err is not None

    assert validate_chat_input("What is the most common genre?")[0] is True
    assert validate_chat_input("   ")[0] is False
    assert validate_chat_input("x" * 600, max_chars=500)[0] is False
    assert validate_chat_input("hi", calls_used=25, max_calls=25)[0] is False


def test_model_registry_fallback_and_saved_artifact(ratings, tmp_path):
    train, _, _ = chronological_split(ratings)

    # Empty artifacts dir -> falls back to live-fitted PopularityRecommender
    reg = load_model_registry(train_df=train, artifacts_dir=tmp_path)
    avail = get_available_models(reg)
    assert "popularity" in avail
    assert reg["popularity"]["status"] == "fitted_live"
    assert reg["user_knn"]["status"] == "missing"

    # Saved valid artifact -> loaded from disk
    pop = PopularityRecommender(m=10.0).fit(train)
    joblib.dump(pop, tmp_path / "popularity.joblib")
    reg2 = load_model_registry(train_df=train, artifacts_dir=tmp_path)
    assert reg2["popularity"]["status"] == "loaded"

    # Non-BaseRecommender artifact -> marked invalid without crashing
    joblib.dump({"not": "a model"}, tmp_path / "user_knn.joblib")
    reg3 = load_model_registry(train_df=train, artifacts_dir=tmp_path)
    assert reg3["user_knn"]["status"] == "invalid"
    assert reg3["user_knn"]["model"] is None


def test_cold_start_genre_recommendations(ratings, items):
    train, _, _ = chronological_split(ratings)
    recs = get_cold_start_genre_recommendations(["Action", "Drama"], items_df=items, ratings_df=train, k=5)
    assert not recs.empty
    assert len(recs) <= 5
    assert list(recs.columns) == ["movie_id", "title", "release_year", "genres", "score", "explanation"]
    assert recs["score"].is_monotonic_decreasing


def test_load_csv_artifact_handles_missing_and_valid(tmp_path):
    df, err = load_csv_artifact(tmp_path / "missing.csv")
    assert df is None and err is not None

    sample = pd.DataFrame({"model": ["popularity"], "RMSE": [1.05]})
    csv_path = tmp_path / "model_comparison.csv"
    sample.to_csv(csv_path, index=False)
    df2, err2 = load_csv_artifact(csv_path)
    assert err2 is None and len(df2) == 1
