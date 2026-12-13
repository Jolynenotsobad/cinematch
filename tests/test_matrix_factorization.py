"""Unit tests for Role 2 MatrixFactorization and TruncatedSVDBaseline."""
import time

from src.app_helpers import load_model_registry, save_model_artifact
from src.data_utils import chronological_split
from src.matrix_factorization import MatrixFactorization, TruncatedSVDBaseline


def test_matrix_factorization_predictions_recommendations_and_foldin(ratings):
    train, _, _ = chronological_split(ratings)
    model = MatrixFactorization(n_factors=8, lr=0.02, reg=0.05, n_epochs=10, batch_size=64, seed=42).fit(train)

    assert 1.0 <= model.predict(1, 1) <= 5.0
    assert 1.0 <= model.predict(999_999, 999_999) <= 5.0

    recs = model.recommend(user_id=1, k=5, exclude_seen=True)
    seen = set(train.loc[train.user_id == 1, "movie_id"])
    assert {"movie_id", "score", "explanation"}.issubset(recs.columns)
    assert len(recs) == 5
    assert not (set(recs["movie_id"]) & seen)
    assert recs["score"].between(1.0, 5.0).all()
    assert recs["score"].is_monotonic_decreasing

    t0 = time.perf_counter()
    prof_recs = model.recommend_for_profile({1: 5.0, 2: 4.0, 3: 2.0}, k=5)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert len(prof_recs) == 5
    assert not ({1, 2, 3} & set(prof_recs["movie_id"]))
    assert prof_recs["score"].between(1.0, 5.0).all()

    # Adaptive stronger ridge on <10 rating profiles stays bounded and deterministic
    model_custom = MatrixFactorization(n_factors=8, lr=0.02, reg=0.05, n_epochs=10, batch_size=64, fold_in_reg=2.0, seed=42).fit(train)
    assert model_custom.recommend_for_profile({1: 5.0, 2: 4.0, 3: 2.0}, k=5)["score"].between(1.0, 5.0).all()


def test_truncated_svd_sanity_baseline(ratings):
    train, _, _ = chronological_split(ratings)
    model = TruncatedSVDBaseline(n_factors=6, seed=42).fit(train)
    assert 1.0 <= model.predict(1, 1) <= 5.0
    assert 1.0 <= model.predict(999_999, 999_999) <= 5.0
    recs = model.recommend(user_id=1, k=5, exclude_seen=True)
    assert len(recs) == 5
    assert recs["score"].between(1.0, 5.0).all()
    prof_recs = model.recommend_for_profile({1: 5.0, 2: 2.0}, k=4)
    assert len(prof_recs) == 4


def test_matrix_factorization_artifact_roundtrip_with_registry(ratings, tmp_path):
    train, val, _ = chronological_split(ratings)
    model = MatrixFactorization(n_factors=8, n_epochs=8, batch_size=64, seed=42).fit(train)
    save_model_artifact(model, tmp_path / "matrix_factorization.joblib", fit_df=train, fit_split="train")
    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    assert reg["matrix_factorization"]["status"] == "loaded"
    assert reg["matrix_factorization"]["model"].recommend(1, k=3).equals(model.recommend(1, k=3))
