"""Unit tests for Role 2 UserKNN (similarities, shrinkage=0, short Pearson, explanations, registry)."""
import numpy as np

from src.app_helpers import load_model_registry, save_model_artifact
from src.data_utils import chronological_split
from src.user_knn import UserKNN


def test_user_knn_similarities_and_zero_shrinkage(ratings):
    train, _, _ = chronological_split(ratings)
    for sim in ("centered_cosine", "cosine", "pearson"):
        model = UserKNN(k=10, shrinkage=0.0, similarity=sim, min_overlap=2).fit(train)
        assert not np.isnan(model.sim).any()
        assert np.allclose(np.diag(model.sim), 0.0)
        recs = model.recommend(user_id=1, k=5, exclude_seen=True)
        seen = set(train.loc[train.user_id == 1, "movie_id"])
        assert {"movie_id", "score", "explanation"}.issubset(recs.columns)
        assert len(recs) == 5
        assert not (set(recs["movie_id"]) & seen)
        assert recs["score"].between(1.0, 5.0).all()
        assert all(isinstance(e, str) and len(e) > 0 for e in recs["explanation"])


def test_user_knn_pearson_handles_short_cold_start_profile(ratings):
    train, _, _ = chronological_split(ratings)
    model = UserKNN(k=10, shrinkage=2.0, similarity="pearson", min_overlap=5).fit(train)
    # 3-rating profile is shorter than min_overlap=5, must still yield non-zero similarities & recs
    short_profile = {1: 5.0, 2: 2.0, 3: 4.0}
    sim, _ = model._profile_similarity(short_profile)
    assert sim is not None and np.any(sim != 0.0)
    recs = model.recommend_for_profile(short_profile, k=5)
    assert len(recs) == 5
    assert not (set(short_profile) & set(recs["movie_id"]))
    assert recs["score"].between(1.0, 5.0).all()


def test_user_knn_artifact_roundtrip_with_registry(ratings, tmp_path):
    train, val, _ = chronological_split(ratings)
    model = UserKNN(k=10, shrinkage=5.0, similarity="centered_cosine").fit(train)
    save_model_artifact(model, tmp_path / "user_knn.joblib", fit_df=train, fit_split="train")
    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    assert reg["user_knn"]["status"] == "loaded"
    assert reg["user_knn"]["model"].recommend(1, k=3).equals(model.recommend(1, k=3))
