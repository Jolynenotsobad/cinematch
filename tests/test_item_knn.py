"""Unit tests for Role 2 ItemKNN (residual & raw modes, zero shrinkage, explanations, registry)."""
import numpy as np

from src.app_helpers import load_model_registry, save_model_artifact
from src.data_utils import chronological_split
from src.item_knn import ItemKNN


def test_item_knn_residual_and_raw_modes(ratings):
    train, _, _ = chronological_split(ratings)
    for use_res in (True, False):
        model = ItemKNN(k=10, shrinkage=0.0, use_residuals=use_res).fit(train)
        assert not np.isnan(model.sim).any()
        assert np.allclose(np.diag(model.sim), 0.0)
        assert model.sim.dtype == np.float32

        recs = model.recommend(user_id=1, k=5, exclude_seen=True)
        seen = set(train.loc[train.user_id == 1, "movie_id"])
        assert {"movie_id", "score", "explanation"}.issubset(recs.columns)
        assert len(recs) == 5
        assert not (set(recs["movie_id"]) & seen)
        assert recs["score"].between(1.0, 5.0).all()
        assert 1.0 <= model.predict(1, 999_999) <= 5.0


def test_item_knn_profile_and_explanation(ratings):
    train, _, _ = chronological_split(ratings)
    model = ItemKNN(k=10, shrinkage=5.0, use_residuals=True).fit(train)
    profile = {1: 5.0, 2: 1.0, 3: 4.0}
    recs = model.recommend_for_profile(profile, k=5)
    assert len(recs) == 5
    assert not (set(profile) & set(recs["movie_id"]))
    assert recs["score"].between(1.0, 5.0).all()
    expl = model.explain_recommendation(profile, int(recs["movie_id"].iloc[0]))
    assert isinstance(expl, str) and len(expl) > 0


def test_item_knn_artifact_roundtrip_with_registry(ratings, tmp_path):
    train, val, _ = chronological_split(ratings)
    model = ItemKNN(k=10, shrinkage=5.0, use_residuals=True).fit(train)
    save_model_artifact(model, tmp_path / "item_knn.joblib", fit_df=train, fit_split="train")
    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    assert reg["item_knn"]["status"] == "loaded"
    assert reg["item_knn"]["model"].recommend(1, k=3).equals(model.recommend(1, k=3))
