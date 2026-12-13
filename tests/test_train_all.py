"""End-to-end tests for src/train_all.py (Role 6)."""
from src.app_helpers import ARTIFACT_MODEL_SPECS, load_model_registry, verify_registry_against_reference
from src.data_utils import chronological_split
from src.train_all import train_all_models


def test_train_all_builds_and_verifies_all_models(ratings, items, tmp_path):
    train, val, _ = chronological_split(ratings)
    art_dir = tmp_path / "artifacts"
    res_dir = tmp_path / "results"

    models = train_all_models(
        train,
        val,
        items_df=items,
        split="train",
        artifacts_dir=art_dir,
        results_dir=res_dir,
        fast=True,
    )
    assert set(models.keys()) == {spec.key for spec in ARTIFACT_MODEL_SPECS}
    assert (res_dir / "reference_predictions.csv").exists()

    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=art_dir)
    for spec in ARTIFACT_MODEL_SPECS:
        assert reg[spec.key]["status"] == "loaded"
        assert reg[spec.key]["fit_split"] == "train"

    mismatches = verify_registry_against_reference(
        reg, items_df=items, ref_path=res_dir / "reference_predictions.csv"
    )
    assert mismatches == []


def test_build_models_reads_content_and_hybrid_best_params(items):
    from src.item_knn import ItemKNN
    from src.matrix_factorization import MatrixFactorization
    from src.train_all import build_models

    best_params_iknn = {
        "content_based": {"representation": "tfidf", "bayes_m": 500.0, "prior_weight": 0.25},
        "hybrid": {
            "cf_backbone": "item_knn",
            "alpha": 0.2,
            "norm_method": "zscore",
            "switching_threshold": 15,
        },
    }
    models = build_models(best_params=best_params_iknn, items_df=items, fast=True)
    cb = models["content_based"]
    hyb = models["hybrid"]
    assert cb.representation == "tfidf"
    assert cb.bayes_m == 500.0
    assert cb.prior_weight == 0.25
    assert isinstance(hyb.cf_model, ItemKNN)
    assert hyb.content_model.bayes_m == 500.0
    assert hyb.alpha == 0.2
    assert hyb.norm_method == "zscore"
    assert hyb.switching_threshold == 15

    best_params_mf = {
        "hybrid": {"cf_backbone": "matrix_factorization", "alpha": 0.4, "norm_method": "minmax", "switching_threshold": 8}
    }
    models_mf = build_models(best_params=best_params_mf, items_df=items, fast=True)
    assert isinstance(models_mf["hybrid"].cf_model, MatrixFactorization)
    assert models_mf["hybrid"].alpha == 0.4


def test_train_all_train_val_keeps_cluster_on_train_and_verifies(ratings, items, tmp_path):
    train, val, _ = chronological_split(ratings)
    art_dir = tmp_path / "artifacts"
    res_dir = tmp_path / "results"

    train_all_models(
        train,
        val,
        items_df=items,
        split="train_val",
        artifacts_dir=art_dir,
        results_dir=res_dir,
        fast=True,
    )

    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=art_dir)
    for spec in ARTIFACT_MODEL_SPECS:
        assert reg[spec.key]["status"] == "loaded"
        expected_split = "train" if spec.key == "cluster_cold_start" else "train_val"
        assert reg[spec.key]["fit_split"] == expected_split

    mismatches = verify_registry_against_reference(
        reg, items_df=items, ref_path=res_dir / "reference_predictions.csv"
    )
    assert mismatches == []
