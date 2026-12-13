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
