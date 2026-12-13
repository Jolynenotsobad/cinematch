"""Train/inference parity & golden-reference consistency tests (Role 6)."""
from __future__ import annotations

from src import config
from src.app_helpers import (
    build_fit_splits,
    export_reference_predictions,
    load_model_registry,
    save_model_artifact,
    verify_registry_against_reference,
)
from src.data_utils import chronological_split
from src.recommenders import PopularityRecommender


def test_golden_reference_passes_when_artifact_and_notebook_agree(ratings, items, tmp_path):
    train, val, _ = chronological_split(ratings)
    train_val = build_fit_splits(train, val)["train_val"]

    nb_model = PopularityRecommender(m=25.0).fit(train_val)
    ref_csv = tmp_path / "reference_predictions.csv"
    export_reference_predictions(
        models={"popularity": nb_model},
        fit_df=train_val,
        user_ids=[1, 5, 10],
        sample_profile={1: 5.0, 2: 4.0, 3: 2.0},
        out_path=ref_csv,
        fit_split="train_val",
        k=5,
    )

    save_model_artifact(nb_model, tmp_path / "popularity.joblib", fit_df=train_val, fit_split="train_val")
    registry = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)

    mismatches = verify_registry_against_reference(registry, items_df=items, ref_path=ref_csv)
    assert mismatches == []


def test_golden_reference_catches_stale_hyperparameter_on_same_split(ratings, items, tmp_path):
    """Catches a stale artifact (m=5.0) vs. notebook reference (m=80.0) even on the same split."""
    train, val, _ = chronological_split(ratings)
    train_val = build_fit_splits(train, val)["train_val"]

    notebook_model = PopularityRecommender(m=80.0).fit(train_val)
    ref_csv = tmp_path / "reference_predictions.csv"
    export_reference_predictions(
        models={"popularity": notebook_model},
        fit_df=train_val,
        user_ids=[1, 5],
        sample_profile={1: 5.0, 2: 4.0},
        out_path=ref_csv,
        fit_split="train_val",
        k=5,
    )

    stale_artifact = PopularityRecommender(m=5.0).fit(train_val)
    save_model_artifact(stale_artifact, tmp_path / "popularity.joblib", fit_df=train_val, fit_split="train_val")
    registry = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)

    mismatches = verify_registry_against_reference(registry, items_df=items, ref_path=ref_csv)
    assert len(mismatches) > 0


def test_golden_reference_catches_train_vs_train_val_split_mismatch(ratings, items, tmp_path):
    """Catches an artifact fitted on `train` when the reference was exported on `train_val`."""
    train, val, _ = chronological_split(ratings)
    train_val = build_fit_splits(train, val)["train_val"]

    nb_model = PopularityRecommender(m=25.0).fit(train_val)
    ref_csv = tmp_path / "reference_predictions.csv"
    export_reference_predictions(
        models={"popularity": nb_model},
        fit_df=train_val,
        user_ids=[1, 5],
        sample_profile={1: 5.0},
        out_path=ref_csv,
        fit_split="train_val",
        k=5,
    )

    wrong_split_model = PopularityRecommender(m=25.0).fit(train)
    save_model_artifact(wrong_split_model, tmp_path / "popularity.joblib", fit_df=train, fit_split="train")
    registry = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)

    mismatches = verify_registry_against_reference(registry, items_df=items, ref_path=ref_csv)
    assert any("fit_split" in m for m in mismatches)


def test_committed_reference_predictions_if_present():
    """Once train_all.py exports results/reference_predictions.csv, verify real artifacts match it."""
    ref_path = config.RESULTS / "reference_predictions.csv"
    if not ref_path.exists() or not (config.DATA_SPLITS / "train.parquet").exists():
        return
    from src.data_utils import load_items, load_splits

    train, val, _ = load_splits()
    items = load_items()
    registry = load_model_registry(train_df=train, val_df=val, artifacts_dir=config.ARTIFACTS)
    assert verify_registry_against_reference(registry, items_df=items, ref_path=ref_path) == []
