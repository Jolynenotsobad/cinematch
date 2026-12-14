"""Tests for the Role 2 Phase 4 pipeline (src/final_cf.py) on the synthetic fixture."""
import json

import pandas as pd
import pytest

from src import final_cf
from src.app_helpers import compute_split_hash, load_model_registry
from src.data_utils import chronological_split
from src.item_knn import ItemKNN
from src.matrix_factorization import MatrixFactorization
from src.user_knn import UserKNN

TINY_PARAMS = {
    "bias_baseline": {"lam_item": 10.0, "lam_user": 15.0, "n_iter": 10},
    "user_knn": {"k": 10, "shrinkage": 5.0, "similarity": "centered_cosine", "min_overlap": 3},
    "item_knn": {"k": 10, "shrinkage": 0.0, "use_residuals": True},
    "matrix_factorization": {"n_factors": 4, "lr": 0.015, "reg": 0.1, "n_epochs": 5, "batch_size": 64},
}
TINY_GRID = {"n_factors": (4, 8), "lr": (0.015,), "reg": (0.1, 0.2)}


def _write_best_params(results_dir, train, val):
    """A best_params.json whose validation scores match what the code reproduces."""
    best = {"fit_split": "train"}
    for name, params in TINY_PARAMS.items():
        r, m = final_cf.validation_scores(final_cf.build_model(name, params).fit(train), val)
        best[name] = {**params, "val_rmse": round(r, 5), "val_mae": round(m, 5)}
    (results_dir / "best_params.json").write_text(json.dumps(best), encoding="utf-8")
    return best


@pytest.fixture
def splits(ratings):
    return chronological_split(ratings)


@pytest.fixture
def run_dirs(tmp_path):
    results, artifacts = tmp_path / "results", tmp_path / "artifacts"
    results.mkdir()
    artifacts.mkdir()
    return results, artifacts


def _run(splits, items, run_dirs, **kwargs):
    train, val, test = splits
    results, artifacts = run_dirs
    _write_best_params(results, train, val)
    kwargs.setdefault("mf_grid", TINY_GRID)
    kwargs.setdefault("epoch_options", (5, 8))
    return final_cf.run_final_cf(
        train, val, test, items, results_dir=results, artifacts_dir=artifacts, report_path=None,
        n_stat_users=10, log=lambda *_: None, **kwargs,
    )


def test_build_model_returns_each_cf_class():
    assert isinstance(final_cf.build_model("user_knn", TINY_PARAMS["user_knn"]), UserKNN)
    assert isinstance(final_cf.build_model("item_knn", TINY_PARAMS["item_knn"]), ItemKNN)
    mf = final_cf.build_model("matrix_factorization", TINY_PARAMS["matrix_factorization"])
    assert isinstance(mf, MatrixFactorization) and mf.seed == 42
    with pytest.raises(KeyError):
        final_cf.build_model("nope", {})


def test_full_run_refits_on_train_val_and_writes_outputs(splits, items, run_dirs):
    train, val, test = splits
    results, artifacts = run_dirs
    out = _run(splits, items, run_dirs)

    # artifacts: verified envelope, fitted on train + validation, reloadable by the app registry
    registry = load_model_registry(train_df=train, val_df=val, artifacts_dir=artifacts)
    for name in final_cf.CF_MODELS:
        assert registry[name]["status"] == "loaded"
        assert registry[name]["fit_split"] == "train_val"
    meta = registry["item_knn"]["metadata"]
    assert meta["n_ratings"] == len(train) + len(val)
    assert meta["split_hash"] == compute_split_hash(pd.concat([train, val], ignore_index=True))

    # best_params.json keeps the per-model keys and records the final fit
    best = json.loads((results / "best_params.json").read_text(encoding="utf-8"))
    assert best["phase"] == 4 and best["fit_split"] == "train_val" and best["tuned_on"] == "val"
    assert best["final_refit"]["n_ratings"] == len(train) + len(val)
    for name in final_cf.CF_MODELS:
        assert "val_rmse" in best[name]
    assert "changed_in_phase4" in best["matrix_factorization"]

    # test table: CF models plus three context baselines, logged as split == 'test'
    table = out["test"]
    assert set(final_cf.CF_MODELS) <= set(table["model"])
    assert {"global_mean", "user_mean", "item_mean"} <= set(table["model"])
    assert (table["n_fit_ratings"] == len(train) + len(val)).all()
    assert (table["n_test_ratings"] == len(test)).all()
    exp = pd.read_csv(results / "experiments.csv")
    assert set(exp.loc[exp["split"] == "test", "model"]) == set(table["model"])
    assert (exp.loc[exp["split"] == "test", "author"] == "Role2").all()
    assert (results / "cf_significance.csv").exists()
    assert (results / "cf_explanations_sample.csv").exists()
    assert (results / "cf_explanation_stats.csv").exists()


def test_tuning_never_logs_test_rows_and_keeps_phase3_unless_gain(splits, items, run_dirs):
    results, _ = run_dirs
    out = _run(splits, items, run_dirs)
    exp = pd.read_csv(results / "experiments.csv")
    tuning = exp[exp["notes"].fillna("").str.startswith("Phase 4 MF grid extension")]
    assert len(tuning) > 0 and (tuning["split"] == "val").all()
    mf = out["mf"]
    if not mf["changed"]:
        assert mf["params"] == mf["phase3_params"]
    else:
        assert mf["val_rmse"] <= mf["phase3_val_rmse"] - mf["min_gain"]
    merged = pd.read_csv(results / "mf_tuning.csv")
    assert set(merged["model"]) == {"matrix_factorization"}
    assert merged["val_rmse"].is_monotonic_increasing


def test_min_gain_blocks_a_tiny_improvement(splits):
    train, val, _ = splits
    current = {**TINY_PARAMS["matrix_factorization"]}
    r, m = final_cf.validation_scores(final_cf.build_model("matrix_factorization", current).fit(train), val)
    current.update(val_rmse=r, val_mae=m)
    res = final_cf.tune_matrix_factorization(
        train, val, current, grid=TINY_GRID, epoch_options=(5,), min_gain=10.0,
    )
    assert res["changed"] is False
    assert res["params"] == res["phase3_params"]
    assert not res["trials"].empty
    # the kept setting (4 factors) is the SMALLEST value of its axis, which is not a grid-edge worry
    assert "n_factors" not in res["edge_axes"]


def test_skip_tune_keeps_phase3_params(splits, items, run_dirs):
    results, _ = run_dirs
    out = _run(splits, items, run_dirs, skip_tune=True)
    assert out["mf"] is None
    best = json.loads((results / "best_params.json").read_text(encoding="utf-8"))
    assert best["matrix_factorization"]["n_factors"] == TINY_PARAMS["matrix_factorization"]["n_factors"]
    assert best["matrix_factorization"]["changed_in_phase4"] is False


def test_test_split_is_used_only_once(splits, items, run_dirs):
    _run(splits, items, run_dirs, skip_tune=True)
    with pytest.raises(RuntimeError, match="test"):
        _run(splits, items, run_dirs, skip_tune=True)
    _run(splits, items, run_dirs, skip_tune=True, force_test=True)  # explicit override works
    # ... and replaces its earlier rows in experiments.csv instead of duplicating them
    results, _ = run_dirs
    exp = pd.read_csv(results / "experiments.csv")
    test_rows = exp[(exp["split"] == "test") & (exp["author"] == "Role2")]
    assert len(test_rows) == len(set(test_rows["model"])) == 7


def test_reproduction_check_stops_on_a_changed_split(splits):
    train, val, _ = splits
    best = {n: {**p, "val_rmse": 0.5, "val_mae": 0.4} for n, p in TINY_PARAMS.items()}
    with pytest.raises(RuntimeError, match="could not be reproduced"):
        final_cf.reproduce_phase3(best, train, val)


def test_leakage_guard_rejects_overlapping_test(splits, items, tmp_path):
    train, val, test = splits
    train_val = pd.concat([train, val], ignore_index=True)
    fitted = final_cf.refit_final(
        {n: {**p, "val_rmse": 1.0, "val_mae": 1.0} for n, p in TINY_PARAMS.items()}, train_val,
    )
    info = {n: {"size_mb": 0.1} for n in final_cf.CF_MODELS}
    leaky_test = pd.concat([test, train.head(3)], ignore_index=True)
    with pytest.raises(RuntimeError, match="Leakage"):
        final_cf.final_test_evaluation(
            fitted, {n: dict(p) for n, p in TINY_PARAMS.items()}, train_val, leaky_test, items, info, tmp_path,
        )
    assert not (tmp_path / final_cf.TEST_GUARD_FILE).exists()


def test_explanation_kinds_match_real_model_fallback_texts(splits):
    train, _, _ = splits
    item = ItemKNN(k=10, shrinkage=0.0).fit(train)
    user = UserKNN(k=10, shrinkage=5.0).fit(train)
    mf = MatrixFactorization(n_factors=4, n_epochs=3, batch_size=64).fit(train)
    # unknown user / movie -> each model's documented fallback text
    assert final_cf.explanation_kind(item.explain_recommendation(999_999, 1)) == "fallback"
    assert final_cf.explanation_kind(user.explain_recommendation(999_999, 1)) == "fallback"
    assert final_cf.explanation_kind(mf.explain_recommendation(999_999, 1)) == "fallback"
    assert final_cf.explanation_kind("Because you rated Movie #3 (rated 5/5).") == "evidence"
    assert final_cf.explanation_kind("Liked (>=4) by 3 of 5 similar neighbours (avg 4.2/5 among top neighbours).") == "evidence"


def test_explanation_sample_has_titles_scores_and_profile_rows(splits, items):
    train, val, _ = splits
    train_val = pd.concat([train, val], ignore_index=True)
    fitted = final_cf.refit_final({n: {**p, "val_rmse": 1.0, "val_mae": 1.0} for n, p in TINY_PARAMS.items()}, train_val)
    models = {n: m for n, (m, _) in fitted.items()}
    sample = final_cf.explanation_sample(models, train_val, items, users=(1, 2), profile={1: 5.0, 2: 4.0, 3: 2.0}, k=3)
    assert set(sample["model"]) == {"user_knn", "item_knn", "matrix_factorization"}
    assert set(sample["user"]) == {"1", "2", "custom_profile"}
    assert sample["title"].str.startswith("Movie ").all()
    assert sample["score"].between(1.0, 5.0).all()
    assert not sample["explanation"].str.contains(r"Movie #\d+").any()  # ids were turned into titles
    stats = final_cf.explanation_stats(models, train_val, items, k=5, n_users=8)
    assert ((stats["evidence_share"] + stats["fallback_share"]).round(6) == 1.0).all()


def test_update_report_replaces_only_the_generated_block(tmp_path):
    path = tmp_path / "report.md"
    path.write_text("# Title\n\nhand written\n", encoding="utf-8")
    block1 = f"{final_cf.REPORT_BEGIN}\nfirst\n{final_cf.REPORT_END}\n"
    final_cf.update_report(path, block1)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Title\n\nhand written") and "first" in text
    final_cf.update_report(path, f"{final_cf.REPORT_BEGIN}\nsecond\n{final_cf.REPORT_END}\n")
    text = path.read_text(encoding="utf-8")
    assert "second" in text and "first" not in text and text.count(final_cf.REPORT_BEGIN) == 1
    assert "hand written" in text


def test_write_best_params_preserves_other_roles_entries(splits, items, run_dirs):
    train, val, test = splits
    results, artifacts = run_dirs
    best = _write_best_params(results, train, val)
    best["truncated_svd"] = {"n_factors": 10, "val_rmse": 1.045}
    best["content_based"] = {"representation": "genre_decade", "bayes_m": 500.0, "prior_weight": 0.5}
    best["hybrid"] = {"cf_backbone": "item_knn", "alpha": 0.2, "norm_method": "minmax"}
    (results / "best_params.json").write_text(json.dumps(best), encoding="utf-8")

    final_cf.run_final_cf(
        train, val, test, items, results_dir=results, artifacts_dir=artifacts, report_path=None,
        skip_tune=True, n_stat_users=10, log=lambda *_: None,
    )
    updated = json.loads((results / "best_params.json").read_text(encoding="utf-8"))
    assert updated["truncated_svd"] == best["truncated_svd"]
    assert updated["content_based"] == best["content_based"]
    assert updated["hybrid"] == best["hybrid"]
