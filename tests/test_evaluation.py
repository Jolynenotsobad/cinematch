"""Fast unit tests for Role 5's evaluation harness (hand-computed & synthetic fixtures)."""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_utils import chronological_split
from src.evaluation import (
    build_prediction_frame,
    catalogue_coverage,
    compare_models_significance,
    evaluate_beyond_accuracy,
    evaluate_item_cold_start,
    evaluate_model,
    evaluate_ranking,
    evaluate_rating,
    evaluate_user_cold_start,
    intra_list_diversity,
    log_experiment,
    mae,
    novelty,
    paired_bootstrap_ci,
    personalisation,
    rmse,
    slice_errors_by_genre,
    slice_errors_by_item_popularity,
    slice_errors_by_rating,
    slice_errors_by_user_activity,
    top_worst_predictions,
    tune,
    wilcoxon_paired_test,
    zero_ndcg_users,
)
from src.ranking_baselines import MostRatedRecommender
from src.recommenders import PopularityRecommender


# ---------------------------------------------------------------------------
# 1. Rating metrics & clipping
# ---------------------------------------------------------------------------

def test_evaluate_rating_clips_predictions_and_computes_coverage():
    # True:  [1, 5, 3, 4]
    # Pred:  [0, 6, 3, nan]  -> clipped valid pairs: true=[1, 5, 3], pred=[1, 5, 3]
    res = evaluate_rating([1.0, 5.0, 3.0, 4.0], [0.0, 6.0, 3.0, np.nan])
    assert res["RMSE"] == pytest.approx(0.0)
    assert res["MAE"] == pytest.approx(0.0)
    assert res["coverage"] == pytest.approx(0.75)
    assert res["n_pairs"] == 4
    assert res["n_predicted"] == 3


def test_evaluate_rating_hand_computed_values():
    # True: [2, 4, 5], Raw pred: [0, 3, 7] -> Clipped pred: [1, 3, 5]
    # Errors: [-1, -1, 0] -> MAE = 2/3, RMSE = sqrt(2/3)
    res = evaluate_rating([2, 4, 5], [0, 3, 7])
    assert res["MAE"] == pytest.approx(2.0 / 3.0)
    assert res["RMSE"] == pytest.approx(math.sqrt(2.0 / 3.0))
    assert res["coverage"] == pytest.approx(1.0)


def test_evaluate_rating_handles_none_empty_and_length_mismatch():
    res_none = evaluate_rating([4.0, 2.0], [None, np.nan])
    assert math.isnan(res_none["RMSE"])
    assert math.isnan(res_none["MAE"])
    assert res_none["coverage"] == 0.0

    res_empty = evaluate_rating([], [])
    assert res_empty["n_pairs"] == 0
    assert res_empty["coverage"] == 0.0

    with pytest.raises(ValueError):
        evaluate_rating([1.0, 2.0], [1.0])


def test_starter_rmse_and_mae_backward_compatible():
    assert rmse([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert mae([1, 3], [2, 5]) == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# 2. Ranking metrics (hand-computed exact checks)
# ---------------------------------------------------------------------------

def test_evaluate_ranking_hand_computed_exact():
    # User 1:
    #   train seen: {99}
    #   relevant in ground truth (rating >= 4): {10, 30}
    #   raw recs: [99, 10, 20, 30] -> unseen recs: [10, 20, 30]
    #   hits@2 = [1, 0], hits@3 = [1, 0, 1]
    #   At K=2:
    #     Precision@2 = 1/2 = 0.5
    #     Recall@2    = 1/2 = 0.5
    #     HitRate@2   = 1.0
    #     DCG@2       = 1/log2(2) = 1.0
    #     IDCG@2      = 1/log2(2) + 1/log2(3)
    #     AP@2        = (1/1) / min(2, 2) = 0.5
    #   At K=3:
    #     Precision@3 = 2/3
    #     Recall@3    = 2/2 = 1.0
    #     HitRate@3   = 1.0
    #     DCG@3       = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
    #     IDCG@3      = 1/log2(2) + 1/log2(3)
    #     AP@3        = (1/1 + 2/3) / min(3, 2) = (5/3) / 2 = 5/6
    #
    # User 2:
    #   relevant: {50}
    #   recs: [11, 12, 13] -> zero hits across all K
    #
    # User 3:
    #   only rating 2.0 (< 4.0) -> no relevant items -> excluded from evaluated users
    gt_df = pd.DataFrame(
        [
            (1, 10, 5.0),
            (1, 20, 3.0),
            (1, 30, 4.0),
            (2, 50, 4.5),
            (3, 60, 2.0),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    recs = {
        1: [99, 10, 20, 30],
        2: [11, 12, 13],
        3: [60, 10, 20],
    }
    train_history = {1: {99}, 2: set(), 3: set()}

    with pytest.warns(UserWarning, match="Seen-item leakage"):
        summary, per_user = evaluate_ranking(
            recs,
            ground_truth=gt_df,
            train_history=train_history,
            ks=[2, 3],
            rel_threshold=4.0,
            return_per_user=True,
        )

    assert summary["n_evaluated_users"] == 2
    assert list(per_user.index) == [1, 2]

    idcg_u1 = 1.0 + 1.0 / math.log2(3.0)
    u1_ndcg2 = 1.0 / idcg_u1
    u1_ndcg3 = 1.5 / idcg_u1

    assert per_user.loc[1, "Precision@2"] == pytest.approx(0.5)
    assert per_user.loc[1, "Recall@2"] == pytest.approx(0.5)
    assert per_user.loc[1, "HitRate@2"] == pytest.approx(1.0)
    assert per_user.loc[1, "NDCG@2"] == pytest.approx(u1_ndcg2)
    assert per_user.loc[1, "MAP@2"] == pytest.approx(0.5)

    assert per_user.loc[1, "Precision@3"] == pytest.approx(2.0 / 3.0)
    assert per_user.loc[1, "Recall@3"] == pytest.approx(1.0)
    assert per_user.loc[1, "HitRate@3"] == pytest.approx(1.0)
    assert per_user.loc[1, "NDCG@3"] == pytest.approx(u1_ndcg3)
    assert per_user.loc[1, "MAP@3"] == pytest.approx(5.0 / 6.0)

    # Averages across User 1 and User 2 (all zeros for User 2)
    assert summary["Precision@2"] == pytest.approx(0.25)
    assert summary["Recall@2"] == pytest.approx(0.25)
    assert summary["HitRate@2"] == pytest.approx(0.5)
    assert summary["NDCG@2"] == pytest.approx(u1_ndcg2 / 2.0)
    assert summary["MAP@2"] == pytest.approx(0.25)
    assert summary["Precision@3"] == pytest.approx(1.0 / 3.0)
    assert summary["Recall@3"] == pytest.approx(0.5)
    assert summary["HitRate@3"] == pytest.approx(0.5)
    assert summary["NDCG@3"] == pytest.approx(u1_ndcg3 / 2.0)
    assert summary["MAP@3"] == pytest.approx(5.0 / 12.0)


def test_evaluate_ranking_deduplicates_and_penalizes_missing_users():
    # User 1 gets duplicated relevant item [1, 1, 2]; must only count once
    # User 2 is missing from recommendations; must score 0 and still be counted
    gt = {1: {1, 2}, 2: {3}}
    recs = {1: [1, 1, 2]}
    res = evaluate_ranking(recs, ground_truth=gt, train_history={}, ks=[2], rel_threshold=4.0)
    assert res["n_evaluated_users"] == 2
    # User 1 after dedup is [1, 2] -> Precision@2 = 1.0, Recall@2 = 1.0, NDCG@2 = 1.0, MAP@2 = 1.0
    # User 2 is missing -> all 0.0 -> mean across 2 users is 0.5
    assert res["Precision@2"] == pytest.approx(0.5)
    assert res["Recall@2"] == pytest.approx(0.5)
    assert res["NDCG@2"] == pytest.approx(0.5)
    assert res["MAP@2"] == pytest.approx(0.5)


def test_evaluate_ranking_warns_only_on_seen_item_leakage():
    gt = {1: {10, 20}}
    train_history = {1: {99}}

    # Clean recommendations (no seen items) must not warn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clean_res = evaluate_ranking({1: [10, 20]}, ground_truth=gt, train_history=train_history, ks=[2])
    assert len(caught) == 0
    assert clean_res["NDCG@2"] == pytest.approx(1.0)

    # Leaked seen item (99) must emit UserWarning and still be filtered out before scoring
    with pytest.warns(UserWarning, match="Seen-item leakage"):
        leaked_res = evaluate_ranking({1: [99, 10, 20]}, ground_truth=gt, train_history=train_history, ks=[2])
    assert leaked_res["NDCG@2"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Beyond-accuracy metrics (hand-computed exact checks)
# ---------------------------------------------------------------------------

def test_catalogue_coverage_exact():
    recs = {1: [1, 2, 3], 2: [2, 3, 4]}
    # Top-2 per user -> {1, 2, 3} out of catalogue {1, 2, 3, 4, 5} -> 3/5 = 0.6
    assert catalogue_coverage(recs, catalogue_items=[1, 2, 3, 4, 5], k=2) == pytest.approx(0.6)
    # Full lists -> {1, 2, 3, 4} -> 4/5 = 0.8
    assert catalogue_coverage(recs, catalogue_items=[1, 2, 3, 4, 5]) == pytest.approx(0.8)


def test_intra_list_diversity_exact():
    # Movie 1: [1, 0], Movie 2: [1, 0] (identical -> cos=1 -> ILD=0)
    # Movie 3: [0, 1] (orthogonal to 1 -> cos=0 -> ILD=1)
    # Movie 4: [1, 1] (cos with 1 is 1/sqrt(2))
    feats = {
        1: [1.0, 0.0],
        2: [1.0, 0.0],
        3: [0.0, 1.0],
        4: [1.0, 1.0],
    }
    assert intra_list_diversity({1: [1, 2]}, feats) == pytest.approx(0.0)
    assert intra_list_diversity({1: [1, 3]}, feats) == pytest.approx(1.0)
    assert intra_list_diversity({1: [1, 4]}, feats) == pytest.approx(1.0 - 1.0 / math.sqrt(2.0))
    # Average across two users: (0.0 + 1.0) / 2 = 0.5
    assert intra_list_diversity({1: [1, 2], 2: [1, 3]}, feats) == pytest.approx(0.5)


def test_novelty_exact():
    # 4 training users:
    #   movie 1 rated by all 4 users -> p=1.0 -> -log2(1.0) = 0.0
    #   movie 2 rated by 2 users     -> p=0.5 -> -log2(0.5) = 1.0
    #   movie 3 rated by 1 user      -> p=0.25 -> -log2(0.25) = 2.0
    train_df = pd.DataFrame(
        [
            (1, 1, 5), (2, 1, 4), (3, 1, 4), (4, 1, 5),
            (1, 2, 4), (2, 2, 3),
            (1, 3, 5),
        ],
        columns=["user_id", "movie_id", "rating"],
    )
    recs = {1: [1, 2], 2: [2, 3]}
    # User 1 mean = (0 + 1)/2 = 0.5; User 2 mean = (1 + 2)/2 = 1.5; Overall = 1.0
    assert novelty(recs, train_df, k=2) == pytest.approx(1.0)


def test_personalisation_exact():
    # Identical top-2 lists -> overlap = 1.0 -> personalisation = 0.0
    assert personalisation({1: [10, 20], 2: [10, 20], 3: [10, 20]}, k=2) == pytest.approx(0.0)
    # Completely disjoint top-2 lists -> overlap = 0.0 -> personalisation = 1.0
    assert personalisation({1: [1, 2], 2: [3, 4], 3: [5, 6]}, k=2) == pytest.approx(1.0)
    # 2 users sharing 1 of 2 items -> overlap = 0.5 -> personalisation = 0.5
    assert personalisation({1: [1, 2], 2: [2, 3]}, k=2) == pytest.approx(0.5)


def test_evaluate_beyond_accuracy_wrapper(ratings, items):
    train, val, _ = chronological_split(ratings)
    model = PopularityRecommender(m=10.0).fit(train)
    recs = {u: model.recommend(u, k=5) for u in val["user_id"].unique()}
    res = evaluate_beyond_accuracy(recs, items["movie_id"], items, train, k=5)
    assert set(res.keys()) == {"Coverage", "Diversity", "Novelty", "Personalisation"}
    assert 0.0 <= res["Coverage"] <= 1.0
    assert 0.0 <= res["Diversity"] <= 1.0
    assert res["Novelty"] >= 0.0
    assert 0.0 <= res["Personalisation"] <= 1.0


# ---------------------------------------------------------------------------
# 4. tune() helper & results/experiments.csv logging
# ---------------------------------------------------------------------------

def test_tune_logs_to_experiments_csv_and_appends_cleanly(ratings, items, tmp_path):
    train, val, _ = chronological_split(ratings)
    exp_csv = tmp_path / "experiments.csv"

    best_params, results_df = tune(
        model_factory=lambda m: PopularityRecommender(m=m),
        param_grid={"m": [5.0, 25.0, 50.0]},
        train=train,
        val=val,
        items=items,
        primary_metric="NDCG@10",
        experiments_path=exp_csv,
        author="Role5",
        seed=config.SEED,
    )

    assert "m" in best_params
    assert best_params["m"] in {5.0, 25.0, 50.0}
    assert len(results_df) == 3
    assert results_df["NDCG@10"].is_monotonic_decreasing

    assert exp_csv.exists()
    logged = pd.read_csv(exp_csv)
    assert len(logged) == 3
    assert set(logged["author"]) == {"Role5"}
    assert set(logged["seed"]) == {42}
    assert set(logged["split"]) == {"val"}
    assert "NDCG@10" in logged.columns and "RMSE" in logged.columns
    parsed_params = [json.loads(p) for p in logged["params"]]
    assert [p["m"] for p in parsed_params] == [5.0, 25.0, 50.0]

    # Appending another run must preserve previous rows cleanly
    log_experiment(
        model_name="most_rated",
        params={},
        metrics={"RMSE": 1.1, "NDCG@10": 0.2},
        experiments_path=exp_csv,
    )
    logged_after = pd.read_csv(exp_csv)
    assert len(logged_after) == 4
    assert logged_after.iloc[-1]["model"] == "most_rated"
    assert logged_after.iloc[-1]["author"] == "Role5"
    assert logged_after.iloc[-1]["seed"] == 42


def test_log_experiment_fixed_csv_schema_with_and_without_notes(tmp_path):
    exp_csv = tmp_path / "schema_experiments.csv"
    metrics = {"RMSE": 1.05, "NDCG@10": 0.25}

    df1 = log_experiment("m1", {"k": 10}, metrics, experiments_path=exp_csv, notes="")
    cols1 = list(df1.columns)
    assert "notes" in cols1

    df2 = log_experiment("m2", {"k": 20}, metrics, experiments_path=exp_csv, notes=None)
    assert list(df2.columns) == cols1

    df3 = log_experiment("m3", {"k": 30}, metrics, experiments_path=exp_csv, notes="added note")
    assert list(df3.columns) == cols1

    reloaded = pd.read_csv(exp_csv, keep_default_na=False)
    assert list(reloaded.columns) == cols1
    assert list(reloaded["notes"]) == ["", "", "added note"]


# ---------------------------------------------------------------------------
# 5. Statistical significance tests
# ---------------------------------------------------------------------------

def test_paired_bootstrap_and_wilcoxon_detect_difference_and_tie():
    idx = list(range(1, 41))
    scores_better = pd.Series(np.linspace(0.5, 0.9, 40), index=idx)
    scores_worse = pd.Series(np.linspace(0.1, 0.5, 40), index=idx)

    boot = paired_bootstrap_ci(scores_better, scores_worse, n_boot=500, seed=config.SEED)
    assert boot["mean_diff"] == pytest.approx(0.4)
    assert boot["ci_low"] > 0.0
    assert boot["significant"] is True
    assert boot["n_users"] == 40
    assert boot["p_value"] >= 1.0 / (500 + 1)
    assert boot["p_value"] > 0.0

    # Constant positive difference -> centered bootstrap diffs are all 0 -> count=0 -> exact floor 1/(n_boot+1)
    const_a = np.ones(20, dtype=float)
    const_b = np.zeros(20, dtype=float)
    boot_floor = paired_bootstrap_ci(const_a, const_b, n_boot=200, seed=config.SEED)
    assert boot_floor["p_value"] == pytest.approx(1.0 / 201.0)

    wilc = wilcoxon_paired_test(scores_better, scores_worse)
    assert wilc["p_value"] < 0.001
    assert wilc["significant"] is True

    # Identical scores should handle zero differences cleanly without crashing
    wilc_tie = wilcoxon_paired_test(scores_better, scores_better)
    assert wilc_tie["p_value"] == 1.0
    assert wilc_tie["n_nonzero"] == 0
    assert wilc_tie["significant"] is False

    df_a = pd.DataFrame({"NDCG@10": scores_better, "Precision@10": scores_better})
    df_b = pd.DataFrame({"NDCG@10": scores_worse, "Precision@10": scores_better})
    comp = compare_models_significance(
        df_a, df_b, model_a_name="A", model_b_name="B", n_boot=500, seed=config.SEED
    )
    assert len(comp) == 2
    row_ndcg = comp.set_index("metric").loc["NDCG@10"]
    row_prec = comp.set_index("metric").loc["Precision@10"]
    assert bool(row_ndcg["significant_bootstrap"]) is True
    assert bool(row_ndcg["significant_wilcoxon"]) is True
    assert bool(row_prec["significant_wilcoxon"]) is False


# ---------------------------------------------------------------------------
# 6. Error analysis & cold-start helpers
# ---------------------------------------------------------------------------

def test_error_slicing_worst_predictions_and_zero_ndcg(ratings, items):
    train, val, _ = chronological_split(ratings)
    model = PopularityRecommender(m=25.0).fit(train)

    metrics, details = evaluate_model(model, train, val, items, return_details=True)
    assert "RMSE" in metrics and "NDCG@10" in metrics

    pred_df = build_prediction_frame(model, val, train_df=train, items_df=items)
    assert {"pred_raw", "pred", "error", "abs_error", "sq_error", "title"}.issubset(pred_df.columns)

    by_rating = slice_errors_by_rating(pred_df)
    assert set(by_rating["true_rating"]).issubset({1, 2, 3, 4, 5})
    assert by_rating["n_pairs"].sum() == len(val)

    by_user_q = slice_errors_by_user_activity(pred_df, train)
    assert not by_user_q.empty
    assert by_user_q["n_pairs"].sum() == len(val)

    by_item_q = slice_errors_by_item_popularity(pred_df, train)
    assert not by_item_q.empty
    assert by_item_q["n_pairs"].sum() == len(val)

    by_genre = slice_errors_by_genre(pred_df, items)
    assert not by_genre.empty
    assert "RMSE" in by_genre.columns

    worst = top_worst_predictions(pred_df, items_df=items, n=10)
    assert len(worst) == min(10, len(val))
    assert worst["abs_error"].is_monotonic_decreasing

    zeros = zero_ndcg_users(details["per_user_ranking"], train, val, k=10)
    expected_zero_count = int((details["per_user_ranking"]["NDCG@10"] == 0.0).sum())
    assert len(zeros) == expected_zero_count


def test_user_and_item_cold_start_helpers(ratings):
    train, val, _ = chronological_split(ratings)
    model = MostRatedRecommender().fit(train)

    with pytest.warns(UserWarning, match="model_factory"):
        user_cs = evaluate_user_cold_start(
            model,
            train,
            val,
            profile_sizes=(0, 1, 3, 5, 10, 20),
            ks=(10,),
        )
    assert list(user_cs["n_ratings"]) == [0, 1, 3, 5, 10, 20]
    assert "NDCG@10" in user_cs.columns
    # A pre-fitted MostRatedRecommender ignores profile ratings; with full train history
    # excluded, its NDCG@10 must stay flat across all n (no artificial rise from later train misses).
    assert np.allclose(user_cs["NDCG@10"].to_numpy(), user_cs["NDCG@10"].iloc[0], atol=1e-12)

    # Passing a model_factory uses k-fold truncation (keeping ~80% of train intact per fold)
    # without emitting a leakage warning.
    seen_train_sizes: list[int] = []

    def _recording_factory(truncated_train):
        seen_train_sizes.append(len(truncated_train))
        return MostRatedRecommender().fit(truncated_train)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        user_cs_factory = evaluate_user_cold_start(
            _recording_factory,
            train,
            val,
            profile_sizes=(0, 5),
            ks=(10,),
            n_folds=5,
        )
    assert not any(issubclass(w.category, UserWarning) for w in caught)
    assert list(user_cs_factory["n_ratings"]) == [0, 5]
    assert "NDCG@10" in user_cs_factory.columns
    # Each fold keeps ~4/5 of users' full training ratings (well over 50% of train)
    assert len(seen_train_sizes) == 10  # 2 profile sizes x 5 folds
    assert min(seen_train_sizes) > 0.6 * len(train)

    # Force a cold item (< 5 training ratings) in a small split to test item cold-start
    item_counts = train.groupby("movie_id").size()
    rare_movie = int(item_counts.idxmin())
    train_sparse = train[train["movie_id"] != rare_movie]
    model_sparse = PopularityRecommender(m=10.0).fit(train_sparse)
    item_cs = evaluate_item_cold_start(model_sparse, train_sparse, val, max_train_ratings=5, k=10)
    assert item_cs["threshold_max_train_ratings"] == 5
    assert "cold_items_rating" in item_cs
    assert "zero_shot_items_rating" in item_cs
    assert "warm_items_rating" in item_cs
    assert "cold_item_exposure@10" in item_cs
    assert "cold_items_ranking" in item_cs
