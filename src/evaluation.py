"""Evaluation harness (Role 5 owns this file). Starter metrics only.

TODO (Role 5): ranking metrics at K in config.K_VALUES (Precision, Recall, HitRate,
NDCG, MAP) with relevance = rating >= config.RELEVANCE_THRESHOLD; beyond-accuracy
metrics (coverage, diversity, novelty, personalisation); a tune() helper that logs
every run to results/experiments.csv; paired significance tests.
"""
import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))
