"""Unit tests for Role 2 rating baselines (GlobalMean, UserMean, ItemMean, BiasBaseline)."""
import pandas as pd
import pytest

from src.data_utils import chronological_split
from src.evaluation import rmse
from src.recommenders import BiasBaseline, GlobalMean, ItemMean, UserMean


def test_baselines_predict_in_range_and_exclude_seen(ratings):
    train, _, _ = chronological_split(ratings)
    for cls in (GlobalMean, UserMean, ItemMean, BiasBaseline):
        model = cls().fit(train)
        assert hasattr(model, "seen_")
        recs = model.recommend(user_id=1, k=5, exclude_seen=True)
        seen = set(train.loc[train.user_id == 1, "movie_id"])
        assert list(recs.columns) == ["movie_id", "score"]
        assert len(recs) == 5
        assert not (set(recs["movie_id"]) & seen)
        assert recs["score"].between(1.0, 5.0).all()
        assert recs["score"].is_monotonic_decreasing
        assert 1.0 <= model.predict(1, 999_999) <= 5.0
        assert 1.0 <= model.predict(999_999, 999_999) <= 5.0


def test_user_mean_profile_clips_out_of_range_ratings(ratings):
    train, _, _ = chronological_split(ratings)
    for cls in (GlobalMean, UserMean, ItemMean, BiasBaseline):
        model = cls().fit(train)
        recs = model.recommend_for_profile({1: 99.0, 2: -10.0}, k=5)
        assert not ({1, 2} & set(recs["movie_id"]))
        assert recs["score"].between(1.0, 5.0).all()


def test_bias_baseline_beats_global_mean_on_synthetic_bias():
    rows = []
    # User 1 generous (+1), User 2 harsh (-1); Movie 1 good (+1), Movie 2 bad (-1)
    for u, u_off in [(1, 1.0), (2, -1.0), (3, 0.0)]:
        for m, m_off in [(1, 1.0), (2, -1.0), (3, 0.0), (4, 0.5), (5, -0.5)]:
            r = max(1, min(5, round(3.0 + u_off + m_off)))
            rows.append((u, m, r, 1000 + m))
    df = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    gm = GlobalMean().fit(df)
    bb = BiasBaseline(lam_item=1.0, lam_user=1.0, n_iter=15).fit(df)
    y_true = df["rating"].to_numpy(dtype=float)
    gm_rmse = rmse(y_true, [gm.predict(u, m) for u, m in zip(df.user_id, df.movie_id)])
    bb_rmse = rmse(y_true, [bb.predict(u, m) for u, m in zip(df.user_id, df.movie_id)])
    assert bb_rmse < gm_rmse
    assert bb.predict(1, 1) > bb.predict(2, 2)
    assert pytest.approx(bb.predict(1, 1), abs=1e-6) == bb.predict(1, 1)
