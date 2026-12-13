"""Unit tests for Role 3 feature engineering (src/features.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_utils import chronological_split
from src.features import (
    build_item_feature_matrix,
    build_item_features,
    build_user_features,
    compute_genre_idf,
    find_redundant_features,
)


def test_item_features_use_train_only_and_handle_unseen_movies(ratings, items):
    train, val, test = chronological_split(ratings)
    # Add an unseen movie (id=999) with missing release_year
    extra = items.iloc[[0]].copy()
    extra["movie_id"] = 999
    extra["release_year"] = np.nan
    items_ext = pd.concat([items, extra], ignore_index=True)

    feats = build_item_features(train, items_ext, m=25.0)
    assert 999 in feats.index
    assert pd.isna(feats.loc[999, "n_ratings"])
    assert pd.isna(feats.loc[999, "mean_rating"])
    assert feats.loc[999, "bayes_score"] == pytest.approx(float(train["rating"].mean()))
    assert not pd.isna(feats.loc[999, "release_year"])  # median-imputed
    assert feats.loc[999, "decade"] % 10 == 0

    # Mutating val/test ratings must not change train-only item features
    changed = ratings.copy()
    val_test_mask = changed.merge(
        train[["user_id", "movie_id"]], on=["user_id", "movie_id"], how="left", indicator=True
    )["_merge"] == "left_only"
    changed.loc[val_test_mask, "rating"] = 1
    new_train, _, _ = chronological_split(changed)
    pd.testing.assert_frame_equal(
        build_item_features(train, items, m=25.0),
        build_item_features(new_train, items, m=25.0),
    )


def test_user_features_hand_calculation_and_no_leakage(items):
    # Construct a tiny deterministic 1-user train set
    tiny_items = items.iloc[:3].copy()
    for g in config.GENRES:
        tiny_items[g] = 0
    tiny_items.loc[tiny_items.index[0], "Comedy"] = 1
    tiny_items.loc[tiny_items.index[1], "Comedy"] = 1
    tiny_items.loc[tiny_items.index[2], "Drama"] = 1
    mids = tiny_items["movie_id"].tolist()

    train = pd.DataFrame({
        "user_id": [7, 7, 7],
        "movie_id": mids,
        "rating": [5, 3, 1],
        "timestamp": [0, 86_400, 172_800],
    })
    uf = build_user_features(train, tiny_items)
    row = uf.loc[7]
    assert row["n_ratings"] == 3
    assert row["mean_rating"] == pytest.approx(3.0)
    assert row["share_high"] == pytest.approx(1 / 3)
    assert row["time_span_days"] == pytest.approx(2.0)
    assert row["genre_share_Comedy"] == pytest.approx(2 / 3)
    assert row["genre_share_Drama"] == pytest.approx(1 / 3)
    # Comedy mean = 4.0 -> dev = +1.0; Drama mean = 1.0 -> dev = -2.0
    assert row["genre_mean_dev_Comedy"] == pytest.approx(1.0)
    assert row["genre_mean_dev_Drama"] == pytest.approx(-2.0)
    assert row["genre_mean_dev_Action"] == pytest.approx(0.0)
    # Entropy of [2/3, 1/3]
    expected_h = -(2 / 3) * np.log2(2 / 3) - (1 / 3) * np.log2(1 / 3)
    assert row["genre_entropy"] == pytest.approx(expected_h)


def test_genre_idf_gives_rare_genres_higher_weight(items):
    idf = compute_genre_idf(items)
    assert (idf > 0).all()
    counts = items[config.GENRES].sum(axis=0)
    most_common = counts.idxmax()
    rarest = counts.idxmin()
    assert idf[rarest] > idf[most_common]


@pytest.mark.parametrize("rep", ["genre", "genre_decade", "tfidf", "svd"])
def test_item_feature_matrix_representations(items, rep):
    mat, mids, names = build_item_feature_matrix(items, representation=rep, n_svd_components=5)
    assert mat.dtype == np.float32
    assert len(mids) == len(items)
    assert mat.shape == (len(items), len(names))
    assert np.all(np.diff(mids) > 0)
    assert not np.isnan(mat).any()


def test_find_redundant_features_detects_high_corr_and_constant():
    df = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [2.0, 4.0, 6.0, 8.0, 10.0],
        "const": [1.0, 1.0, 1.0, 1.0, 1.0],
    })
    res = find_redundant_features(df, corr_threshold=0.9)
    assert "const" in res["low_variance"]
    assert any(pair[0] == "a" and pair[1] == "b" for pair in res["high_correlation_pairs"])
