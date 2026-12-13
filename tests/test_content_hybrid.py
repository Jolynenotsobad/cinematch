"""Unit tests for ContentBased, MMR diversity re-ranking, and HybridRecommender (Role 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.content_hybrid import (
    ContentBased,
    HybridRecommender,
    intra_list_diversity,
    mmr_rerank,
)
from src.data_utils import chronological_split
from src.recommenders import PopularityRecommender


@pytest.fixture
def structured_items() -> pd.DataFrame:
    """30 movies: 1..15 are Action/Sci-Fi, 16..30 are Drama/Romance."""
    rows = []
    for mid in range(1, 31):
        row = {
            "movie_id": mid,
            "title": f"Movie {mid} (1995)",
            "release_date": pd.Timestamp("1995-01-01"),
            "release_year": 1995 if mid <= 15 else 1985,
            "imdb_url": f"https://example.com/{mid}",
        }
        for g in config.GENRES:
            row[g] = 0
        if mid <= 15:
            row["Action"] = 1
            row["Sci-Fi"] = 1
        else:
            row["Drama"] = 1
            row["Romance"] = 1
        rows.append(row)
    return pd.DataFrame(rows)


def test_content_based_matches_liked_genre_and_excludes_seen(ratings, structured_items):
    # Restrict ratings to movie IDs 1..30
    sub = ratings[ratings["movie_id"] <= 30].copy()
    train, _, _ = chronological_split(sub)
    model = ContentBased(representation="tfidf", items=structured_items).fit(train)

    # Profile loves Action/Sci-Fi (1,2,3) and dislikes Drama/Romance (16,17)
    profile = {1: 5.0, 2: 5.0, 3: 4.0, 16: 1.0, 17: 1.0}
    recs = model.recommend_for_profile(profile, k=5)
    assert list(recs.columns) == ["movie_id", "score"]
    assert len(recs) == 5
    assert not (set(recs["movie_id"]) & set(profile))
    assert (recs["movie_id"] <= 15).all()


def test_content_based_zero_profile_falls_back_to_popularity(ratings, items):
    train, _, _ = chronological_split(ratings)
    model = ContentBased(representation="tfidf", items=items).fit(train)

    # Constant ratings -> zero mean-centered profile -> deterministic popularity fallback
    recs_const = model.recommend_for_profile({1: 4.0, 2: 4.0, 3: 4.0}, k=5)
    recs_empty = model.recommend_for_profile({}, k=5)
    assert len(recs_const) == 5
    assert len(recs_empty) == 5
    assert not ({1, 2, 3} & set(recs_const["movie_id"]))


def test_content_based_predict_in_range_and_deterministic(ratings, items):
    train, _, _ = chronological_split(ratings)
    m1 = ContentBased(representation="tfidf", items=items).fit(train)
    m2 = ContentBased(representation="tfidf", items=items).fit(train)

    for u, i in [(1, 1), (1, 999), (999, 1), (999, 999)]:
        assert 1.0 <= m1.predict(u, i) <= 5.0

    pd.testing.assert_frame_equal(m1.recommend(1, k=10), m2.recommend(1, k=10))


def test_mmr_rerank_increases_diversity_when_lambda_decreases(ratings, structured_items):
    sub = ratings[ratings["movie_id"] <= 30].copy()
    train, _, _ = chronological_split(sub)
    model = ContentBased(representation="genre", items=structured_items).fit(train)

    # Candidate pool with top 15 Action/Sci-Fi and bottom 15 Drama/Romance
    cands = model.recommend_for_profile({1: 5.0, 16: 1.0}, k=28)
    pure_rel = mmr_rerank(cands, model.genre_norm_, model._movie_pos, k=6, lam=1.0)
    diverse = mmr_rerank(cands, model.genre_norm_, model._movie_pos, k=6, lam=0.2)

    div_pure = intra_list_diversity(pure_rel["movie_id"].tolist(), model.genre_norm_, model._movie_pos)
    div_mmr = intra_list_diversity(diverse["movie_id"].tolist(), model.genre_norm_, model._movie_pos)
    assert div_mmr > div_pure
    assert pure_rel["movie_id"].tolist() == cands["movie_id"].head(6).tolist()


def test_hybrid_weighted_and_switching_follow_interface(ratings, items):
    train, _, _ = chronological_split(ratings)
    cf = PopularityRecommender(m=25.0)
    cb = ContentBased(representation="tfidf", items=items)

    hybrid = HybridRecommender(cf_model=cf, content_model=cb, alpha=0.6, norm_method="minmax").fit(train)
    recs = hybrid.recommend(1, k=5)
    assert list(recs.columns) == ["movie_id", "score"]
    assert len(recs) == 5
    seen = set(train.loc[train["user_id"] == 1, "movie_id"])
    assert not (set(recs["movie_id"]) & seen)
    assert 1.0 <= hybrid.predict(1, 1) <= 5.0

    # Switching hybrid uses content model when profile has < threshold ratings
    switching = HybridRecommender(
        cf_model=PopularityRecommender(m=25.0),
        content_model=ContentBased(representation="tfidf", items=items),
        alpha=1.0,
        switching_threshold=10,
    ).fit(train)
    short_profile = {1: 5.0, 2: 1.0, 3: 5.0}
    sw_recs = switching.recommend_for_profile(short_profile, k=5)
    cb_recs = switching.content_model.recommend_for_profile(short_profile, k=5)
    pd.testing.assert_frame_equal(sw_recs, cb_recs)


def test_content_based_artifact_verifies_in_app_registry(ratings, items, tmp_path):
    from src.app_helpers import load_model_registry, save_model_artifact

    train, val, _ = chronological_split(ratings)
    model = ContentBased(representation="genre_decade", prior_weight=0.5, items=items).fit(train)
    save_model_artifact(model, tmp_path / "content_based.joblib", fit_df=train, fit_split="train")

    registry = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path, strict_metadata=True)
    entry = registry["content_based"]
    assert entry["status"] == "loaded"
    assert entry["model"] is not None
    recs = entry["model"].recommend(1, k=5)
    assert len(recs) == 5


def test_hybrid_default_scores_full_catalog_without_pool_truncation(ratings, items):
    train, _, _ = chronological_split(ratings)
    hybrid = HybridRecommender(
        cf_model=PopularityRecommender(m=25.0),
        content_model=ContentBased(representation="tfidf", items=items),
        alpha=0.5,
    ).fit(train)
    assert hybrid.candidate_pool is None
    assert hybrid._pool_size(10) == len(hybrid.content_model.movie_ids_)


def test_hybrid_fast_vector_path_and_registry_roundtrip(ratings, items, tmp_path):
    from src.app_helpers import load_model_registry, save_model_artifact
    from src.item_knn import ItemKNN

    train, val, _ = chronological_split(ratings)
    cf = ItemKNN(k=10, shrinkage=0.0, use_residuals=True).fit(train)
    cb = ContentBased(representation="genre_decade", prior_weight=0.5, items=items).fit(train)
    hyb = HybridRecommender.from_fitted(cf, cb, train, alpha=0.2, norm_method="minmax", switching_threshold=10)

    assert hyb._fast_cf_ is True
    recs_user = hyb.recommend(1, k=5)
    assert list(recs_user.columns) == ["movie_id", "score"] and len(recs_user) == 5
    recs_prof = hyb.recommend_for_profile({1: 5.0, 2: 4.0, 3: 2.0}, k=5)
    assert len(recs_prof) == 5 and not ({1, 2, 3} & set(recs_prof["movie_id"]))

    save_model_artifact(hyb, tmp_path / "hybrid.joblib", fit_df=train, fit_split="train")
    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path, strict_metadata=True)
    assert reg["hybrid"]["status"] == "loaded"
    assert reg["hybrid"]["model"].recommend(1, k=5).equals(recs_user)


def test_hybrid_blend_vectors_matches_blend_tables_including_unseen_items(ratings, items):
    from src.item_knn import ItemKNN

    train, _, _ = chronological_split(ratings)
    # Add an extra movie present in `items` but unseen in `train`
    extra = items.iloc[[0]].copy()
    extra["movie_id"] = 999
    items_ext = pd.concat([items, extra], ignore_index=True)

    cf = ItemKNN(k=10, shrinkage=0.0, use_residuals=True).fit(train)
    cb = ContentBased(representation="genre_decade", prior_weight=0.5, items=items_ext).fit(train)

    for norm in ("minmax", "zscore"):
        fast_hyb = HybridRecommender.from_fitted(
            cf, cb, train, alpha=0.3, norm_method=norm, switching_threshold=None, candidate_pool=None
        )
        table_hyb = HybridRecommender.from_fitted(
            cf, cb, train, alpha=0.3, norm_method=norm, switching_threshold=None, candidate_pool=len(cb.movie_ids_)
        )
        # Existing user parity
        pd.testing.assert_frame_equal(
            fast_hyb.recommend(1, k=10),
            table_hyb.recommend(1, k=10),
            rtol=1e-6,
            atol=1e-6,
        )
        # Profile parity (exercising _score_profile + _blend_vectors directly)
        long_profile = {m: float(5 - (i % 4)) for i, m in enumerate(range(1, 13))}
        pd.testing.assert_frame_equal(
            fast_hyb.recommend_for_profile(long_profile, k=10),
            table_hyb.recommend_for_profile(long_profile, k=10),
            rtol=1e-6,
            atol=1e-6,
        )
        # Also verify switching_threshold=10 hits _blend_vectors when len(profile) >= 10
        sw_hyb = HybridRecommender.from_fitted(
            cf, cb, train, alpha=0.3, norm_method=norm, switching_threshold=10, candidate_pool=None
        )
        pd.testing.assert_frame_equal(
            sw_hyb.recommend_for_profile(long_profile, k=10),
            table_hyb.recommend_for_profile(long_profile, k=10),
            rtol=1e-6,
            atol=1e-6,
        )
