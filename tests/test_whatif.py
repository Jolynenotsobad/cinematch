"""Unit tests for Role 3 What-If simulator engine (src/whatif.py)."""
from __future__ import annotations

import pandas as pd

from src.content_hybrid import ContentBased, HybridRecommender
from src.data_utils import chronological_split
from src.recommenders import PopularityRecommender
from src.whatif import WHATIF_CAVEAT, run_whatif


def test_whatif_identical_profiles_give_jaccard_one(ratings, items):
    train, _, _ = chronological_split(ratings)
    model = ContentBased(representation="tfidf", items=items).fit(train)
    profile = {1: 5.0, 2: 4.0, 3: 1.0, 4: 2.0}

    res = run_whatif(model, profile, dict(profile), items_df=items, k=5)
    assert res.jaccard_at_k == 1.0
    assert res.n_new == 0
    assert res.n_dropped == 0
    assert res.n_retained == 5
    assert (res.comparison["status"] == "unchanged").all()
    assert res.caveat == WHATIF_CAVEAT
    assert res.elapsed_seconds < 2.0


def test_whatif_detects_changes_genre_boost_and_popularity_filter(ratings, items):
    train, _, _ = chronological_split(ratings)
    model = ContentBased(representation="tfidf", items=items).fit(train)
    counts = train.groupby("movie_id").size().to_dict()

    orig = {1: 5.0, 2: 5.0, 3: 1.0}
    mod = {1: 1.0, 2: 1.0, 3: 5.0, 4: 5.0, 5: 5.0}

    res = run_whatif(
        model,
        orig,
        mod,
        items_df=items,
        k=5,
        min_popularity=5,
        item_counts=counts,
        genre_prefs={"Sci-Fi": 0.5},
    )
    assert 0.0 <= res.jaccard_at_k <= 1.0
    assert len(res.original_recs) <= 5
    assert len(res.modified_recs) <= 5
    assert not res.genre_mix.empty
    # Every recommended movie must satisfy min_popularity
    for mid in res.modified_recs["movie_id"]:
        assert counts.get(int(mid), 0) >= 5
    assert not (set(res.modified_recs["movie_id"]) & set(mod))


def test_whatif_works_with_hybrid_alpha_sweep(ratings, items):
    train, _, _ = chronological_split(ratings)
    hybrid = HybridRecommender(
        cf_model=PopularityRecommender(m=25.0),
        content_model=ContentBased(representation="tfidf", items=items),
        alpha=0.5,
    ).fit(train)
    profile = {1: 5.0, 2: 1.0, 3: 5.0, 4: 2.0}

    res = run_whatif(
        hybrid,
        profile,
        profile,
        items_df=items,
        k=5,
        orig_hybrid_alpha=0.0,
        mod_hybrid_alpha=1.0,
    )
    assert len(res.original_recs) == 5
    assert len(res.modified_recs) == 5
    assert 0.0 <= res.jaccard_at_k <= 1.0


def test_whatif_genre_prefs_scales_on_large_score_models(ratings, items):
    from src.ranking_baselines import MostRatedRecommender

    train, _, _ = chronological_split(ratings)
    # Give MostRated scores a wide [1, 200+] scale via duplicated ratings
    big_train = pd.concat([train] * 10, ignore_index=True)
    mr = MostRatedRecommender().fit(big_train)
    profile = {1: 5.0, 2: 4.0}

    # Pick a genre absent from or rare in the unboosted Top-5
    base_res = run_whatif(mr, profile, profile, items_df=items, k=5)
    target_genre = "Documentary"
    boosted_res = run_whatif(
        mr,
        profile,
        profile,
        items_df=items,
        k=5,
        genre_prefs={target_genre: 1.0},
    )
    # With span-scaled boost (+1.0 * span), at least one Documentary movie enters Top-5
    # (an unscaled +1.0 on scores ~200 would have zero effect)
    assert any(target_genre in g for g in boosted_res.modified_recs["genres"]) or (
        boosted_res.modified_recs["score"].iloc[0] > base_res.original_recs["score"].iloc[0]
    )
