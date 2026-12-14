"""Phase 5 performance, edge-case, and explanation-accuracy tests for Role 2 CF models."""
from __future__ import annotations

import re
import time

import numpy as np

from src.app_helpers import enrich_recommendations
from src.data_utils import chronological_split
from src.item_knn import ItemKNN
from src.matrix_factorization import MatrixFactorization
from src.recommenders import BiasBaseline
from src.user_knn import UserKNN
from src.whatif import run_whatif


def test_recommend_for_profile_latency_and_whatif_under_two_seconds(ratings, items):
    train, _, _ = chronological_split(ratings)
    models = {
        "bias_baseline": BiasBaseline().fit(train),
        "user_knn": UserKNN(k=20, shrinkage=5.0, similarity="centered_cosine").fit(train),
        "item_knn": ItemKNN(k=20, shrinkage=0.0, use_residuals=True).fit(train),
        "matrix_factorization": MatrixFactorization(
            n_factors=16, lr=0.015, reg=0.1, n_epochs=10, batch_size=64, seed=42
        ).fit(train),
    }
    mids = sorted(int(m) for m in train["movie_id"].unique())
    small_profile = {mids[0]: 5.0, mids[1]: 4.0, mids[2]: 2.0}
    large_profile = {m: float((i % 5) + 1) for i, m in enumerate(mids[:25])}

    for name, model in models.items():
        for prof in (small_profile, large_profile):
            t0 = time.perf_counter()
            recs = model.recommend_for_profile(prof, k=10)
            elapsed = time.perf_counter() - t0
            assert elapsed < 2.0, f"{name} recommend_for_profile took {elapsed:.3f}s"
            assert len(recs) == 10
            assert not (set(prof) & set(recs["movie_id"]))
            assert recs["score"].between(1.0, 5.0).all()

        res = run_whatif(model, small_profile, large_profile, items_df=items, k=5)
        assert res.elapsed_seconds < 2.0


def test_cf_models_handle_edge_case_profiles_and_exclude_seen_flag(ratings):
    train, _, _ = chronological_split(ratings)
    models = [
        BiasBaseline().fit(train),
        UserKNN(k=10, shrinkage=5.0).fit(train),
        ItemKNN(k=10, shrinkage=0.0).fit(train),
        MatrixFactorization(n_factors=8, n_epochs=5, batch_size=64, seed=42).fit(train),
    ]
    mids = sorted(int(m) for m in train["movie_id"].unique())
    edge_profiles = [
        {},
        {999_999: 5.0},
        {mids[0]: 5.0},
        {mids[0]: 3.0, mids[1]: 3.0, mids[2]: 3.0},
        {mids[0]: 99.0, mids[1]: -10.0},
    ]
    for model in models:
        for prof in edge_profiles:
            recs = model.recommend_for_profile(prof, k=5)
            assert len(recs) == 5
            assert recs["score"].between(1.0, 5.0).all()
            assert recs["score"].is_monotonic_decreasing
            assert not (set(prof) & set(recs["movie_id"]))

        uid = int(train["user_id"].iloc[0])
        seen = set(train.loc[train["user_id"] == uid, "movie_id"].astype(int))
        recs_excl = model.recommend(uid, k=5, exclude_seen=True)
        recs_incl = model.recommend(uid, k=len(model.movie_ids), exclude_seen=False)
        assert not (set(recs_excl["movie_id"]) & seen)
        assert seen <= set(recs_incl["movie_id"])


def test_explanations_resolve_titles_and_never_cite_disliked_movies(ratings, items):
    train, _, _ = chronological_split(ratings)
    mids = sorted(int(m) for m in train["movie_id"].unique())
    all_disliked = {m: 1.0 for m in mids[:5]}
    mixed_profile = {mids[0]: 5.0, mids[1]: 5.0, mids[2]: 1.0, mids[3]: 2.0, mids[4]: 5.0}

    uknn = UserKNN(k=10, shrinkage=5.0, similarity="centered_cosine").fit(train)
    iknn = ItemKNN(k=10, shrinkage=0.0, use_residuals=True).fit(train)
    mf = MatrixFactorization(n_factors=8, n_epochs=8, batch_size=64, seed=42).fit(train)

    for model in (uknn, iknn, mf):
        for prof in (all_disliked, mixed_profile):
            enriched = enrich_recommendations(model.recommend_for_profile(prof, k=5), items, model.name)
            assert not enriched["explanation"].str.contains(r"Movie #\d+").any()
            assert all(isinstance(t, str) and len(t) > 0 for t in enriched["explanation"])
            if model is not uknn:
                assert not enriched["explanation"].str.contains(r"\(rated [12]/5\)").any()
                if prof is all_disliked:
                    assert enriched["explanation"].str.contains("low").all()

    # Check exact arithmetic of UserKNN neighbour explanation for an existing user
    uid = int(train["user_id"].iloc[0])
    recs_u = uknn.recommend(uid, k=5)
    u_pos = uknn._user_pos[uid]
    sim_u = uknn.sim[u_pos]
    for row in recs_u.itertuples(index=False):
        m = re.match(r"Liked \(>=4\) by (\d+) of (\d+) similar neighbours \(avg (\d+\.\d)/5", row.explanation)
        if m:
            n_liked, n_top, avg_txt = int(m.group(1)), int(m.group(2)), m.group(3)
            col = uknn._movie_pos[int(row.movie_id)]
            w = np.maximum(sim_u, 0.0) * uknn.M[:, col]
            nz = np.flatnonzero(w > 0)
            top_idx = nz[np.argsort(-w[nz])[: min(uknn.k, len(nz))]]
            top_r = uknn.R[top_idx, col]
            assert n_top == len(top_idx)
            assert n_liked == int((top_r >= 4.0).sum())
            assert avg_txt == f"{float(top_r.mean()):.1f}"

    # Check ItemKNN cited movies were actually rated by the profile with positive similarity
    recs_i = iknn.recommend_for_profile(mixed_profile, k=5)
    for row in recs_i.itertuples(index=False):
        cited = re.findall(r"Movie #(\d+) \(rated (\d+)/5\)", row.explanation)
        col = iknn._movie_pos[int(row.movie_id)]
        for mid_s, rating_s in cited:
            cited_mid = int(mid_s)
            assert mixed_profile[cited_mid] == float(rating_s)
            assert float(rating_s) >= 3.0
            assert iknn.sim[col, iknn._movie_pos[cited_mid]] > 0


def test_user_knn_sparse_positive_filter_matches_dense_across_similarities(ratings):
    train, _, _ = chronological_split(ratings)
    mids = sorted(int(m) for m in train["movie_id"].unique())
    prof = {mids[0]: 5.0, mids[1]: 2.0, mids[2]: 4.0}
    for sim_mode in ("centered_cosine", "cosine", "pearson"):
        model = UserKNN(k=5, shrinkage=2.0, similarity=sim_mode, min_overlap=2).fit(train)
        s, mean_u = model._profile_similarity(prof)
        if s is not None:
            pred, has = model._knn_scores(s, mean_u)
            assert pred[has].min() >= 1.0 and pred[has].max() <= 5.0
            # Verify dense reference calculation on movies without weight ties at the k-th cutoff
            w_all = np.maximum(s, 0.0)[:, None] * model.M
            pos = np.flatnonzero(s > 0)
            for col in np.flatnonzero(has):
                w_col = w_all[:, col]
                if len(pos) <= model.k:
                    expected = float(np.clip(mean_u + (w_col[pos] * model.C[pos, col]).sum() / w_col[pos].sum(), 1.0, 5.0))
                    assert np.isclose(pred[col], expected, atol=1e-6)
                else:
                    sorted_idx = np.argsort(-w_col)
                    kth_w = w_col[sorted_idx[model.k - 1]]
                    if kth_w > 0 and (w_col == kth_w).sum() == 1:
                        top_k = sorted_idx[: model.k]
                        expected = float(np.clip(mean_u + (w_col[top_k] * model.C[top_k, col]).sum() / w_col[top_k].sum(), 1.0, 5.0))
                        assert np.isclose(pred[col], expected, atol=1e-6)
