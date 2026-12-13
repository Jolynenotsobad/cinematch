"""User and item feature engineering (Role 3 owns this file).

Follows docs/feature_plan.md:
- Any statistic derived from ratings is computed from the training split ONLY.
- Item and user metadata (genres, release year, demographics) are attributes,
  not outcomes.
- Original MovieLens IDs (`movie_id`, `user_id`) are used as the index.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from . import config
from .data_utils import AGE_EDGES, AGE_LABELS

GENRE_COLS: list[str] = list(config.GENRES)


def _slug(genre: str) -> str:
    """Normalise a genre name into a safe column suffix (e.g. "Children's" -> "Childrens")."""
    return genre.replace("'", "").replace("-", "_").replace(" ", "_")


def compute_genre_idf(items: pd.DataFrame, genres: list[str] | None = None) -> pd.Series:
    """Compute IDF = log(N / (1 + df)) for each genre across the item catalogue."""
    cols = GENRE_COLS if genres is None else list(genres)
    n_items = float(len(items))
    df = items[cols].sum(axis=0).astype(float)
    idf = np.log(n_items / (1.0 + df))
    return pd.Series(idf, index=cols, name="idf")


def build_item_features(
    train: pd.DataFrame,
    items: pd.DataFrame,
    m: float = 25.0,
) -> pd.DataFrame:
    """Build item-level features indexed by original `movie_id`.

    Rating-derived columns (`n_ratings`, `log_n_ratings`, `mean_rating`,
    `std_rating`, `share_high`, `bayes_score`) are computed from `train` only.
    Movies with no training ratings receive NaN for rating-derived stats and
    fall back to the global mean for `bayes_score`.
    """
    out = items.set_index("movie_id").sort_index()
    genre_raw = out[GENRE_COLS].astype(np.float32)

    # 1. Multi-hot and TF-IDF genre features
    idf = compute_genre_idf(items, GENRE_COLS)
    genre_tfidf = genre_raw.mul(idf, axis=1).astype(np.float32)

    features = pd.DataFrame(index=out.index)
    for g in GENRE_COLS:
        features[f"genre_{_slug(g)}"] = genre_raw[g].astype(int)
    for g in GENRE_COLS:
        features[f"genre_tfidf_{_slug(g)}"] = genre_tfidf[g]

    features["n_genres"] = genre_raw.sum(axis=1).astype(int)

    # 2. Release year & decade (median-impute the single missing MovieLens release date)
    years = pd.to_numeric(out["release_year"], errors="coerce")
    median_year = float(years.median()) if years.notna().any() else 1995.0
    imputed_years = years.fillna(median_year).round().astype(int)
    features["release_year"] = imputed_years
    features["decade"] = (imputed_years // 10) * 10

    # 3. Train-only rating statistics
    global_mean = float(train["rating"].mean()) if not train.empty else 3.0
    by_movie = train.groupby("movie_id")["rating"]
    stats = pd.DataFrame({
        "n_ratings": by_movie.size().astype(float),
        "mean_rating": by_movie.mean(),
        "std_rating": by_movie.std().fillna(0.0),
        "share_high": (
            (train["rating"] >= config.RELEVANCE_THRESHOLD)
            .groupby(train["movie_id"])
            .mean()
        ),
    })
    stats["log_n_ratings"] = np.log1p(stats["n_ratings"])
    v = stats["n_ratings"]
    stats["bayes_score"] = (v / (v + m)) * stats["mean_rating"] + (m / (v + m)) * global_mean

    features = features.join(
        stats[["n_ratings", "log_n_ratings", "mean_rating", "std_rating", "share_high", "bayes_score"]],
        how="left",
    )
    # Bayesian prior for movies unseen in train (v = 0 -> WR = global_mean)
    features["bayes_score"] = features["bayes_score"].fillna(global_mean)
    return features


def build_user_features(
    train: pd.DataFrame,
    items: pd.DataFrame,
    users: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build user-level features indexed by original `user_id` from `train` only.

    Includes activity, rating distribution, 19 genre exposure shares,
    19 genre preference deviations, Shannon genre entropy, and time span.
    If `users` is supplied, post-hoc demographic columns (`age_bin`, `gender`,
    `occupation`) are appended for interpretation/error analysis only.

    Note: ``src/clustering.py`` keeps its own ``build_user_features`` helper with
    Role 4's clustering-specific column names (``log_count``, ``rating_std``,
    18 bare genre names); this function implements the full schema from
    ``docs/feature_plan.md`` without breaking Role 4's clustering pipeline.
    """
    by_user = train.groupby("user_id")
    n_ratings = by_user.size()
    mean_rating = by_user["rating"].mean()
    std_rating = by_user["rating"].std().fillna(0.0)
    share_high = (
        (train["rating"] >= config.RELEVANCE_THRESHOLD)
        .groupby(train["user_id"])
        .mean()
    )
    span_days = (by_user["timestamp"].max() - by_user["timestamp"].min()) / 86_400.0
    ratings_per_day = n_ratings / np.maximum(span_days, 1.0)

    base = pd.DataFrame({
        "n_ratings": n_ratings.astype(int),
        "log_n_ratings": np.log1p(n_ratings),
        "mean_rating": mean_rating,
        "std_rating": std_rating,
        "share_high": share_high,
        "time_span_days": span_days,
        "ratings_per_day": ratings_per_day,
    }).sort_index()

    # Genre exposure shares and rating deviations (mean rating in genre - user mean)
    merged = train[["user_id", "movie_id", "rating"]].merge(
        items[["movie_id"] + GENRE_COLS],
        on="movie_id",
        how="left",
    )
    merged[GENRE_COLS] = merged[GENRE_COLS].fillna(0.0)
    merged["dev"] = merged["rating"] - merged["user_id"].map(mean_rating)

    genre_counts = merged.groupby("user_id")[GENRE_COLS].sum().reindex(base.index).fillna(0.0)
    genre_shares = genre_counts.div(base["n_ratings"], axis=0)

    # Weighted sum of (rating - user_mean) inside each genre divided by count in that genre
    dev_weighted = merged[GENRE_COLS].mul(merged["dev"], axis=0)
    dev_weighted["user_id"] = merged["user_id"].to_numpy()
    genre_dev_sum = dev_weighted.groupby("user_id")[GENRE_COLS].sum().reindex(base.index).fillna(0.0)
    genre_mean_dev = pd.DataFrame(
        np.divide(
            genre_dev_sum.to_numpy(dtype=float),
            genre_counts.to_numpy(dtype=float),
            out=np.zeros_like(genre_dev_sum.to_numpy(dtype=float)),
            where=genre_counts.to_numpy(dtype=float) > 0,
        ),
        index=base.index,
        columns=GENRE_COLS,
    )

    # Shannon entropy (base 2) of normalised genre shares
    share_arr = genre_shares.to_numpy(dtype=float)
    row_sums = share_arr.sum(axis=1, keepdims=True)
    probs = np.divide(share_arr, row_sums, out=np.zeros_like(share_arr), where=row_sums > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probs > 0, -probs * np.log2(probs), 0.0)
    entropy = pd.Series(terms.sum(axis=1), index=base.index, name="genre_entropy")

    share_renamed = genre_shares.rename(columns={g: f"genre_share_{_slug(g)}" for g in GENRE_COLS})
    dev_renamed = genre_mean_dev.rename(columns={g: f"genre_mean_dev_{_slug(g)}" for g in GENRE_COLS})

    result = pd.concat([base, share_renamed, dev_renamed, entropy], axis=1)

    if users is not None:
        demo = users.set_index("user_id").reindex(result.index)[["age", "gender", "occupation"]].copy()
        demo["age_bin"] = pd.cut(demo["age"], bins=AGE_EDGES, labels=AGE_LABELS)
        result = pd.concat([result, demo[["age_bin", "gender", "occupation"]]], axis=1)

    return result


def build_item_feature_matrix(
    items: pd.DataFrame,
    representation: str = "tfidf",
    n_svd_components: int = 10,
    seed: int = config.SEED,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build an item feature matrix for the content-based model.

    Supported representations (docs/feature_plan.md, Section 5):
    - ``"genre"``        : Set A — raw 19-genre multi-hot flags
    - ``"genre_decade"`` : Set B — raw 19 genres + one-hot release decade
    - ``"tfidf"``        : Set C — TF-IDF weighted 19 genres
    - ``"svd"``          : Set D — TF-IDF genres reduced with TruncatedSVD

    Returns ``(matrix_float32, movie_ids, feature_names)`` sorted by ``movie_id``.
    """
    valid = ("genre", "genre_decade", "tfidf", "svd")
    if representation not in valid:
        raise ValueError(f"representation must be one of {valid}, got {representation!r}")

    ordered = items.drop_duplicates(subset=["movie_id"]).sort_values("movie_id")
    movie_ids = ordered["movie_id"].to_numpy(dtype=np.int64)
    raw_genres = ordered[GENRE_COLS].to_numpy(dtype=np.float32)

    if representation == "genre":
        return raw_genres, movie_ids, list(GENRE_COLS)

    if representation == "genre_decade":
        years = pd.to_numeric(ordered["release_year"], errors="coerce")
        median_year = float(years.median()) if years.notna().any() else 1995.0
        decades = ((years.fillna(median_year).round().astype(int)) // 10) * 10
        dec_dummies = pd.get_dummies(decades, prefix="decade", dtype=np.float32)
        mat = np.hstack([raw_genres, dec_dummies.to_numpy(dtype=np.float32)])
        names = list(GENRE_COLS) + list(dec_dummies.columns)
        return mat.astype(np.float32), movie_ids, names

    idf = compute_genre_idf(ordered, GENRE_COLS).to_numpy(dtype=np.float32)
    tfidf = (raw_genres * idf[None, :]).astype(np.float32)

    if representation == "tfidf":
        return tfidf, movie_ids, [f"tfidf_{g}" for g in GENRE_COLS]

    # representation == "svd"
    max_comp = min(n_svd_components, tfidf.shape[1] - 1, max(1, tfidf.shape[0] - 1))
    svd = TruncatedSVD(n_components=max_comp, random_state=seed)
    reduced = svd.fit_transform(tfidf).astype(np.float32)
    names = [f"svd_{i}" for i in range(max_comp)]
    return reduced, movie_ids, names


def find_redundant_features(
    features: pd.DataFrame,
    corr_threshold: float = 0.9,
    var_threshold: float = 1e-6,
) -> dict[str, list]:
    """Identify near-zero-variance columns and pairs with |correlation| > threshold."""
    num = features.select_dtypes(include=[np.number])
    low_var = [c for c in num.columns if float(num[c].var(ddof=0)) <= var_threshold]
    corr = num.drop(columns=low_var, errors="ignore").corr().abs()
    high_pairs: list[tuple[str, str, float]] = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if np.isfinite(val) and val > corr_threshold:
                high_pairs.append((cols[i], cols[j], round(val, 4)))
    high_pairs.sort(key=lambda t: t[2], reverse=True)
    return {"low_variance": low_var, "high_correlation_pairs": high_pairs}
