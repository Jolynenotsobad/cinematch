"""Loading, chronological splitting and user-item matrix helpers (Role 1 owns this file)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import config
from .download_data import download_ml100k

AGE_EDGES = [0, 17, 24, 34, 44, 49, 55, 120]
AGE_LABELS = ["Under 18", "18-24", "25-34", "35-44", "45-49", "50-55", "56+"]


def ensure_data() -> Path:
    """Return the ml-100k folder, downloading it first if it is missing."""
    if not (config.ML100K_DIR / "u.data").exists():
        download_ml100k()
    return config.ML100K_DIR


def load_ratings(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Columns: user_id, movie_id, rating, timestamp (Unix seconds)."""
    folder = Path(data_dir) if data_dir else ensure_data()
    return pd.read_csv(
        folder / "u.data", sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )


def load_items(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Movie metadata with 19 binary genre columns and a parsed release_year."""
    folder = Path(data_dir) if data_dir else ensure_data()
    cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + config.GENRES
    items = pd.read_csv(folder / "u.item", sep="|", names=cols, encoding="latin-1")
    items["release_date"] = pd.to_datetime(items["release_date"], format="%d-%b-%Y", errors="coerce")
    items["release_year"] = items["release_date"].dt.year
    return items.drop(columns=["video_release_date"])  # entirely empty column


def load_users(data_dir: str | Path | None = None) -> pd.DataFrame:
    folder = Path(data_dir) if data_dir else ensure_data()
    return pd.read_csv(
        folder / "u.user", sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )


def prepare_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Add rated_at, the rating time as a datetime (UTC)."""
    out = ratings.copy()
    out["rated_at"] = pd.to_datetime(out["timestamp"], unit="s")
    return out


def prepare_items(items: pd.DataFrame) -> pd.DataFrame:
    """Add release_decade and genre_list. The genre flags are kept as they are."""
    out = items.copy()
    out["release_decade"] = (out["release_year"] // 10 * 10).astype("Int64")
    flags = out[config.GENRES].to_numpy().astype(bool)
    out["genre_list"] = [[g for g, on in zip(config.GENRES, row) if on] for row in flags]
    return out


def prepare_users(users: pd.DataFrame) -> pd.DataFrame:
    """Add age_group and is_female, and store occupation as a category."""
    out = users.copy()
    out["age_group"] = pd.cut(out["age"], bins=AGE_EDGES, labels=AGE_LABELS)
    out["is_female"] = (out["gender"] == "F").astype(int)
    out["occupation"] = out["occupation"].astype("category")
    return out


def chronological_split(
    ratings: pd.DataFrame,
    train_frac: float = config.TRAIN_FRAC,
    val_frac: float = config.VAL_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user split: oldest ratings -> train, next -> validation, newest -> test.

    Timestamp ties are broken by movie_id so the split is deterministic.
    Every user keeps at least one validation and one test rating.
    """
    df = ratings.sort_values(["user_id", "timestamp", "movie_id"]).reset_index(drop=True)
    grouped = df.groupby("user_id")
    pos = grouped.cumcount().to_numpy()
    n = grouped["movie_id"].transform("size").to_numpy()

    test_frac = 1.0 - train_frac - val_frac
    n_test = np.maximum(1, np.floor(test_frac * n + 0.5)).astype(int)
    n_val = np.maximum(1, np.floor(val_frac * n + 0.5)).astype(int)
    n_train = n - n_val - n_test
    if (n_train < 1).any():
        raise ValueError("Some users have too few ratings for a 3-way split.")

    train = df[pos < n_train]
    val = df[(pos >= n_train) & (pos < n_train + n_val)]
    test = df[pos >= n_train + n_val]
    return train.copy(), val.copy(), test.copy()


def save_splits(train, val, test, out_dir: Path = config.DATA_SPLITS) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out_dir / "train.parquet", index=False)
    val.to_parquet(out_dir / "val.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)


def load_splits(in_dir: Path = config.DATA_SPLITS):
    return tuple(pd.read_parquet(in_dir / f"{name}.parquet") for name in ("train", "val", "test"))


def build_id_maps(ratings: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    """Map original MovieLens IDs to matrix indices. Build from the FULL ratings so
    train/val/test matrices share the same shape and index."""
    user_to_idx = {u: i for i, u in enumerate(sorted(ratings["user_id"].unique()))}
    movie_to_idx = {m: i for i, m in enumerate(sorted(ratings["movie_id"].unique()))}
    return user_to_idx, movie_to_idx


def build_matrix(df: pd.DataFrame, user_to_idx: dict, movie_to_idx: dict) -> sparse.csr_matrix:
    """Sparse user x movie matrix of ratings (float32); missing ratings are 0."""
    rows = df["user_id"].map(user_to_idx).to_numpy()
    cols = df["movie_id"].map(movie_to_idx).to_numpy()
    values = df["rating"].to_numpy(dtype=np.float32)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(user_to_idx), len(movie_to_idx)))
