import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ratings() -> pd.DataFrame:
    """Small synthetic ratings table so CI never needs to download MovieLens."""
    rng = np.random.default_rng(0)
    rows = []
    for user in range(1, 31):
        n = int(rng.integers(20, 35))
        movies = rng.choice(np.arange(1, 41), size=n, replace=False)
        stamps = rng.choice(np.arange(880_000_000, 880_100_000), size=n, replace=False)
        for movie, ts in zip(movies, stamps):
            rows.append((user, int(movie), int(rng.integers(1, 6)), int(ts)))
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


@pytest.fixture
def items() -> pd.DataFrame:
    """Small synthetic movie metadata table matching the 40 movies in `ratings`."""
    from src import config

    rng = np.random.default_rng(1)
    genre_cols = config.GENRES
    rows = []
    for mid in range(1, 41):
        row = {
            "movie_id": mid,
            "title": f"Movie {mid} ({1970 + (mid % 30)})",
            "release_date": pd.Timestamp(year=1970 + (mid % 30), month=1, day=1),
            "release_year": 1970 + (mid % 30),
            "imdb_url": f"https://example.com/movie/{mid}",
        }
        picked = set(rng.choice(genre_cols[1:], size=2, replace=False))
        for g in genre_cols:
            row[g] = 1 if g in picked else 0
        rows.append(row)
    return pd.DataFrame(rows)
