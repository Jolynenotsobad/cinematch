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
