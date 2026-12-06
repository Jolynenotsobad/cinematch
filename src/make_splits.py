"""Create the shared train/val/test files once.

Usage:  python -m src.make_splits
"""
from . import config
from .data_utils import chronological_split, ensure_data, load_ratings, save_splits


def main() -> None:
    ensure_data()
    ratings = load_ratings()
    train, val, test = chronological_split(ratings)

    keys = lambda d: set(zip(d["user_id"], d["movie_id"]))  # noqa: E731
    assert not (keys(train) & keys(val)) and not (keys(train) & keys(test)) and not (keys(val) & keys(test)), \
        "Leakage: a (user, movie) pair appears in more than one split"

    save_splits(train, val, test)
    print(f"train={len(train):,}  val={len(val):,}  test={len(test):,}  -> {config.DATA_SPLITS}")


if __name__ == "__main__":
    main()
