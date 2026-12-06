"""Project-wide constants. Change them only by team agreement (see playbook, section 10)."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_SPLITS = ROOT / "data" / "splits"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
ML100K_DIR = DATA_RAW / "ml-100k"
ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# Per-user chronological split: 70% train / 10% validation / 20% test.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10

# Ranking evaluation
RELEVANCE_THRESHOLD = 4        # a test rating >= 4 counts as "relevant"
K_VALUES = (5, 10, 20)
HEADLINE_K = 10

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
