"""Collect the final project results in one file for the assistant.

Usage:  python scripts/build_facts.py      # writes results/facts.json

Every value is read or counted from the split files and the tables in results/. Nothing is typed by
hand. Run it again when one of these tables changes.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data_utils import load_splits  # noqa: E402

METRICS = {"RMSE": "lowest", "MAE": "lowest", "NDCG@10": "highest", "Precision@10": "highest", "Coverage": "highest",
           "Diversity": "highest", "Novelty": "highest", "Personalisation": "highest"}


def split_facts(splits) -> list[dict]:
    total = sum(len(part) for part in splits)
    return [{"name": name, "ratings": len(part), "percent": round(100 * len(part) / total), "users": int(part["user_id"].nunique()),
             "mean_rating": round(float(part["rating"].mean()), 2)} for name, part in zip(("train", "validation", "test"), splits)]


def best_models(table: pd.DataFrame) -> dict:
    """Best model for each metric, the names of all models, and the split they were tested on."""
    best = {}
    for metric, wanted in METRICS.items():
        row = table.loc[table[metric].idxmin() if wanted == "lowest" else table[metric].idxmax()]
        best[metric] = {"model": row["model"], "value": round(float(row[metric]), 4), "better": wanted}
    return {"tested_on": table["split"].iloc[0], "models": table["model"].tolist(), "best": best}


def comparison_facts(table: pd.DataFrame) -> list[dict]:
    """Differences between two models. Significant means that both tests agree."""
    return [{
        "model_a": row.model_a, "model_b": row.model_b, "metric": row.metric,
        "value_a": round(row.mean_a, 4), "value_b": round(row.mean_b, 4), "difference": round(row.diff, 4),
        "interval_95": [round(row.ci_low, 4), round(row.ci_high, 4)],
        "significant": bool(row.significant_bootstrap and row.significant_wilcoxon),
    } for row in table.itertuples()]


def build(results: Path = config.RESULTS, splits=None) -> dict:
    segments = pd.read_csv(results / "cluster_profiles.csv")
    return {
        "splits": split_facts(splits or load_splits()),
        "final_models": best_models(pd.read_csv(results / "model_comparison.csv")),
        "comparisons": comparison_facts(pd.read_csv(results / "significance_tests.csv")),
        "segments": segments[["name", "size", "mean_rating"]].to_dict("records"),
    }


if __name__ == "__main__":
    path = config.RESULTS / "facts.json"
    path.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {path.relative_to(ROOT)}")
