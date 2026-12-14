"""Compare the assistant's answers with values computed directly from the data.

Usage:  python scripts/verify_assistant.py      # writes docs/assistant_verification.md

The expected values do not use src/assistant.py, so an error in a tool is not repeated here.
With GEMINI_API_KEY set, the answers come from Gemini; without it, from the keyword fallback.
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assistant import AssistantTools  # noqa: E402
from src.data_utils import ensure_data, load_splits  # noqa: E402
from src.llm_client import api_settings, ask_assistant  # noqa: E402


def raw_values() -> dict:
    folder = ensure_data()
    ratings = [tuple(map(int, line.split("\t"))) for line in (folder / "u.data").read_text().splitlines()]
    movies = [line.split("|") for line in (folder / "u.item").read_text(encoding="latin-1").splitlines()]
    genres = [line.split("|")[0] for line in (folder / "u.genre").read_text().splitlines() if line.strip()]
    stars: dict[int, list[int]] = {}
    for _, movie, rating, _ in ratings:
        stars.setdefault(movie, []).append(rating)
    title = {int(m[0]): m[1] for m in movies}
    users = len({r[0] for r in ratings})
    per_genre = {g: [int(m[0]) for m in movies if m[5 + i] == "1"] for i, g in enumerate(genres) if g != "unknown"}

    def average(ids):
        values = [r for i in ids for r in stars.get(i, [])]
        return sum(values) / len(values)

    common = max(per_genre, key=lambda g: len(per_genre[g]))
    loved = max(per_genre, key=lambda g: average(per_genre[g]))
    best = max((i for i in stars if len(stars[i]) >= 50 and i in per_genre["Comedy"]), key=lambda i: average([i]))
    godfather = next(i for i, t in title.items() if t == "Godfather, The (1972)")
    toy_story = next(i for i, t in title.items() if t == "Toy Story (1995)")
    pair = sorted([("Godfather", average([godfather])), ("Toy Story", average([toy_story]))], key=lambda p: -p[1])
    return {
        "drama_comedy": ["Drama", str(len(per_genre["Drama"])), "Comedy", str(len(per_genre["Comedy"]))],
        "two_movies": [pair[0][0], f"{pair[0][1]:.2f}", pair[1][0], f"{pair[1][1]:.2f}"],
        "users": [f"{users:,}"],
        "sparsity": [f"{100 * (1 - len(ratings) / (users * len(stars))):.1f}"],
        "common": [common, f"{len(per_genre[common]):,}"],
        "loved": [loved, f"{average(per_genre[loved]):.2f}"],
        "comedy": [title[best], f"{average([best]):.2f}"],
        "godfather": [f"{average([godfather]):.2f}", str(len(stars[godfather]))],
    }


def model_values() -> dict:
    """Best models, the tested difference and the test set size, read from the source files."""
    def rows(name):
        with open(ROOT / "results" / name, encoding="utf-8") as file:
            return list(csv.DictReader(file))

    scores = {row["model"]: row for row in rows("model_comparison.csv")}
    ranking = max(scores, key=lambda m: float(scores[m]["NDCG@10"]))
    rating = min(scores, key=lambda m: float(scores[m]["RMSE"]))
    test = next(r for r in rows("significance_tests.csv") if r["metric"] == "NDCG@10" and {r["model_a"].split()[0], r["model_b"].split()[0]} == {"Hybrid", "Most-Rated"})
    significant = test["significant_bootstrap"] == test["significant_wilcoxon"] == "True"
    return {
        "ndcg": [ranking, f"{float(scores[ranking]['NDCG@10']):.4f}".rstrip("0")],
        "rmse": [rating, f"{float(scores[rating]['RMSE']):.4f}".rstrip("0")],
        "difference": [f"{float(test['mean_a']):.4f}", f"{float(test['mean_b']):.4f}", "is statistically significant" if significant else "not statistically significant"],
        "test": [f"{len(load_splits()[2]):,}"],
    }


def segment_values() -> dict:
    """Largest and highest rating segment, from the cluster of every user and the train ratings."""
    with open(ROOT / "results" / "user_clusters.csv", encoding="utf-8") as file:
        members: dict[str, list[int]] = {}
        for row in csv.DictReader(file):
            members.setdefault(row["cluster_name"], []).append(int(row["user_id"]))
    user_mean = load_splits()[0].groupby("user_id")["rating"].mean()
    largest = max(members, key=lambda name: len(members[name]))
    mean = {name: float(user_mean.loc[ids].mean()) for name, ids in members.items()}
    highest = max(mean, key=mean.get)
    return {
        "largest": [largest, str(len(members[largest]))],
        "highest": [highest, f"{mean[highest]:.2f}".rstrip("0")],  # 3.70 is written as 3.7
    }


def in_order(text: str, expected: list[str]) -> bool:
    """Every expected value appears, in the given order, so swapped values do not pass."""
    position, text = 0, text.lower().replace(",", "")
    for value in expected:
        value = value.lower().replace(",", "")
        found = text.find(value, position)
        if found < 0:
            return False
        position = found + len(value)
    return True


def matches(text: str, expected: list[str], *any_order) -> bool:
    """Order matters when two things are compared, not for two facts about one movie."""
    return all(in_order(text, [value]) for value in expected) if any_order else in_order(text, expected)


def main() -> None:
    raw = raw_values()
    refusal, pending = ["don't have that information"], ["not available yet"]
    cases = [
        ("How many users are in the dataset?", raw["users"]),
        ("How sparse is the matrix?", raw["sparsity"]),
        ("What is the most common genre?", raw["common"]),
        ("Which genre has the highest average rating?", raw["loved"]),
        ("What is the best comedy movie?", raw["comedy"]),
        ("Tell me about The Godfather", raw["godfather"], "any order"),
        ("Who directed Toy Story?", refusal),
        ("How many users are from Egypt?", refusal),
    ]
    key, model = api_settings()
    if key:  # comparisons need several tool calls, which only Gemini can make
        cases += [
            ("Compare the number of movies in Drama and Comedy. Start with Drama.", raw["drama_comedy"]),
            ("Which is rated higher, The Godfather or Toy Story? Name the higher one first, with both averages.", raw["two_movies"]),
        ]
    tools = AssistantTools.load()
    if tools.model_metrics()["available"]:
        models = model_values()
        cases += [
            ("Which model has the best NDCG@10?", models["ndcg"]),
            ("Which model has the best RMSE?", models["rmse"]),
            ("Is the hybrid model significantly better than the most rated baseline?", models["difference"]),
            ("How many ratings are in the test set?", models["test"]),
        ]
    else:
        cases.append(("Which model has the best NDCG@10?", pending))
    if tools.cluster_profile()["available"]:
        segments = segment_values()
        cases += [("Which cluster rates highest?", segments["highest"]), ("Which segment is the largest?", segments["largest"])]
    else:
        cases.append(("Which cluster rates highest?", pending))

    lines, wrong = [], 0
    for question, expected, *any_order in cases:
        answer = ask_assistant(question, tools)
        correct = matches(answer.text, expected, *any_order)
        wrong += not correct
        text = answer.text.split(" You can ask")[0].replace("\n", " ").replace("|", "/")
        lines.append(f"| {question} | {text} | {', '.join(expected)} | {'✓' if correct else '✗'} |" + (f" {'Gemini' if answer.from_gemini else 'Keywords'} |" if key else ""))
        if key:
            time.sleep(5)  # stay inside the free request limit

    report = f"""# Assistant verification

Written by `python scripts/verify_assistant.py`. The expected values are computed from the raw MovieLens files, the splits, the result tables and the cluster of every user, without using the assistant's tools.

**Answers from:** {f'Gemini ({model}), with the keyword fallback if a request fails' if key else 'the keyword fallback (no API key was set)'}

| Question | Assistant's answer | Expected | Match |{' Answered by |' if key else ''}
|---|---|---|---|{'---|' if key else ''}
""" + "\n".join(lines) + """

The questions marked "don't have that information" are outside the dataset, so the correct behaviour is to refuse.
"""
    (ROOT / "docs" / "assistant_verification.md").write_text(report, encoding="utf-8", newline="\n")
    print(f"{len(cases) - wrong} of {len(cases)} answers match. See docs/assistant_verification.md")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
