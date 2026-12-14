"""results/facts.json and the assistant tools that use it or the saved model."""
import json
import sys

import pandas as pd
import pytest

from src import config
from src.assistant import find_models
from src.llm_client import _named_rows, answer_with_keywords, ask_assistant, numbers_match_names
from src.recommenders import PopularityRecommender
from tests.test_assistant import results, tools  # noqa: F401  (fixtures)
from tests.test_llm_client import FakeGemini

sys.path.insert(0, str(config.ROOT / "scripts"))
from build_facts import build, split_facts  # noqa: E402

FACTS = json.loads((config.RESULTS / "facts.json").read_text(encoding="utf-8"))


@pytest.fixture
def with_facts(tools):
    (tools.results_dir / "facts.json").write_text(json.dumps(FACTS), encoding="utf-8")
    ratings = tools.ratings[["user_id", "movie_id", "rating", "timestamp"]]
    tools.recommender = PopularityRecommender(m=1).fit(ratings)
    return tools


def test_facts_file_matches_the_result_tables():
    """Fails when a results table changes and scripts/build_facts.py was not run again."""
    tiny = [pd.DataFrame({"user_id": [1], "rating": [4]})] * 3
    fresh = json.loads(json.dumps(build(splits=tiny)))
    for part in ("final_models", "comparisons", "segments"):
        assert fresh[part] == FACTS[part], f"run python scripts/build_facts.py ({part} changed)"


def test_split_sizes():
    parts = [pd.DataFrame({"user_id": range(n), "rating": 4}) for n in (7, 1, 2)]
    assert [(s["name"], s["ratings"], s["percent"]) for s in split_facts(parts)] == [("train", 7, 70), ("validation", 1, 10), ("test", 2, 20)]
    assert [s["ratings"] for s in FACTS["splits"]] == [69_963, 10_037, 20_000]


def test_test_set_is_not_confused_with_the_whole_dataset(with_facts):
    assert answer_with_keywords("How many ratings are in the test set?", with_facts).text.startswith("The test set has 20,000 ratings")
    assert "69,963" in answer_with_keywords("How big is the training data?", with_facts).text


def test_significance_is_read_and_not_guessed(with_facts):
    answer = answer_with_keywords("Is the hybrid significantly better than the most rated baseline?", with_facts)
    row = answer.evidence["comparison"]
    assert row["metric"] == "NDCG@10" and f"{row['difference']:+.4f}" in answer.text
    assert ("is statistically significant" in answer.text) == row["significant"]
    assert "was not tested" in answer_with_keywords("Is the bias baseline significantly better than content?", with_facts).text


MODELS = pd.read_csv(config.RESULTS / "model_comparison.csv")["model"].tolist()


@pytest.mark.parametrize("query, start", [
    ("Content", "Content-Based"), ("content-based", "Content-Based"), ("Hybrid", "Hybrid"), ("Bias", "Bias Baseline"), ("SVD", "Matrix"),
    ("biased SVD", "Matrix"), ("Item-KNN", "Item-Based"), ("user knn", "User-Based"), ("Most-Rated", "Most-Rated"), ("cluster", "Audience"), ("popularity", "Popularity"),
])
def test_a_model_name_never_matches_another_model(query, start):
    found = find_models(query, MODELS)
    assert len(found) == 1 and found[0].startswith(start)


def test_every_full_name_finds_itself():
    assert all(find_models(name, MODELS) == [name] for name in MODELS)
    assert len(find_models("KNN", MODELS)) == 2 and find_models("", MODELS) == find_models("GPT", MODELS) == []


def test_untested_pairs_do_not_return_the_result_of_another_pair(with_facts):
    tested = {frozenset((row["model_a"], row["model_b"])) for row in FACTS["comparisons"]}
    for a in MODELS:
        for b in MODELS:
            result = with_facts.compare_models(a, b)
            assert result["available"] == (frozenset((a, b)) in tested)
            if result["available"]:
                assert {result["comparison"]["model_a"], result["comparison"]["model_b"]} == {a, b}
    assert not with_facts.compare_models("Content", "Most-Rated")["available"]
    assert "several models" in with_facts.compare_models("KNN", "Hybrid")["reason"]


def test_the_part_of_the_hybrid_that_answered_is_named(with_facts):
    with_facts.recommender.switching_threshold = 10
    assert "content-based part" in answer_with_keywords("Recommend movies like Heat", with_facts).text
    assert "content-based part" not in answer_with_keywords("Recommend movies for user 1", with_facts).text


def test_gemini_does_not_rephrase_comparisons_or_recommendations(with_facts):
    gemini = FakeGemini([("compare_models", {"model_a": "hybrid", "model_b": "most rated"})], "The hybrid is better.")
    assert "hybrid is better" not in ask_assistant("Is the hybrid better?", with_facts, gemini).text.lower()
    assert len(gemini.requests) == 1


def test_recommendations_skip_seen_movies(with_facts):
    seen = set(with_facts.ratings.loc[with_facts.ratings["user_id"] == 3, "movie_id"])
    answer = answer_with_keywords("Recommend 3 movies for user 3", with_facts)
    picks = {m["movie_id"] for m in answer.evidence["movies"]}
    assert len(picks) == 3 and not picks & seen
    assert "no user 99" in answer_with_keywords("Recommend movies for user 99", with_facts).text


def test_recommendations_from_liked_titles(with_facts):
    one = answer_with_keywords("Recommend movies like Toy Story", with_facts)
    assert one.evidence["liked"] == ["Toy Story (1995)"] and 1 not in [m["movie_id"] for m in one.evidence["movies"]]
    two = answer_with_keywords("Suggest 2 movies similar to Heat and The Godfather", with_facts)
    assert two.evidence["liked"] == ["Heat (1995)", "Godfather, The (1972)"] and len(two.evidence["movies"]) == 2
    assert "Several movies match" in answer_with_keywords("Recommend movies like Star Trek", with_facts).text
    assert not with_facts.recommend()["available"] and not with_facts.recommend(user_id=1, liked=["Heat"])["available"]


def test_swapped_split_sizes_are_caught(with_facts):
    evidence = with_facts.data_splits()
    assert len(_named_rows(evidence)) == 3
    assert numbers_match_names("The test set has 20000 ratings.", evidence)
    assert not numbers_match_names("The test set has 69963 ratings.", evidence)


def test_tools_say_when_the_facts_are_missing(tools):
    assert not tools.data_splits()["available"] and not tools.compare_models("hybrid", "svd")["available"]


def test_scores_are_rounded(results):
    (results.results_dir / "model_comparison.csv").write_text("model,NDCG@10\nA,0.09098656257799567\n")
    assert results.model_metrics(metric="NDCG@10")["best"]["NDCG@10"] == 0.091
