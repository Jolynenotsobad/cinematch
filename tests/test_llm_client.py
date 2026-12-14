"""The Gemini path with a fake client. No network and no API key are needed."""
from types import SimpleNamespace

import pytest
from google.genai import types

from src import llm_client
from src.llm_client import api_settings, ask_assistant, clean_arguments, numbers_match_names
from tests.test_assistant import results, tools  # noqa: F401  (fixtures)


class FakeGemini:
    """Returns the prepared tool calls first and the prepared sentence second."""

    def __init__(self, calls, sentence="", error=None):
        self.calls, self.sentence, self.error, self.requests = calls, sentence, error, []
        self.models = SimpleNamespace(generate_content=self._reply)

    def _reply(self, model, contents, config):
        self.requests.append((list(contents), config))
        if self.error:
            raise self.error
        if len(self.requests) == 1:
            parts = [types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in self.calls]
        else:
            parts = [types.Part(text=self.sentence)]
        content = types.Content(role="model", parts=parts)
        return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def mode(request):
    return request[1].tool_config.function_calling_config.mode.value


def test_uses_the_tool_and_keeps_a_correct_sentence(tools):
    gemini = FakeGemini([("movie_info", {"title": "the godfather"})], "The Godfather has an average of 5.0 from 2 users.")
    answer = ask_assistant("Do people like the Godfather film?", tools, gemini)
    assert answer.text == gemini.sentence
    assert answer.tool == "movie_info" and answer.evidence["movie"]["ratings"] == 2
    assert [mode(r) for r in gemini.requests] == ["ANY", "NONE"]  # must choose a tool, then may only write


def test_dataset_totals_are_phrased_by_gemini(tools):
    gemini = FakeGemini([("dataset_stats", {})], "There are 3 users in the data.")
    answer = ask_assistant("How many users are there?", tools, gemini)
    assert answer.text == gemini.sentence and answer.from_gemini


def test_invented_number_is_replaced_by_the_template(tools):
    gemini = FakeGemini([("dataset_stats", {})], "The dataset has 999 users.")
    answer = ask_assistant("How many users are there?", tools, gemini)
    assert answer.text == "The dataset has 3 users."


def test_question_outside_the_data_is_refused(tools):
    gemini = FakeGemini([("cannot_answer", {})])
    answer = ask_assistant("Who directed Toy Story?", tools, gemini)
    assert "don't have that information" in answer.text and answer.tool is None
    assert len(gemini.requests) == 1


@pytest.mark.parametrize("reply", ["cannot_answer", "Cannot answer."])
def test_a_late_refusal_is_shown_in_our_words(tools, reply):
    answer = ask_assistant("How many users are from Egypt?", tools, FakeGemini([("dataset_stats", {})], reply))
    assert "don't have that information" in answer.text and answer.from_gemini


def test_missing_information_is_not_phrased_by_the_model(tools):
    gemini = FakeGemini([("model_metrics", {"metric": "RMSE"})], "The best model is SVD.")
    answer = ask_assistant("Which algorithm wins on RMSE?", tools, gemini)
    assert answer.text == "The model comparison is not available yet."
    assert len(gemini.requests) == 1


def test_synonyms_work_when_the_results_exist(results):
    gemini = FakeGemini([("model_metrics", {"metric": "RMSE"})], "User-KNN wins with an RMSE of 0.95.")
    assert ask_assistant("Which algorithm wins on RMSE?", results, gemini).text == gemini.sentence


def test_two_movies_can_be_compared(tools):
    gemini = FakeGemini([("movie_info", {"title": "Heat"}), ("movie_info", {"title": "Toy Story"})], "Toy Story (4.33) is rated higher than Heat (1.0).")
    answer = ask_assistant("Is Toy Story better than Heat?", tools, gemini)
    assert answer.text == gemini.sentence and len(answer.evidence["results"]) == 2


@pytest.mark.parametrize("calls", [[("movie_info", {})], [("movie_info", {"name": "Heat"})], [("top_movies", {"n": "many"})], [("_read", {})]])
def test_wrong_tool_calls_do_not_crash(tools, calls):
    assert ask_assistant("Heat?", tools, FakeGemini(calls)).evidence["available"] is False


def test_api_failure_uses_the_keyword_fallback_without_leaking_details(tools, caplog):
    answer = ask_assistant("How many users are there?", tools, FakeGemini([], error=RuntimeError("key=SECRET")))
    assert answer.text == "The dataset has 3 users."
    assert "SECRET" not in caplog.text


def test_works_without_a_key(tools, monkeypatch):
    monkeypatch.setattr(llm_client, "api_settings", lambda: (None, "any"))
    assert ask_assistant("How many users are there?", tools).text == "The dataset has 3 users."


def test_placeholder_key_counts_as_no_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "paste-your-key-here")
    assert api_settings()[0] is None
    monkeypatch.setenv("GEMINI_API_KEY", "abc")
    monkeypatch.setenv("GEMINI_MODEL", "other-model")
    assert api_settings() == ("abc", "other-model")


def test_clean_arguments():
    assert clean_arguments({"n": 5.0, "year": "1995", "genre": "", "title": "Heat"}) == {"n": 5, "year": 1995, "title": "Heat"}


def test_every_tool_is_declared():
    from src.assistant import AssistantTools

    assert {d[0] for d in llm_client.DECLARATIONS} == {*AssistantTools.NAMES, "cannot_answer"}


def test_genre_without_ratings(tools):
    assert llm_client.answer_with_keywords("How many horror movies are there?", tools).text == "There are no ratings for this genre."


def test_repeated_title_is_disclosed(tools):
    assert "lists this title twice" in llm_client.answer_with_keywords("Tell me about Chasing Amy", tools).text
    assert "twice" not in llm_client.answer_with_keywords("Tell me about Heat", tools).text


@pytest.mark.parametrize("value", [True, False, 5.5, "many"])
def test_clean_arguments_rejects_values_that_are_not_whole_numbers(value):
    with pytest.raises(ValueError):
        clean_arguments({"n": value})


def test_partly_missing_answer_is_marked_incomplete(tools):
    gemini = FakeGemini([("movie_info", {"title": "Toy Story"}), ("movie_info", {"title": "Avatar (2009)"})], "never used")
    answer = ask_assistant("Compare Toy Story and Avatar", tools, gemini)
    assert answer.evidence["available"] is True and answer.evidence["complete"] is False
    assert "4.33" in answer.text and "No movie called 'Avatar (2009)'" in answer.text
    assert len(gemini.requests) == 1


def test_swapped_numbers_are_replaced(tools):
    calls = [("movie_info", {"title": "Heat"}), ("movie_info", {"title": "Toy Story"})]
    swapped = ask_assistant("Compare them", tools, FakeGemini(calls, "Heat has 4.33 and Toy Story has 1.0."))
    assert "Heat (1995) (Crime) is rated 1.00" in swapped.text
    assert swapped.evidence["complete"] is True


GENRES = {"available": True, "genres": [{"genre": "Drama", "movies": 725, "mean_rating": 3.69}, {"genre": "Comedy", "movies": 505, "mean_rating": 3.39}]}
MODELS = {"available": True, "metric": "NDCG@10", "models": [{"model": "User-KNN", "NDCG@10": 0.1}, {"model": "Hybrid", "NDCG@10": 0.1523}]}


@pytest.mark.parametrize("evidence, reply, expected", [
    (GENRES, "Drama has 725 movies and Comedy has 505.", True),
    (GENRES, "1. Drama: 725 movies\n2. Comedy: 505 movies", True),
    (GENRES, "Drama has 505 movies and Comedy has 725.", False),
    (GENRES, "There are 725 movies.", False),  # no name, so the owner is unknown
    (MODELS, "Hybrid is best with an NDCG@10 of 0.152.", True),
    (MODELS, "User-KNN is best with an NDCG@10 of 0.1523.", False),
])
def test_numbers_match_names(evidence, reply, expected):
    assert numbers_match_names(reply, evidence) is expected
