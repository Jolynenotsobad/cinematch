import pandas as pd
import pytest

from src import config
from src.assistant import AssistantTools, clean_title
from src.llm_client import answer_with_keywords, route

# movie_id: (title, date, genres, ratings)
MOVIES = {
    1: ("Toy Story (1995)", "1995-01-01", ["Animation", "Comedy"], [5, 4, 4]),
    2: ("Godfather, The (1972)", "1972-01-01", ["Crime", "Drama"], [5, 5]),
    3: ("Star Trek: Generations (1994)", "1994-01-01", ["Sci-Fi"], [3]),
    4: ("Star Trek: First Contact (1996)", "1996-01-01", ["Sci-Fi"], [4, 2]),
    5: ("Chasing Amy (1997)", "1997-01-01", ["Drama"], [3]),
    6: ("Chasing Amy (1997)", "1997-01-01", ["Drama"], [4, 5]),
    7: ("Heat (1995)", "1996-02-01", ["Crime"], [1]),  # the title year and release date differ
}


@pytest.fixture
def tools(tmp_path) -> AssistantTools:
    items = pd.DataFrame(0, index=range(len(MOVIES)), columns=config.GENRES)
    items["movie_id"] = list(MOVIES)
    items["title"] = [m[0] for m in MOVIES.values()]
    items["release_year"] = [float(m[1][:4]) for m in MOVIES.values()]
    for row, movie in enumerate(MOVIES.values()):
        items.loc[row, movie[2]] = 1
    ratings = pd.DataFrame(
        [(user, movie_id, rating, 880_000_000 + user) for movie_id, m in MOVIES.items() for user, rating in enumerate(m[3], 1)],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )
    users = pd.DataFrame({"user_id": [1, 2, 3]})
    return AssistantTools(ratings, items, users, results_dir=tmp_path)


@pytest.fixture
def results(tools):
    (tools.results_dir / "model_comparison.csv").write_text("Model,RMSE,NDCG@10\nUser-KNN,0.95,0.10\nHybrid,0.97,0.15\nPopularity,,0.12\n")
    (tools.results_dir / "cluster_profiles.csv").write_text("cluster,name,size,mean_rating\n0,Drama fans,40,3.9\n1,Heavy raters,60,3.1\n")
    return tools


def test_clean_title_moves_article_and_drops_year():
    assert clean_title("Wrong Trousers, The (1993)") == "the wrong trousers"
    assert clean_title("Schindler's List (1993)") == "schindlers list"


def test_dataset_stats_match_the_data(tools):
    stats = tools.dataset_stats()
    assert (stats["ratings"], stats["users"], stats["movies"]) == (12, 3, 7)
    assert stats["mean_rating"] == round(tools.ratings["rating"].mean(), 2)
    assert stats["sparsity_percent"] == round(100 * (1 - 12 / 21), 1)
    assert sum(stats["rating_counts"].values()) == 12


def test_genre_stats_weight_by_ratings(tools):
    drama = tools.genre_stats("drama")["genres"][0]
    assert (drama["movies"], drama["ratings"]) == (3, 5)
    assert drama["mean_rating"] == round((5 + 5 + 3 + 4 + 5) / 5, 2)
    assert tools.genre_stats("Cooking")["available"] is False


def test_top_movies_filters_and_sorts(tools):
    best = tools.top_movies(min_ratings=2)["movies"]
    assert [m["title"] for m in best][:2] == ["Godfather, The (1972)", "Chasing Amy (1997)"]
    popular = tools.top_movies(min_ratings=1, sort_by="popularity", n=1)["movies"]
    assert popular[0]["title"] == "Toy Story (1995)"
    assert [m["movie_id"] for m in tools.top_movies(genre="sci-fi", year=1996, min_ratings=1)["movies"]] == [4]


def test_top_movies_lists_a_repeated_title_once(tools):
    titles = [m["title"] for m in tools.top_movies(min_ratings=1)["movies"]]
    assert titles.count("Chasing Amy (1997)") == 1


def test_top_movies_reports_empty_result(tools):
    assert tools.top_movies(min_ratings=1000)["available"] is False


def test_movie_info_finds_titles(tools):
    assert tools.movie_info("the godfather")["movie"]["movie_id"] == 2
    assert tools.movie_info("Godfather")["movie"]["mean_rating"] == 5.0
    assert len(tools.movie_info("star trek")["several_matches"]) == 2


def test_year_comes_from_the_title(tools):
    assert tools.movie_info("Heat (1995)")["movie"]["year"] == 1995
    assert 7 in [m["movie_id"] for m in tools.top_movies(year=1995, min_ratings=1)["movies"]]


def test_movie_info_uses_the_most_rated_copy(tools):
    movie = tools.movie_info("Chasing Amy")["movie"]
    assert movie["movie_id"] == 6 and movie["other_ids"] == [5]


def test_movie_info_suggests_close_titles(tools):
    result = tools.movie_info("Godfathr")
    assert result["available"] is False and result["suggestions"] == ["Godfather, The (1972)"]


def test_result_tools_say_when_files_are_missing(tools):
    assert tools.model_metrics()["available"] is False
    assert tools.cluster_profile()["available"] is False
    (tools.results_dir / "model_comparison.csv").write_text("")
    assert tools.model_metrics()["available"] is False


def test_model_metrics_know_the_direction(results):
    assert results.model_metrics(metric="rmse")["best"]["model"] == "User-KNN"
    assert results.model_metrics(metric="NDCG@10")["best"]["model"] == "Hybrid"
    assert results.model_metrics(model="hybrid")["models"] == [{"model": "Hybrid", "RMSE": 0.97, "NDCG@10": 0.15}]
    assert results.model_metrics(metric="AUC")["available"] is False


def test_cluster_profile_reads_the_file(results):
    assert results.cluster_profile(1)["clusters"][0]["name"] == "Heavy raters"
    assert results.cluster_profile(9)["available"] is False


def test_call_only_runs_listed_tools(tools):
    assert tools.call("dataset_stats")["available"] is True
    assert tools.call("_read", filename="x", key="y")["available"] is False


@pytest.mark.parametrize("question, expected", [
    ("How many users are in the dataset?", ("dataset_stats", {})),
    ("What is the most common genre?", ("genre_stats", {})),
    ("How many comedy movies are there?", ("genre_stats", {"genre": "Comedy"})),
    ("Top five children's movies", ("top_movies", {"genre": "Children's", "n": 5})),
    ("Best sci-fi movies of 1996", ("top_movies", {"genre": "Sci-Fi", "year": 1996})),
    ("Best rated film noir", ("top_movies", {"genre": "Film-Noir"})),
    ("What is the best movie?", ("top_movies", {"n": 1})),
    ("Most popular movies", ("top_movies", {"sort_by": "popularity"})),
    ("Tell me about The Godfather", ("movie_info", {"title": "The Godfather"})),
    ("When was Heat released?", ("movie_info", {"title": "Heat"})),
    ("Which model has the lowest RMSE?", ("model_metrics", {"metric": "RMSE"})),
    ("What is the NDCG@5 of the hybrid model?", ("model_metrics", {"metric": "NDCG@5", "model": "Hybrid"})),
    ("Describe cluster 2", ("cluster_profile", {"cluster": 2})),
])
def test_route(tools, question, expected):
    assert route(question, tools) == expected


@pytest.mark.parametrize("question", [
    "", "What is the capital of France?", "Who directed Toy Story?", "How many users are from Egypt?",
    "What are the best movies according to women?", "Recommend me a movie", "How many movies did user 405 rate?",
])
def test_unsupported_questions_are_refused(tools, question):
    answer = answer_with_keywords(question, tools)
    assert answer.tool is None and "don't have that information" in answer.text


def test_answers_quote_the_tool_result(results):
    assert "3 users" in answer_with_keywords("How many users are there?", results).text
    assert "5.00" in answer_with_keywords("Tell me about The Godfather", results).text
    assert "Hybrid has the highest NDCG@10: 0.15" in answer_with_keywords("Which model is the best?", results).text
    assert "Drama fans" in answer_with_keywords("Which cluster rates highest?", results).text


def test_film_called_the_matrix_is_not_the_rating_matrix(tools):
    assert answer_with_keywords("Tell me about The Matrix", tools).tool == "movie_info"
    assert answer_with_keywords("How sparse is the matrix?", tools).tool == "dataset_stats"
