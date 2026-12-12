"""Answers questions with the tools in src/assistant.py (Role 1 / Role 6).

This file holds the keyword fallback, which works without an API key. It maps a
question to one tool and fills a template with the tool's result. If any important
word of the question is not understood, it refuses, because a partly understood
question would get a correct number for the wrong question.

The LLM connection is added in Phase 5 and will call the same tools.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .assistant import AssistantTools, clean_title

EXAMPLES = ("How many users are in the dataset?", "What is the most common genre?",
            "What are the top 5 comedy movies?", "Tell me about Toy Story")


def _normalise(text: str) -> str:
    """Lower case without punctuation: "Children's Sci-Fi?" -> "childrens sci fi"."""
    text = text.lower().replace("'", "").replace("’", "").replace("&", " and ")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


GENRE_WORDS = {
    **{_normalise(g): g for g in config.GENRES if g != "unknown"},
    "scifi": "Sci-Fi", "science fiction": "Sci-Fi", "noir": "Film-Noir",
    "children": "Children's", "kids": "Children's", "animated": "Animation",
    "romantic": "Romance", "comedies": "Comedy", "mysteries": "Mystery", "documentaries": "Documentary",
}
GENRE_WORDS.update({f"{word}s": genre for word, genre in list(GENRE_WORDS.items()) if not word.endswith("s")})
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
METRICS = {"rmse": "RMSE", "mae": "MAE", "ndcg": "NDCG@10", "precision": "Precision@10", "recall": "Recall@10",
           "hitrate": "HitRate@10", "hit rate": "HitRate@10", "map": "MAP@10", "coverage": "Coverage",
           "diversity": "Diversity", "novelty": "Novelty"}
MODELS = {"user knn": "User-KNN", "item knn": "Item-KNN", "matrix factorization": "Matrix Factorization",
          "svd": "SVD", "popularity": "Popularity", "content": "Content", "hybrid": "Hybrid"}

COMMON = set("""a about all an and any are at be by can could do does did for from get give has have how i in is it its
    list many me much my name number of on our out please project s show tell that the there these this to us was we were
    what whats which who with you your""".split())
MOVIE_WORDS = set("movie movies film films rating ratings rated score average mean".split())
WORDS = {
    "dataset_stats": MOVIE_WORDS | set("""user users people dataset data size big large total sparsity sparse empty matrix
        when period collected dates date cover movielens overview summary statistics stats contain contains""".split()),
    "genre_stats": MOVIE_WORDS | set("genre genres most common popular frequent highest lowest best worst top biggest".split()),
    "top_movies": MOVIE_WORDS | set("top best highest most popular watched least minimum year released".split()),
    "movie_info": MOVIE_WORDS | set("info information details year genre genres released release good when popular users people".split()),
    "model_metrics": set("""model models best highest lowest better performs performance perform score scores metric metrics
        recommender compare comparison results worst algorithm algorithms""".split()),
    "cluster_profile": MOVIE_WORDS | set("""cluster clusters segment segments group groups audience user users highest lowest
        rates rate biggest largest size describe profile found""".split()),
}
# Words that show the question is about the dataset. "matrix" alone could be the film.
DATASET_HINTS = WORDS["dataset_stats"] - {"rated", "score", "matrix"}


@dataclass
class Answer:
    """The reply plus the tool call behind it, so the app can show the evidence."""
    text: str
    tool: str | None = None
    arguments: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)


def refuse(reason: str = "I don't have that information.") -> Answer:
    return Answer(f"{reason} You can ask, for example: " + " / ".join(EXAMPLES))


def answer_with_keywords(question: str, tools: AssistantTools) -> Answer:
    """Answer without an LLM, or refuse when the question is not understood."""
    found = route(question, tools)
    if found is None:
        return refuse()
    tool, arguments = found
    result = tools.call(tool, **arguments)
    if result["available"]:
        text = RENDER[tool](result, _normalise(question))
    else:
        text = result["reason"]
        if result.get("suggestions"):
            text += " Did you mean: " + ", ".join(result["suggestions"]) + "?"
    return Answer(text, tool, arguments, result)


# ---- question -> tool ----------------------------------------------------------------

def route(question: str, tools: AssistantTools) -> tuple[str, dict] | None:
    """Choose a tool and its arguments, or None if the question is not understood."""
    text = _normalise(question)
    words = set(text.split())

    if words & {"model", "models", "recommender", "algorithm", "algorithms"} or _find(text, METRICS):
        metric, model = _find(text, METRICS), _find(text, MODELS)
        used = " ".join(p for p in (metric, model) if p) + " 5 10 20"
        arguments = {}
        if metric:
            cutoff = re.search(r"\b(?:at )?(5|10|20)\b", text)
            name = METRICS[metric]
            arguments["metric"] = name.replace("@10", f"@{cutoff.group(1)}") if cutoff else name
        elif not model and words & {"best", "better", "highest"}:
            arguments["metric"] = "NDCG@10"  # the team's headline ranking metric
        if model:
            arguments["model"] = MODELS[model]
        return _checked("model_metrics", arguments, words, used)

    if words & {"cluster", "clusters", "segment", "segments", "audience"}:
        number = re.search(r"\b(?:cluster|segment) (\d+)\b", text)
        arguments = {"cluster": int(number.group(1))} if number else {}
        return _checked("cluster_profile", arguments, words, number.group(1) if number else "")

    title = _find_title(question, text, tools)
    if title:
        found = _checked("movie_info", {"title": title}, words, f"{_normalise(title)} {clean_title(title)}")
        if found:
            return found

    genre = _find(text, GENRE_WORDS)
    asks_for_list = words & {"top", "best", "highest", "popular", "watched"} or "most rated" in text
    if words & {"genre", "genres"} or (genre and not asks_for_list):
        arguments = {"genre": GENRE_WORDS[genre]} if genre else {}
        return _checked("genre_stats", arguments, words, genre or "")

    if asks_for_list and words & {"movie", "movies", "film", "films", *(genre or "").split()}:
        return _route_top_movies(text, words, genre)

    if words & DATASET_HINTS:
        return _checked("dataset_stats", {}, words, "")
    return None


def _route_top_movies(text: str, words: set, genre: str | None) -> tuple[str, dict] | None:
    arguments, used = {}, [genre or ""]
    if genre:
        arguments["genre"] = GENRE_WORDS[genre]
    minimum = re.search(r"\b(?:at least|minimum) (\d+)\b", text)
    if minimum:
        arguments["min_ratings"] = int(minimum.group(1))
        used.append(minimum.group(1))
    year = re.search(r"\b(19\d\d)\b", text)
    if year:
        arguments["year"] = int(year.group(1))
        used.append(year.group(1))
    count = re.search(rf"\b(?:top|best|most popular|highest rated|the) (\d{{1,2}}|{'|'.join(NUMBER_WORDS)})\b", text)
    if count:
        arguments["n"] = NUMBER_WORDS.get(count.group(1)) or int(count.group(1))
        used.append(count.group(1))
    elif words & {"movie", "film"} - set((genre or "").split()):  # "film noir" is a genre
        arguments["n"] = 1
    if words & {"popular", "watched"} or "most rated" in text:
        arguments["sort_by"] = "popularity"
    return _checked("top_movies", arguments, words, " ".join(used))


def _checked(tool: str, arguments: dict, words: set, used: str) -> tuple[str, dict] | None:
    """Accept the route only if every word of the question is accounted for."""
    unknown = words - COMMON - WORDS[tool] - set(used.lower().replace("-", " ").replace("@", " ").split())
    return None if unknown else (tool, arguments)


def _find(text: str, names: dict) -> str | None:
    """The longest key of names that appears in text as whole words."""
    return max((k for k in names if re.search(rf"\b{re.escape(k)}\b", text)), key=len, default=None)


def _find_title(question: str, text: str, tools: AssistantTools) -> str | None:
    quoted = re.search(r"[\"“](.+?)[\"”]", question)
    if quoted:
        return quoted.group(1)
    titles = set(tools.movies["clean_title"])
    # Titles of one word (Heat, Big, Speed) are ordinary words too, so they need a phrase such as "about Heat".
    asked = (re.search(r"\b(?:when was|is) (.+?) (?:released|popular|good)\b", question, re.I)
             or re.search(r"\b(?:about|rating of|rating for|details of|details on|info on|good is|genre is|genre of) (?:the movie |the film )?(.+?)[?.!]*$", question, re.I))
    if asked:
        name = clean_title(asked.group(1))
        if name in titles or f"the {name}" in titles:
            return asked.group(1)
    inside = [t for t in titles if " " in t and re.search(rf"\b{re.escape(t)}\b", text)]
    if inside:
        return max(inside, key=len)
    if re.search(r"\b(?:tell me )?about\b", text) and asked and not set(clean_title(asked.group(1)).split()) & DATASET_HINTS:
        return asked.group(1)
    return None


# ---- result -> text ------------------------------------------------------------------

def _say_dataset(r: dict, text: str) -> str:
    words = set(text.split())
    if words & {"sparsity", "sparse", "empty", "matrix"}:
        return f"The user-movie matrix is {r['sparsity_percent']}% empty ({r['ratings']:,} ratings from {r['users']:,} users on {r['movies']:,} movies)."
    if words & {"when", "period", "collected", "date", "dates"}:
        return f"The ratings were given between {r['first_rating']} and {r['last_rating']}."
    if words & {"average", "mean"}:
        return f"The average rating is {r['mean_rating']:.2f} out of 5, over {r['ratings']:,} ratings."
    if "how many" in text or "number of" in text:
        for key, names in (("users", {"user", "users", "people"}), ("ratings", {"rating", "ratings"}), ("movies", {"movie", "movies", "film", "films"})):
            if words & names:
                return f"The dataset has {r[key]:,} {key}."
    return (f"MovieLens 100K has {r['ratings']:,} ratings from {r['users']:,} users on {r['movies']:,} movies, given between "
            f"{r['first_rating']} and {r['last_rating']}. The average rating is {r['mean_rating']:.2f} and the matrix is {r['sparsity_percent']}% empty.")


def _say_genres(r: dict, text: str) -> str:
    rows, words = r["genres"], set(text.split())
    if len(rows) == 1:
        g = rows[0]
        return f"{g['genre']} has {g['movies']:,} movies and {g['ratings']:,} ratings, with an average rating of {g['mean_rating']:.2f}."
    if words & {"lowest", "worst"}:
        g = min(rows, key=lambda row: row["mean_rating"] or 6)
        return f"{g['genre']} has the lowest average rating: {g['mean_rating']:.2f} over {g['ratings']:,} ratings."
    if words & {"highest", "best"}:
        g = max(rows, key=lambda row: row["mean_rating"] or 0)
        return f"{g['genre']} has the highest average rating: {g['mean_rating']:.2f} over {g['ratings']:,} ratings."
    if words & {"most", "common", "popular", "frequent", "biggest", "top"}:
        g = rows[0]
        return f"{g['genre']} is the most common genre, with {g['movies']:,} movies. {rows[1]['genre']} is second with {rows[1]['movies']:,}."
    return "Movies per genre (a movie can have several): " + ", ".join(f"{g['genre']} {g['movies']:,}" for g in rows) + "."


def _say_top(r: dict, text: str) -> str:
    f = r["filters"]
    kind = "Most rated" if f["sort_by"] == "popularity" else "Best rated"
    scope = " ".join(str(v) for v in (f["genre"], "movies", f"from {f['year']}" if f["year"] else None) if v)
    lines = [f"{i}. {m['title']}: {m['mean_rating']:.2f} from {m['ratings']:,} ratings" for i, m in enumerate(r["movies"], 1)]
    return f"{kind} {scope} (with at least {f['min_ratings']} ratings):\n" + "\n".join(lines)


def _say_movie(r: dict, text: str) -> str:
    if "several_matches" in r:
        return "Several movies match. Which one do you mean: " + ", ".join(r["several_matches"]) + "?"
    m = r["movie"]
    score = f"rated {m['mean_rating']:.2f} out of 5 by {m['ratings']:,} users" if m["ratings"] else "not rated by any user"
    return f"{m['title']} ({', '.join(m['genres'])}) is {score}."


def _say_metrics(r: dict, text: str) -> str:
    if "best" in r and len(r["models"]) > 1:
        metric, best = r["metric"], r["best"]
        direction = "lowest" if r["lower_is_better"] else "highest"
        return f"{best['model']} has the {direction} {metric}: {best[metric]:.4g}. (For {metric}, {'lower' if r['lower_is_better'] else 'higher'} is better.)"
    lines = []
    for row in r["models"]:
        scores = ", ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "model" and v is not None)
        lines.append(f"{row['model']}: {scores or 'no scores yet'}")
    return "\n".join(lines)


def _say_clusters(r: dict, text: str) -> str:
    rows, words = r["clusters"], set(text.split())

    def label(row):
        return f"Cluster {row['cluster']}" + (f" ({row['name']})" if row.get("name") else "")

    for key, names, what in (("mean_rating", {"rates", "rate", "rated", "rating"}, "average rating"), ("size", {"biggest", "largest", "size"}, "number of users")):
        if len(rows) > 1 and words & names and words & {"highest", "lowest", "biggest", "largest"} and all(row.get(key) is not None for row in rows):
            low = "lowest" in words
            row = (min if low else max)(rows, key=lambda x: x[key])
            return f"{label(row)} has the {'lowest' if low else 'highest'} {what}: {row[key]}."
    return "\n".join(label(row) + ": " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in row.items() if k not in ("cluster", "name") and v is not None) for row in rows)


RENDER = {"dataset_stats": _say_dataset, "genre_stats": _say_genres, "top_movies": _say_top,
          "movie_info": _say_movie, "model_metrics": _say_metrics, "cluster_profile": _say_clusters}
