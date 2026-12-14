"""Tool layer for the Smart Assistant (Role 1 owns this file).

Every number the assistant reports comes from one of these tools. A tool reads the
real dataset or a file in results/ and returns a plain dict. If the information does
not exist (yet), the tool says so with available=False instead of guessing.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import pandas as pd

from . import config
from .data_utils import load_items, load_ratings, load_users, prepare_items, prepare_ratings

COMPARISON_FILE = "model_comparison.csv"  # written by Role 5
CLUSTER_FILE = "cluster_profiles.csv"  # written by Role 4
FACTS_FILE = "facts.json"  # written by scripts/build_facts.py
RECOMMENDER = "hybrid"  # model behind recommend()
LOWER_IS_BETTER = {"rmse", "mae"}
ARTICLES = r"the|a|an|il|la|le|les|el|das|der|die|l'"


def clean_title(title: str) -> str:
    """'Wrong Trousers, The (1993)' -> 'the wrong trousers'."""
    text = re.sub(r"\([^)]*\)", " ", title).strip().lower()
    text = re.sub(rf"^(.*),\s*({ARTICLES})$", r"\2 \1", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text.replace("'", "").replace("&", " and ")).split())


def simplify(text: str) -> str:
    """Compare names without case or punctuation: 'User-KNN' -> 'userknn'."""
    return re.sub(r"[^a-z0-9@]", "", str(text).lower())


def find_models(query: str, names) -> list[str]:
    """Names that a model query means: the exact name, else the main name, else the part in brackets.

    The brackets come last because they can mention another model: "Content" is the content-based
    model and not "Hybrid Recommender (CF + Content)", and "Bias" is not "... (Biased SVD)".
    """
    wanted, names = simplify(query), list(names)
    if not wanted:
        return []
    main = {n: simplify(n.split("(")[0]) for n in names}
    brackets = {n: simplify(n.partition("(")[2]) for n in names}
    return ([n for n in names if simplify(n) == wanted]
            or [n for n in names if wanted in main[n]]
            or [n for n in names if wanted in brackets[n]])


def missing(reason: str, **extra) -> dict:
    return {"available": False, "reason": reason, **extra}


class AssistantTools:
    """The functions the assistant may call. Create it once and reuse it."""

    NAMES = ("dataset_stats", "genre_stats", "top_movies", "movie_info", "model_metrics", "cluster_profile",
             "data_splits", "compare_models", "recommend")

    def __init__(self, ratings: pd.DataFrame, items: pd.DataFrame, users: pd.DataFrame, results_dir: Path = config.RESULTS,
                 recommender=None):
        self.ratings = prepare_ratings(ratings)
        self.users = users
        self.results_dir = Path(results_dir)
        self.recommender = recommender  # the app passes its loaded model; otherwise it is loaded when needed
        stats = ratings.groupby("movie_id")["rating"].agg(ratings="size", mean_rating="mean")
        self.movies = prepare_items(items).merge(stats, left_on="movie_id", right_index=True, how="left")
        self.movies["ratings"] = self.movies["ratings"].fillna(0).astype(int)
        self.movies["clean_title"] = self.movies["title"].map(clean_title)
        # The year in the title can differ from release_date (Braveheart (1995) is dated 1996).
        # Users see the title, so the assistant uses that year.
        title_year = self.movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
        self.movies["year"] = title_year.fillna(self.movies["release_year"])

    @classmethod
    def load(cls) -> "AssistantTools":
        """Build the tools from MovieLens 100K, downloading it if it is missing."""
        return cls(load_ratings(), load_items(), load_users())

    def call(self, name: str, **arguments) -> dict:
        """Run a tool by name. Only the tools listed in NAMES can be called."""
        if name not in self.NAMES:
            return missing(f"There is no tool called {name}.")
        return getattr(self, name)(**arguments)

    # ---- dataset -----------------------------------------------------------------

    def dataset_stats(self) -> dict:
        """Size, sparsity, dates and rating summary of the whole dataset."""
        n_users, n_movies = self.ratings["user_id"].nunique(), self.ratings["movie_id"].nunique()
        per_user = self.ratings.groupby("user_id").size()
        rating = self.ratings["rating"]
        return {
            "available": True,
            "source": "MovieLens 100K",
            "ratings": len(self.ratings),
            "users": n_users,
            "movies": n_movies,
            "sparsity_percent": round(100 * (1 - len(self.ratings) / (n_users * n_movies)), 1),
            "mean_rating": round(float(rating.mean()), 2),
            "relevant_percent": round(100 * float((rating >= config.RELEVANCE_THRESHOLD).mean()), 1),
            "rating_counts": {int(k): int(v) for k, v in rating.value_counts().sort_index().items()},
            "first_rating": str(self.ratings["rated_at"].min().date()),
            "last_rating": str(self.ratings["rated_at"].max().date()),
            "ratings_per_user": {"min": int(per_user.min()), "median": float(per_user.median()), "max": int(per_user.max())},
        }

    def genre_stats(self, genre: str | None = None) -> dict:
        """Movies, ratings and average rating for one genre, or for all genres."""
        names = [g for g in config.GENRES if g != "unknown"]
        if genre is not None:
            names = [g for g in names if simplify(g) == simplify(genre)]
            if not names:
                return missing(f"{genre} is not a genre in the dataset.", genres=[g for g in config.GENRES if g != "unknown"])
        rows = []
        for name in names:
            part = self.movies[self.movies[name] == 1]
            total = int(part["ratings"].sum())
            mean = float((part["mean_rating"] * part["ratings"]).sum() / total) if total else None
            rows.append({"genre": name, "movies": len(part), "ratings": total, "mean_rating": None if mean is None else round(mean, 2)})
        rows.sort(key=lambda row: row["movies"], reverse=True)
        return {"available": True, "source": "MovieLens 100K", "genres": rows}

    # ---- movies ------------------------------------------------------------------

    def top_movies(self, genre: str | None = None, year: int | None = None, n: int = 10,
                   min_ratings: int = 50, sort_by: str = "rating") -> dict:
        """Best rated (sort_by='rating') or most rated (sort_by='popularity') movies.

        min_ratings applies to both lists. A title listed under two IDs appears once.
        """
        if sort_by not in ("rating", "popularity"):
            return missing("sort_by must be 'rating' or 'popularity'.")
        pool = self.movies[self.movies["ratings"] >= max(1, min_ratings)]
        if genre is not None:
            match = [g for g in config.GENRES if simplify(g) == simplify(genre)]
            if not match:
                return missing(f"{genre} is not a genre in the dataset.")
            genre = match[0]
            pool = pool[pool[genre] == 1]
        if year is not None:
            pool = pool[pool["year"] == year]
        order = ["mean_rating", "ratings"] if sort_by == "rating" else ["ratings", "mean_rating"]
        pool = pool.sort_values("ratings", ascending=False).drop_duplicates("title")
        top = pool.sort_values(order, ascending=False).head(max(1, min(n, 50)))
        filters = {"genre": genre, "year": year, "min_ratings": min_ratings, "sort_by": sort_by}
        if top.empty:
            return missing("No movie matches these filters.", filters=filters)
        return {"available": True, "source": "MovieLens 100K", "filters": filters, "movies": [self._movie(row) for _, row in top.iterrows()]}

    def movie_info(self, title: str) -> dict:
        """Year, genres, number of ratings and average rating of a movie, found by title."""
        query = clean_title(title)
        if not query:
            return missing("No movie title was given.")
        year = re.search(r"\((\d{4})\)", title)
        pool = self.movies if year is None else self.movies[self.movies["year"] == int(year.group(1))]

        names = pool["clean_title"]
        without_article = names.str.replace(r"^(the|a|an) ", "", regex=True)
        found = pool[(names == query) | (without_article == query)]
        if found.empty:
            found = pool[names.str.contains(rf"\b{re.escape(query)}\b", regex=True)]
        if found.empty:
            names = self.movies["clean_title"].str.replace(r"^(the|a|an) ", "", regex=True)
            close = difflib.get_close_matches(re.sub(r"^(the|a|an) ", "", query), names.tolist(), n=3, cutoff=0.75)
            titles = self.movies.loc[names.isin(close), "title"].unique().tolist()
            return missing(f"No movie called '{title}' is in the dataset.", suggestions=titles)

        found = found.sort_values("ratings", ascending=False)
        if found["title"].nunique() > 1:
            return {"available": True, "source": "MovieLens 100K", "several_matches": found["title"].unique()[:8].tolist()}
        info = self._movie(found.iloc[0])
        if len(found) > 1:  # 18 titles are listed under two IDs; report the most rated copy
            info["other_ids"] = [int(i) for i in found["movie_id"].iloc[1:]]
        return {"available": True, "source": "MovieLens 100K", "movie": info}

    @staticmethod
    def _movie(row: pd.Series) -> dict:
        return {
            "movie_id": int(row["movie_id"]),
            "title": row["title"],
            "year": None if pd.isna(row["year"]) else int(row["year"]),
            "genres": row["genre_list"],
            "ratings": int(row["ratings"]),
            "mean_rating": None if pd.isna(row["mean_rating"]) else round(float(row["mean_rating"]), 2),
        }

    # ---- results written by other roles --------------------------------------------

    def model_metrics(self, model: str | None = None, metric: str | None = None) -> dict:
        """Scores from results/model_comparison.csv, and the best model for one metric.

        Expected columns: model, then one column per metric (RMSE, NDCG@10, ...).
        """
        table = self._read(COMPARISON_FILE, "model")
        if table is None:
            return missing("The model comparison is not available yet.", needs=f"results/{COMPARISON_FILE}")
        metrics = [c for c in table.columns if c != "model" and pd.api.types.is_numeric_dtype(table[c])]
        result = {"available": True, "source": f"results/{COMPARISON_FILE}"}
        if metric is not None:
            match = [c for c in metrics if simplify(c) == simplify(metric)]
            if not match:
                return missing(f"{metric} is not in the model comparison.", metrics=metrics)
            scores = table.dropna(subset=match)
            if scores.empty:
                return missing(f"{match[0]} has no values yet.")
            lower = match[0].lower() in LOWER_IS_BETTER
            best = scores.loc[scores[match[0]].idxmin() if lower else scores[match[0]].idxmax()]
            result.update(metric=match[0], lower_is_better=lower, best={"model": best["model"], match[0]: round(float(best[match[0]]), 4)})
            metrics = match
        if model is not None:
            table = table[table["model"].isin(find_models(model, table["model"]))]
            if table.empty:
                return missing(f"{model} is not in the model comparison.")
        result["models"] = [{"model": row["model"], **{m: None if pd.isna(row[m]) else round(float(row[m]), 4) for m in metrics}} for _, row in table.iterrows()]
        return result

    def cluster_profile(self, cluster: int | None = None) -> dict:
        """One audience segment, or all of them, from results/cluster_profiles.csv.

        Expected columns: cluster, name, size, mean_rating, then any other profile column.
        """
        table = self._read(CLUSTER_FILE, "cluster")
        if table is None:
            return missing("The audience segments are not available yet.", needs=f"results/{CLUSTER_FILE}")
        if cluster is not None:
            ids = table["cluster"].tolist()
            table = table[table["cluster"] == cluster]
            if table.empty:
                return missing(f"There is no cluster {cluster}.", clusters=ids)
        rows = [{k: None if pd.isna(v) else v for k, v in row.items()} for row in table.astype(object).to_dict("records")]
        return {"available": True, "source": f"results/{CLUSTER_FILE}", "clusters": rows}

    def data_splits(self) -> dict:
        """Size of the train, validation and test sets."""
        facts = self._facts()
        if facts is None:
            return missing("The split sizes are not available yet.", needs=f"results/{FACTS_FILE}")
        return {"available": True, "source": f"results/{FACTS_FILE}", "splits": facts["splits"]}

    def compare_models(self, model_a: str, model_b: str, metric: str = "NDCG@10") -> dict:
        """Is the difference between two models on the test set statistically significant?"""
        facts = self._facts()
        if facts is None:
            return missing("The model comparison tests are not available yet.", needs=f"results/{FACTS_FILE}")
        names = facts["final_models"]["models"]
        pair = []
        for query in (model_a, model_b):
            found = find_models(query, names)
            if len(found) > 1:
                return missing(f"'{query}' can mean several models: {', '.join(found)}.")
            pair += found
        for row in facts["comparisons"]:
            if simplify(row["metric"]) == simplify(metric) and len(set(pair)) == 2 and {row["model_a"], row["model_b"]} == set(pair):
                return {"available": True, "source": f"results/{FACTS_FILE}", "comparison": row}
        pairs = sorted({f"{row['model_a']} and {row['model_b']}" for row in facts["comparisons"]})
        return missing(f"The difference between {model_a} and {model_b} on {metric} was not tested.", tested_pairs=pairs)

    # ---- recommendations -------------------------------------------------------------

    def recommend(self, user_id: int | None = None, liked: list[str] | None = None, n: int = 5) -> dict:
        """Movies for a MovieLens user, or for somebody who likes the given titles (5 stars each)."""
        if (user_id is None) == (not liked):
            return missing("Give either a user number or one or more movies that you like.")
        n = max(1, min(n, 20))
        profile = {}
        for title in [liked] if isinstance(liked, str) else liked or []:
            found = self.movie_info(title)
            if not found["available"]:
                return found
            if "several_matches" in found:
                return missing(f"Several movies match '{title}'.", suggestions=found["several_matches"])
            profile[found["movie"]["movie_id"]] = 5
        model = self._model()
        if model is None:
            return missing("The recommendation model is not available yet.")
        if user_id is not None:
            if user_id not in set(self.ratings["user_id"]):
                return missing(f"There is no user {user_id}. Users are numbered from 1 to {self.ratings['user_id'].max()}.")
            picks = model.recommend(user_id, n)
        else:
            picks = model.recommend_for_profile(profile, n)
        rows = self.movies.set_index("movie_id", drop=False).loc[picks["movie_id"]]
        # With few ratings the hybrid model uses only its content part, so say which one answered.
        few = profile and len(profile) < (getattr(model, "switching_threshold", None) or 0)
        return {"available": True, "source": f"{RECOMMENDER} model", "answered_by": "content-based part" if few else "full model", "for_user": user_id,
                "liked": self.movies.set_index("movie_id")["title"].loc[list(profile)].tolist(),
                "movies": [self._movie(row) for _, row in rows.iterrows()]}

    def _model(self):
        """The model given at the start, or the saved one, checked by the app's loader."""
        if self.recommender is None:
            from .app_helpers import load_model_registry

            self.recommender = load_model_registry().get(RECOMMENDER, {}).get("model")
        return self.recommender

    def _facts(self) -> dict | None:
        path = self.results_dir / FACTS_FILE
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _read(self, filename: str, key: str) -> pd.DataFrame | None:
        """Read a results file, or return None if it is missing, empty or has no key column."""
        path = self.results_dir / filename
        if not path.exists():
            return None
        try:
            table = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return None
        table = table.rename(columns={c: key for c in table.columns if c.strip().lower() == key})
        return table if key in table.columns and not table.empty else None
