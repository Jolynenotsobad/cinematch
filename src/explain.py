"""Turn the explanation dictionaries of UserKNN / ItemKNN / MatrixFactorization
into one short sentence the app can show under each recommendation (Role 2)."""
from __future__ import annotations


def explanation_sentence(expl: dict, titles: dict | None = None) -> str:
    """titles = {movie_id: title}; without it, movies are shown as 'movie <id>'."""
    def name(mid):
        return (titles or {}).get(mid, f"movie {mid}")

    model = expl["model"]
    if model == "item_knn":
        table = expl["because_you_rated"]
        if expl["fallback"] or table.empty:
            return "Not enough of your ratings are similar to this movie, so this estimate is based on average ratings."
        parts = [f"{name(int(r.movie_id))} (you gave {r.user_rating:g})" for r in table.itertuples()]
        return "Because you rated " + ", ".join(parts) + ", and people who liked those also liked this movie."

    if model == "user_knn":
        if expl["fallback"]:
            return "No similar user has rated this movie, so this estimate is based on average ratings."
        return (f"{expl['n_liked']} of {expl['n_neighbors']} users with tastes similar to yours rated it 4 or more "
                f"(their average rating: {expl['neighbor_mean_rating']:.1f}).")

    if model == "matrix_factorization":
        table = expl["similar_rated"]
        if expl["fallback"]:
            return "This movie is new to the model, so this estimate is based on your average rating level."
        taste = expl["taste_match"]
        verdict = "fits" if taste > 0.05 else ("does not fit" if taste < -0.05 else "is neutral for")
        text = (f"This movie {verdict} your taste profile (taste match {taste:+.2f} stars); "
                f"its general popularity adds {expl['movie_bias']:+.2f} stars.")
        if not table.empty:
            parts = [f"{name(int(r.movie_id))} (you gave {r.user_rating:g})" for r in table.itertuples()]
            text += " Similar to movies you rated: " + ", ".join(parts) + "."
        return text

    return "No explanation available for this model."
