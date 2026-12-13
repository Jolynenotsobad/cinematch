"""Unit tests for Role 6 validation helpers, verified MODEL_REGISTRY, page paths, and grounding."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

from src import config, llm_client
from src.app_helpers import (
    build_fit_splits,
    get_available_models,
    get_cold_start_genre_recommendations,
    get_model_history_df,
    get_recommendations_for_user,
    load_csv_artifact,
    load_model_registry,
    save_model_artifact,
    validate_chat_input,
    validate_genres,
    validate_k,
    validate_profile,
    validate_rating,
    validate_user_id,
    verify_grounded_answer,
)
from src.assistant import AssistantTools
from src.data_utils import chronological_split
from src.recommenders import PopularityRecommender


def test_every_app_page_resolves_repo_root_in_clean_sys_path():
    """Smallest test that catches wrong parents[N] when a subpage loads cold first."""
    app_dir = config.ROOT / "app"
    page_files = [app_dir / "app.py", app_dir / "_shared.py", *sorted((app_dir / "pages").glob("*.py"))]
    assert len(page_files) >= 9

    for page in page_files:
        # Run in an isolated Python process with repo root stripped from sys.path,
        # extracting and executing the page's ROOT calculation before importing `src`.
        code = (
            "import ast, sys\n"
            "from pathlib import Path\n"
            f"page = Path(r'{page}')\n"
            f"repo = str(Path(r'{config.ROOT}').resolve()).lower()\n"
            "sys.path[:] = [p for p in sys.path if Path(p or '.').resolve().as_posix().lower() != Path(repo).as_posix().lower()]\n"
            "sys.path.insert(0, str(page.parent))\n"
            "src_lines = []\n"
            "for line in page.read_text(encoding='utf-8').splitlines():\n"
            "    if line.startswith('import streamlit') or line.startswith('import plotly') or line.startswith('from app.'):\n"
            "        break\n"
            "    src_lines.append(line)\n"
            "ns = {'__file__': str(page)}\n"
            "exec('\\n'.join(src_lines), ns)\n"
            "assert Path(ns['ROOT']).resolve() == Path(repo).resolve(), f'{page.name}: ROOT={ns[\"ROOT\"]}'\n"
            "import src.app_helpers\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, f"{page.name} failed cold sys.path check:\n{proc.stderr}"


def test_validate_user_id():
    ok, msg = validate_user_id(5, [1, 2, 5, 10])
    assert ok and msg == ""

    ok, msg = validate_user_id(999, [1, 2, 5, 10])
    assert not ok and "not found" in msg.lower()

    ok, msg = validate_user_id("abc", [1, 2, 5])
    assert not ok and "whole number" in msg.lower()


def test_validate_rating_and_k():
    assert validate_rating(4)[0] is True
    assert validate_rating(1.0)[0] is True
    assert validate_rating(5.0)[0] is True
    assert validate_rating(0)[0] is False
    assert validate_rating(6)[0] is False
    assert validate_rating("bad")[0] is False

    assert validate_k(10) == (10, None)
    assert validate_k(0)[0] == 1
    assert validate_k(100)[0] == 50
    assert validate_k("bad")[0] == 10


def test_validate_profile_warnings_and_errors():
    valid_movies = [1, 2, 3, 4, 5]

    cleaned, warns, errs = validate_profile({}, valid_movies, model_key="user_knn")
    assert not cleaned and errs

    cleaned, warns, errs = validate_profile(
        {1: 5, 999: 4, 2: 9}, valid_movies, model_key="user_knn", min_ratings_for_cf=3
    )
    assert cleaned == {1: 5.0}
    assert not errs
    assert len(warns) >= 3


def test_validate_genres_and_chat_input():
    valid, err = validate_genres(["Action", "FakeGenre", "Sci-Fi"])
    assert valid == ["Action", "Sci-Fi"] and err is None

    valid, err = validate_genres(["NotAGenre"])
    assert valid == [] and err is not None

    assert validate_chat_input("What is the most common genre?")[0] is True
    assert validate_chat_input("   ")[0] is False
    assert validate_chat_input("x" * 600, max_chars=500)[0] is False
    assert validate_chat_input("hi", calls_used=25, max_calls=25)[0] is False


def test_model_history_and_seen_set_agree_on_train_val(ratings, items, tmp_path):
    """When an artifact is refit on train + val, history panel, seen_, and exclusions all match."""
    train, val, _ = chronological_split(ratings)
    train_val = build_fit_splits(train, val)["train_val"]

    pop = PopularityRecommender(m=15.0).fit(train_val)
    save_model_artifact(pop, tmp_path / "popularity.joblib", fit_df=train_val, fit_split="train_val")

    reg = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    entry = reg["popularity"]
    assert entry["status"] == "loaded"
    assert entry["fit_split"] == "train_val"

    hist_df, label = get_model_history_df(entry, train, val)
    assert label == "train + validation"
    assert len(hist_df) == len(train) + len(val)

    # Every validation movie for user 1 must appear in hist_df AND be excluded from recommendations
    uid = 1
    val_movies = set(val.loc[val["user_id"] == uid, "movie_id"])
    hist_movies = set(hist_df.loc[hist_df["user_id"] == uid, "movie_id"])
    assert val_movies.issubset(hist_movies)
    assert hist_movies == entry["model"].seen_[uid]

    recs = get_recommendations_for_user(entry["model"], user_id=uid, k=10, items_df=items, exclude_seen=True)
    assert not (set(recs["movie_id"]) & hist_movies)


def test_registry_rejects_stale_unverified_and_incompatible_artifacts(ratings, tmp_path):
    train, val, _ = chronological_split(ratings)
    train_val = build_fit_splits(train, val)["train_val"]

    # 1. Empty dir -> live fallbacks fitted on train + val
    reg_live = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    avail = get_available_models(reg_live)
    assert "popularity" in avail and "most_rated" in avail
    assert reg_live["popularity"]["fit_split"] == "train_val"

    # 2. Bare pickle without metadata envelope -> rejected as unverified
    bare = PopularityRecommender().fit(train_val)
    joblib.dump(bare, tmp_path / "user_knn.joblib")
    reg_bare = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    assert reg_bare["user_knn"]["status"] == "unverified"
    assert reg_bare["user_knn"]["model"] is None

    # 3. Stale split hash (fitted on train only, but saved claiming train_val or split changed)
    tampered_df = train_val.iloc[:-5].copy()
    save_model_artifact(bare, tmp_path / "item_knn.joblib", fit_df=tampered_df, fit_split="train_val")
    reg_stale = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    assert reg_stale["item_knn"]["status"] == "stale"
    assert reg_stale["item_knn"]["model"] is None

    # 4. Incompatible schema_version
    bad_env = {"schema_version": 999, "model": bare, "metadata": {"schema_version": 999}}
    joblib.dump(bad_env, tmp_path / "hybrid.joblib")
    reg_incompat = load_model_registry(train_df=train, val_df=val, artifacts_dir=tmp_path)
    assert reg_incompat["hybrid"]["status"] == "incompatible"
    assert reg_incompat["hybrid"]["model"] is None


def test_assistant_genre_quality_vs_count_and_multi_intent(ratings, items):
    users = pd.DataFrame(
        {"user_id": sorted(ratings["user_id"].unique()), "age": 25, "gender": "M", "occupation": "student"}
    )
    tools = AssistantTools(ratings, items, users)

    # Compute true most-common vs highest-rated genre directly
    gstats = tools.genre_stats()["genres"]
    most_common = gstats[0]["genre"]
    highest_rated = max(gstats, key=lambda r: r["mean_rating"] or 0)["genre"]

    ans_common = llm_client.answer_with_keywords("What is the most common genre?", tools)
    ans_best = llm_client.answer_with_keywords("Which genre has the highest average rating?", tools)
    assert most_common in ans_common.text
    assert highest_rated in ans_best.text
    assert "average rating" in ans_best.text

    # Ambiguous two-intent question -> refused rather than answering only one intent
    ans_two = llm_client.answer_with_keywords(
        "Which genre has the highest average rating and which model has the lowest RMSE?", tools
    )
    assert ans_two.tool is None and "don't have that information" in ans_two.text


def test_verify_grounded_answer_blocks_invented_rounded_and_memory_numbers():
    tool_res = {
        "available": True,
        "source": "MovieLens 100K",
        "genres": [{"genre": "Film-Noir", "movies": 24, "ratings": 1733, "mean_rating": 3.92}],
    }
    fallback = "Film-Noir has 24 movies and 1,733 ratings, with an average rating of 3.92."

    # Exact numbers from tool_result -> passes
    txt, ok = verify_grounded_answer(
        "Film-Noir leads with an average rating of 3.92 across 1,733 ratings (24 movies).",
        tool_res,
        fallback,
    )
    assert ok is True and "3.92" in txt

    # Arbitrarily rounded or invented number (3.95 or ~1,700) -> blocked!
    txt, ok = verify_grounded_answer(
        "Film-Noir leads with an average rating of 3.95 across 1,700 ratings.",
        tool_res,
        fallback,
    )
    assert ok is False and txt == fallback

    # Derived/mixed arithmetic number not in tool JSON (1733 - 24 = 1709) -> blocked!
    txt, ok = verify_grounded_answer(
        "Film-Noir has 1,709 more ratings than movies.",
        tool_res,
        fallback,
    )
    assert ok is False and txt == fallback

    # Unavailable tool -> LLM answering from memory with a year/number is blocked!
    unavail = {"available": False, "reason": "The model comparison is not available yet."}
    txt, ok = verify_grounded_answer(
        "Item-KNN usually achieves an RMSE of 0.91 on MovieLens.",
        unavail,
        unavail["reason"],
    )
    assert ok is False and txt == unavail["reason"]


def test_cold_start_genre_recommendations(ratings, items):
    train, _, _ = chronological_split(ratings)
    recs = get_cold_start_genre_recommendations(["Action", "Drama"], items_df=items, ratings_df=train, k=5)
    assert not recs.empty
    assert len(recs) <= 5
    assert list(recs.columns) == ["movie_id", "title", "release_year", "genres", "score", "explanation"]
    assert recs["score"].is_monotonic_decreasing


def test_enrich_recommendations_resolves_movie_ids_in_explanations(items):
    from src.app_helpers import enrich_recommendations

    raw = pd.DataFrame({
        "movie_id": [3],
        "score": [4.5],
        "explanation": ["Because you rated Movie #1 (rated 5/5) and Movie #999 (rated 4/5)."],
    })
    enriched = enrich_recommendations(raw, items_df=items, model_name="item_knn")
    title_1 = items.loc[items["movie_id"] == 1, "title"].iloc[0]
    expl = enriched["explanation"].iloc[0]
    assert title_1 in expl
    assert "Movie #1 (" not in expl
    assert "Movie #999" in expl  # unknown ID left intact


def test_load_csv_artifact_handles_missing_and_valid(tmp_path):
    df, err = load_csv_artifact(tmp_path / "missing.csv")
    assert df is None and err is not None

    sample = pd.DataFrame({"model": ["popularity"], "RMSE": [1.05]})
    csv_path = tmp_path / "model_comparison.csv"
    sample.to_csv(csv_path, index=False)
    df2, err2 = load_csv_artifact(csv_path)
    assert err2 is None and len(df2) == 1


def test_format_assistant_mode_respects_from_gemini_fallback():
    from src.app_helpers import format_assistant_mode

    assert format_assistant_mode(True, "AIza-fake", "gemini-2.5-flash") == "gemini (gemini-2.5-flash)"
    assert (
        format_assistant_mode(False, "AIza-fake", "gemini-2.5-flash")
        == "deterministic_keyword_router (gemini fallback)"
    )
    assert format_assistant_mode(False, None, "gemini-2.5-flash") == "deterministic_keyword_router"
