"""The Audience Segments page, run with Streamlit's test tool on the saved segments."""
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.clustering import RARE_GENRE, genre_profile, liked_genres, load_cluster_model, segment_movies

PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "3_Audience_Segments.py"


def test_genre_profile_matches_the_segment_name():
    model = load_cluster_model()
    for cluster, name in model.names_.items():
        table = genre_profile(model, cluster)
        assert name == " & ".join(table["genre"].head(2)) + " viewers"
        assert (table["all_users"] >= RARE_GENRE).all()


def test_liked_genres_follow_the_stars():
    model = load_cluster_model()
    only = {g: model.genres_.index[(model.genres_[g] == 1) & (model.genres_.sum(axis=1) == 1)][0] for g in ("Drama", "Horror")}
    assert liked_genres(model, {only["Drama"]: 5, only["Horror"]: 2}) == ["Drama", "Horror"]
    assert liked_genres(model, {only["Drama"]: 5, only["Horror"]: 1}) == ["Drama"]


def test_segment_movies_are_the_top_of_the_segment():
    model = load_cluster_model()
    best = segment_movies(model, 0, 3)
    assert best == model.scores_[0].nlargest(3).index.tolist()


@pytest.fixture
def page():
    if not (config.ML100K_DIR / "u.data").exists():
        pytest.skip("needs the MovieLens files, which are not in Git")
    app = AppTest.from_file(str(PAGE), default_timeout=120).run()
    assert not app.exception
    return app


def test_page_shows_every_segment(page):
    assert {s.value for s in page.subheader} == set(load_cluster_model().names_.values())


def test_rated_movies_lead_to_a_segment_and_movies(page):
    page.multiselect[0].set_value([50, 172, 181]).run()  # the three Star Wars movies, 4 stars each
    assert not page.exception
    assert "Sci-Fi" in page.success[0].value
    movies = page.dataframe[0].value
    assert len(movies) == 10 and not movies["Movie"].str.startswith("Star Wars").any()


def test_stars_change_the_segment(page):
    page.multiselect[0].set_value([50, 172, 318]).run()  # two Star Wars movies and Schindler's List
    page.slider(key="segment_rating_50").set_value(1)
    page.slider(key="segment_rating_172").set_value(1)
    page.slider(key="segment_rating_318").set_value(5).run()
    assert not page.exception and "Drama" in page.success[0].value


def test_only_disliked_movies_give_no_segment(page):
    page.multiselect[0].set_value([50, 172, 181]).run()
    for movie, stars in {50: 1, 172: 1, 181: 2}.items():
        page.slider(key=f"segment_rating_{movie}").set_value(stars)
    page.run()
    assert not page.exception and not page.success and not page.dataframe
    assert "Add a movie that you enjoyed" in page.warning[0].value


def test_genres_can_be_picked_instead(page):
    page.radio[0].set_value("Pick genres").run()
    assert not page.exception and "Sci-Fi" in page.success[0].value
    page.multiselect[0].set_value([]).run()
    assert not page.exception and not page.success  # nothing chosen: a hint and no error


def test_pages_find_the_app_package_under_streamlit_run(tmp_path):
    """`streamlit run app/app.py` puts app/ itself on the path, where app.py could hide the package."""
    root = PAGE.parents[2]
    code = f"import sys; sys.path.insert(0, {str(root / 'app')!r}); sys.path.insert(0, {str(root)!r}); import app; assert hasattr(app, '__path__')"
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
