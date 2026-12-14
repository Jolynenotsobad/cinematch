"""Smoke tests for all 8 Streamlit pages, launch-mode sys.path safety, and key interactive flows (Role 6)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src import config

APP_DIR = config.ROOT / "app"
ALL_APP_FILES = [APP_DIR / "app.py", APP_DIR / "_shared.py", *sorted((APP_DIR / "pages").glob("*.py"))]
ALL_PAGE_FILES = [APP_DIR / "app.py", *sorted((APP_DIR / "pages").glob("*.py"))]


def _extract_root_prefix(page: Path) -> str:
    lines: list[str] = []
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith(("import pandas", "import numpy", "import plotly", "import streamlit", "from app.")):
            break
        if line.startswith("from __future__"):
            continue
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("mode", ["streamlit_run", "python_m_streamlit"])
def test_all_app_pages_resolve_app_package_under_both_launch_modes(mode: str):
    """Ensure both `streamlit run app/app.py` and `python -m streamlit run app/app.py` resolve `app` as a package."""
    repo = str(config.ROOT.resolve())
    app_folder = str(APP_DIR.resolve())

    for page in ALL_APP_FILES:
        setup_src = _extract_root_prefix(page)
        init_paths = [app_folder] if mode == "streamlit_run" else [app_folder, repo]
        code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"__file__ = {str(page.resolve())!r}\n"
            f"sys.path[:] = {init_paths!r} + [p for p in sys.path if Path(p or '.').resolve() not in {{Path({repo!r}).resolve(), Path({app_folder!r}).resolve()}}]\n"
            f"{setup_src}\n"
            "assert sys.path[0] == str(Path(ROOT)), f'Expected ROOT at sys.path[0], got {{sys.path[:2]}}'\n"
            "import app\n"
            "import app._shared\n"
            "assert hasattr(app, '__path__')\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, f"{page.name} failed ({mode}):\n{proc.stderr}"


def _require_movielens_and_app_test():
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    if not (config.ML100K_DIR / "u.data").exists():
        pytest.skip("MovieLens 100K raw files are not present in CI")
    return app_test


def test_all_eight_pages_render_without_exception():
    """Render app/app.py and all 7 subpages cleanly via Streamlit AppTest."""
    app_test = _require_movielens_and_app_test()
    for page in ALL_PAGE_FILES:
        at = app_test.from_file(str(page), default_timeout=120).run()
        assert not at.exception, f"{page.name} raised an exception: {at.exception}"


def test_interactive_recommend_whatif_and_assistant_smoke():
    """Verify primary interactive widgets on Recommend, What-If, and Assistant pages."""
    app_test = _require_movielens_and_app_test()

    # Recommend page: Existing User mode + switching to Cold-Start Genres
    rec_at = app_test.from_file(str(APP_DIR / "pages" / "2_Recommend.py"), default_timeout=120).run()
    assert not rec_at.exception
    assert rec_at.dataframe and not rec_at.dataframe[0].value.empty
    rec_at.radio[0].set_value("Cold-Start (Favorite Genres)").run()
    assert not rec_at.exception
    assert rec_at.dataframe and not rec_at.dataframe[0].value.empty

    # What-If page: Original vs Modified tables + non-causation caveat visible
    wi_at = app_test.from_file(str(APP_DIR / "pages" / "5_What_If.py"), default_timeout=120).run()
    assert not wi_at.exception
    assert len(wi_at.dataframe) >= 2
    texts = " ".join(c.value for c in (*wi_at.caption, *wi_at.info, *wi_at.warning))
    assert "causation" in texts.lower()

    # Smart Assistant page: sample question produces grounded reply + evidence JSON
    asst_at = app_test.from_file(str(APP_DIR / "pages" / "6_Assistant.py"), default_timeout=120).run()
    assert not asst_at.exception
    ndcg_btn = next(b for b in asst_at.button if "NDCG@10" in b.label)
    ndcg_btn.click().run()
    assert not asst_at.exception
    assert len(asst_at.chat_message) >= 2
