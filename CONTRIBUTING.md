# Contributing to CineMatch

## Workflow
1. Create a branch from `main`: `role2/item-knn`, `role6/app-skeleton`, `fix/split-bug` ...
2. Commit small and often with imperative messages (`Add item-KNN with shrinkage`).
3. Open a pull request using the template. Someone else must review it. Squash and merge.
4. `main` redeploys the live app automatically, so only merge reviewed, tested code.

## Rules
- **Seed:** always use `config.SEED` (42).
- **No leakage:** means, similarities, scalers, clusters and popularity are computed on **train only**. Tune on validation; touch the test set once, at the end.
- **Interface:** every model subclasses `BaseRecommender` (`fit`, `predict`, `recommend`, `recommend_for_profile`) and uses original MovieLens IDs outside the class.
- **Notebooks:** one owner per notebook, committed with outputs, and runnable top to bottom. Reusable logic goes in `src/`, never copy-pasted between notebooks.
- **Never commit:** raw data, API keys, `.streamlit/secrets.toml`, `.env`, files over 20 MB.
- **Tests:** add a test for new `src/` code; use the synthetic fixture in `tests/conftest.py`, not the real dataset.
- **Style:** snake_case, type hints and short docstrings on public functions.

## Decisions
Project-wide choices (split, metrics, K values, library versions) are fixed in the team playbook, section 10. To change one, open an issue titled *Decision change* and get agreement from the team.
