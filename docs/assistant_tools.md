# Smart Assistant: tools and file formats

The assistant never produces a number itself. It calls one of the tools in `src/assistant.py`, and the answer quotes the result. If the information does not exist, the tool returns `available: False` with the reason.

## Tools

| Tool | What it returns | Source |
|---|---|---|
| `dataset_stats()` | Number of ratings, users and movies, sparsity, dates, average rating | MovieLens 100K |
| `genre_stats(genre)` | Movies, ratings and average rating per genre | MovieLens 100K |
| `top_movies(genre, year, n, min_ratings, sort_by)` | Best rated or most rated movies | MovieLens 100K |
| `movie_info(title)` | Year, genres, number of ratings and average rating | MovieLens 100K |
| `model_metrics(model, metric)` | Scores of the models and the best one for a metric | `results/model_comparison.csv` |
| `cluster_profile(cluster)` | One audience segment or all of them | `results/cluster_profiles.csv` |
| `data_splits()` | Ratings and users in the train, validation and test sets | `results/facts.json` |
| `compare_models(model_a, model_b, metric)` | Whether the difference between two models is statistically significant | `results/facts.json` |
| `recommend(user_id, liked, n)` | Movies for a MovieLens user, or for someone who likes the given titles | `artifacts/hybrid.joblib` |

`results/facts.json` is written by `python scripts/build_facts.py` from the split files and the result tables. Run it again when one of these tables changes; a test fails if it is out of date. The result of `compare_models` and `recommend` is shown in a fixed sentence and Gemini does not rephrase it. A personal explanation for each recommended movie is on the Recommend page.

## Files from other roles

A tool answers "not available yet" while its file does not exist. No code change is needed when the file arrives.

**Role 5, `results/model_comparison.csv` (available):** one row per model. The first column is `model`, followed by one numeric column per metric, named as in the README table.

```
model,RMSE,MAE,NDCG@10,Precision@10,Coverage
```

**Role 4, `results/cluster_profiles.csv` (available):** one row per cluster. Other columns are welcome and are shown as they are.

```
cluster,name,size,mean_rating,top_genres
```

## With Gemini

`ask_assistant(question, tools)` in `src/llm_client.py` works in three steps:

1. Gemini must choose a tool or `cannot_answer`. It cannot reply freely.
2. Our code runs the tool. If the information does not exist, the user is told so directly and Gemini is not asked to write anything.
3. Gemini writes a short reply from the result. Every number in the reply must be in the result, otherwise a fixed template replaces it. When the result has several rows, each number must also belong to the last movie, genre, model or segment named before it, so swapped numbers are caught.

The checks cannot catch everything. A comparison in words can still be wrong ("A is rated higher than B"), and two numbers of the same movie can be confused. Two questions in `scripts/verify_assistant.py` test comparisons with Gemini. The app therefore shows the tool result under every answer.

**Setup:** put `GEMINI_API_KEY` in `.streamlit/secrets.toml` or in the app's Secrets. Never commit it. The default model is `gemini-3.5-flash-lite`; set `GEMINI_MODEL` to use another one. The question is sent to Google, together with the tool result.

## Keyword fallback

`answer_with_keywords(question, tools)` in `src/llm_client.py` works without an API key, and is also used when Gemini fails. It chooses a tool from the words of the question. If a word is not understood it refuses, because a partly understood question would get a correct number for the wrong question. For example, "How many users are from Egypt?" is refused and is not answered with the total number of users.

## Try it

```python
from src.assistant import AssistantTools
from src.llm_client import ask_assistant

tools = AssistantTools.load()
answer = ask_assistant("What are the top 5 comedy movies?", tools)
print(answer.text)
print(answer.tool, answer.arguments)  # the evidence behind the answer
```
