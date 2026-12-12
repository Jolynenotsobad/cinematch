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

`recommend` and `explain_recommendation` are added when the trained models are in `artifacts/`.

## Files needed from other roles

The last two tools answer "not available yet" until these files exist. No code change is needed when they arrive.

**Role 5, `results/model_comparison.csv`:** one row per model. The first column is `model`, followed by one numeric column per metric, named as in the README table.

```
model,RMSE,MAE,NDCG@10,Precision@10,Coverage
```

**Role 4, `results/cluster_profiles.csv`:** one row per cluster. Other columns are welcome and are shown as they are.

```
cluster,name,size,mean_rating,top_genres
```

## Keyword fallback

`answer_with_keywords(question, tools)` in `src/llm_client.py` works without an API key. It chooses a tool from the words of the question. If a word is not understood it refuses, because a partly understood question would get a correct number for the wrong question. For example, "How many users are from Egypt?" is refused and is not answered with the total number of users.

## Try it

```python
from src.assistant import AssistantTools
from src.llm_client import answer_with_keywords

tools = AssistantTools.load()
answer = answer_with_keywords("What are the top 5 comedy movies?", tools)
print(answer.text)
print(answer.tool, answer.arguments)  # the evidence behind the answer
```
