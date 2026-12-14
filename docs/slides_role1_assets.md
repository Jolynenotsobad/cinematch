# Role 1: slide assets

**Owner:** Role 1 (Data, EDA and Smart Assistant)
**Slides in `docs/CineMatch_Slides.pdf`:** 2 (Data and EDA), 3 (Split), 10 (Bonus 1), 11 (Demo)

## Slide 2: the data

**Message:** a few popular movies and a few active users hold most of the data.

| Figure | Say |
|---|---|
| `docs/figures/eda/03_ratings_per_movie.png` | The top 10% of movies hold 42.7% of the ratings. 333 movies have fewer than 5. |
| `docs/figures/eda/15_rating_drift.png` | Users rate their favourites first. The average falls from 3.60 in train to 3.33 in test, so every model predicts a little too high on test. |
| `docs/figures/eda/04_sparsity.png` (backup) | 93.7% of the matrix is empty. |
| `docs/figures/eda/11_popularity_vs_quality.png` (backup) | All 10 movies with a perfect average have three ratings or fewer. |

## Slide 3: the split

**Message:** the model sees only the past.

Each user's ratings are sorted by time: oldest 70% train (69,963), next 10% validation (10,037), newest 20% test (20,000). No (user, movie) pair is in two parts.

## Slide 10: the assistant

The current slide shows the assistant in two lines. We suggest a slide of its own, because it is a bonus task.

**Title:** The assistant never invents a number
**Figure:** `docs/figures/assistant/01_how_it_works.png`

- Gemini chooses a tool. Our code computes the answer. Gemini only writes the sentence.
- Every number in the sentence is checked against the result. If it is not there, a fixed sentence is shown.
- It refuses questions outside the data, such as "Who directed Toy Story?".
- Verified on fixed questions with the real Gemini service. The table is in `docs/assistant_verification.md`.

## Slide 11: demo questions

1. "Which model has the best RMSE?" Open the evidence under the answer.
2. "Which segment is the largest?" Shows that it also reads the audience results.
3. "Who directed Toy Story?" Shows that it refuses.

Ask one question before the recording starts, so the app is awake.
