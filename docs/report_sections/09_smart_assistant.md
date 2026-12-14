# 9. Smart Data Mining Assistant (Bonus)

## 9.1 Goal

The assistant answers questions about the dataset, the movies, the audience segments and the model results in plain language. A language model can invent numbers, so ours never produces one itself: every number comes from a function that reads the project's data, and the app shows that function's result under the answer.

## 9.2 How it works

There are nine tools in `src/assistant.py`: dataset statistics, genre statistics, top movies, information about one movie, model scores, significance of a difference between two models, size of the splits, audience segments, and movie recommendations. The significance results and split sizes come from `results/facts.json`, which `scripts/build_facts.py` collects from the result tables. Recommendations come from the saved hybrid model.

1. Gemini reads the question and must choose a tool or refuse. It cannot reply freely at this step.
2. Our code runs the tool. If the information does not exist, we tell the user directly.
3. Gemini writes a short reply from the result, and our code checks the reply before it is shown.

Without an API key, or when Gemini fails, a keyword version chooses the tool from the words of the question and fills a fixed sentence. The app therefore works without any external service.

## 9.3 How we limit wrong answers

| Risk | What we do |
|---|---|
| Invented number | Every number in the reply must be in the tool's result, otherwise the fixed sentence is shown |
| Numbers swapped between two movies, genres, models or segments | Each number must belong to the last name written before it |
| Wrong comparison in words, such as "A is better than B" | Significance and recommendations are shown in a fixed sentence that Gemini cannot rephrase |
| One model's name inside another's, such as "Content" in "Hybrid Recommender (CF + Content)" | The main name is checked before the part in brackets, and an unclear name is refused |
| Question outside the data, such as "Who directed Toy Story?" | The assistant refuses |
| Question only partly understood by the keyword version | It refuses. "How many users are from Egypt?" is not answered with the total number of users |
| Best rated movie with very few ratings | `top_movies` uses movies with at least 50 ratings by default |

## 9.4 Verification

`scripts/verify_assistant.py` asks fixed questions and compares the answers with values computed without the assistant's tools. A wrong tool therefore cannot confirm itself. Gemini (`gemini-3.5-flash-lite`) answers 16 of 16 correctly, and the keyword version 14 of 14. The two extra questions compare two items, which only Gemini can do. Examples from Gemini:

| Question | Answer | Checked value |
|---|---|---|
| How sparse is the matrix? | 93.7% | 93.7 |
| Which genre has the highest average rating? | Film-Noir, 3.92 | Film-Noir, 3.92 |
| Which is rated higher, The Godfather or Toy Story? | The Godfather 4.28, Toy Story 3.88 | 4.28, 3.88 |
| Tell me about The Godfather | Rated 4.28 by 413 users | 4.28, 413 |
| Which model has the best RMSE? | Matrix Factorization, 0.9683 | Matrix Factorization, 0.9683 |
| How many ratings are in the test set? | 20,000 | 20,000 |
| Which segment is the largest? | Drama & Romance viewers, 332 users | Drama & Romance viewers, 332 |
| Who directed Toy Story? | Refused | Not in the dataset |

The full table is in `docs/assistant_verification.md`, which also states who answered each question. Testing with the real service found problems that the tests with a simulated reply had missed:

- The number check failed on every question about the dataset totals, so the keyword version answered instead.
- Gemini refused questions such as "Which cluster rates highest?", because the description of the segments tool was too short.
- "How many ratings are in the test set?" was answered with the size of the whole dataset. The number was real but belonged to another question, so no check caught it. The assistant now has a tool for the splits.
- Once Gemini wrote the name of its refusal tool instead of a sentence. This is now shown as a normal refusal.

All four are fixed, and all but the second have a test.

## 9.5 Limitations

- The checks cover numbers, not meaning. A reply such as "A is rated higher than B" can still be wrong when both numbers are right, and a correct number can answer a different question, as with the test set above.
- The keyword version understands simple questions only. It cannot compare two items or find a segment by its name.
- With Gemini, the question and the tool's result are sent to Google. The result contains statistics and movie titles, never the ratings of one user. Users in MovieLens are anonymous numbers.
- Answers can change slightly from one run to the next, and Gemini can still refuse a question that the data could answer.
- With only a few liked movies, the hybrid model leans on movies that most people rate highly, so the suggestions for different titles look alike.
- When Google's service is busy, the keyword version answers instead, with simpler sentences.
- Sixteen questions show that the main paths work. They do not measure accuracy on every possible question.
