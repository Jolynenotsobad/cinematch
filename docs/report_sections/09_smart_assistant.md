# 9. Smart Data Mining Assistant (Bonus)

## 9.1 Goal

The assistant answers questions about the dataset, the movies, the audience segments and the model results in plain language. A language model can invent numbers, so ours never produces one itself: every number comes from a function that reads the project's data, and the app shows that function's result under the answer.

## 9.2 How it works

There are six tools in `src/assistant.py`: dataset statistics, genre statistics, top movies, information about one movie, model scores and audience segments.

1. Gemini reads the question and must choose a tool or refuse. It cannot reply freely at this step.
2. Our code runs the tool. If the information does not exist, we tell the user directly.
3. Gemini writes a short reply from the result, and our code checks the reply before it is shown.

Without an API key, or when Gemini fails, a keyword version chooses the tool from the words of the question and fills a fixed sentence. The app therefore works without any external service.

## 9.3 How we limit wrong answers

| Risk | What we do |
|---|---|
| Invented number | Every number in the reply must be in the tool's result, otherwise the fixed sentence is shown |
| Numbers swapped between two movies, genres, models or segments | Each number must belong to the last name written before it |
| Question outside the data, such as "Who directed Toy Story?" | The assistant refuses |
| Question only partly understood by the keyword version | It refuses. "How many users are from Egypt?" is not answered with the total number of users |
| Best rated movie with very few ratings | `top_movies` uses movies with at least 50 ratings by default |

## 9.4 Verification

`scripts/verify_assistant.py` asks fixed questions and compares the answers with values computed without the assistant's tools. A wrong tool therefore cannot confirm itself. Gemini (`gemini-3.5-flash-lite`) answers 13 of 13 correctly, and the keyword version 11 of 11. The two extra questions compare two items, which only Gemini can do. Examples from Gemini:

| Question | Answer | Checked value |
|---|---|---|
| How sparse is the matrix? | 93.7% | 93.7 |
| Which genre has the highest average rating? | Film-Noir, 3.92 | Film-Noir, 3.92 |
| Which is rated higher, The Godfather or Toy Story? | The Godfather 4.28, Toy Story 3.88 | 4.28, 3.88 |
| Tell me about The Godfather | Rated 4.28 by 413 users | 4.28, 413 |
| Which segment is the largest? | Drama & Romance viewers, 332 users | Drama & Romance viewers, 332 |
| Who directed Toy Story? | Refused | Not in the dataset |

The full table is in `docs/assistant_verification.md`, which also states who answered each question. Testing with the real service found two problems that the tests with a simulated reply had missed. The number check failed on every question about the dataset totals, so the keyword version answered instead. Gemini also refused questions such as "Which cluster rates highest?", because the description of the segments tool was too short. Both are fixed, and the first one has a test. The question about the best model is answered with "not available yet" until the final model comparison is ready.

## 9.5 Limitations

- The checks cover numbers, not words. A reply such as "A is rated higher than B" can still be wrong when both numbers are right.
- The keyword version understands simple questions only. It cannot compare two items or find a segment by its name.
- With Gemini, the question and the tool's result are sent to Google. The result contains group statistics, never the ratings of one user.
- Gemini can still refuse a question that the data could answer. "What kind of people like horror?" gets no answer, although the segments table has a Mystery & Horror group.
- When Google's service is busy, the keyword version answers instead, with simpler sentences.
- Thirteen questions show that the main paths work. They do not measure accuracy on every possible question.
