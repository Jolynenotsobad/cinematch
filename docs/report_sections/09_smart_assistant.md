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

`scripts/verify_assistant.py` asks fixed questions and compares the answers with values computed without the assistant's tools. A wrong tool therefore cannot confirm itself. The keyword version answers 11 of 11 correctly, for example:

| Question | Answer | Checked value |
|---|---|---|
| How sparse is the matrix? | 93.7% empty | 93.7 |
| Which genre has the highest average rating? | Film-Noir, 3.92 over 1,733 ratings | Film-Noir, 3.92 |
| Tell me about The Godfather | Rated 4.28 by 413 users | 4.28, 413 |
| Which segment is the largest? | Drama & Romance viewers, 332 users | Drama & Romance viewers, 332 |
| Who directed Toy Story? | Refused | Not in the dataset |

The full table is in `docs/assistant_verification.md`, which also states whether the answers came from Gemini or from the keyword version. The question about the best model is answered with "not available yet" until the final model comparison is ready.

## 9.5 Limitations

- The checks cover numbers, not words. A reply such as "A is rated higher than B" can still be wrong when both numbers are right.
- The keyword version understands simple questions only. It cannot compare two items or find a segment by its name.
- With Gemini, the question and the tool's result are sent to Google. The result contains group statistics, never the ratings of one user.
- Eleven questions show that the main paths work. They do not measure accuracy on every possible question.
