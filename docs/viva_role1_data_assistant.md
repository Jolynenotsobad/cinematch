# Role 1: summary and viva questions

**Owner:** Role 1 (Data, EDA and Smart Assistant)

## One-page summary for the team

**Data.** MovieLens 100K has 100,000 ratings from 943 users on 1,682 movies, from September 1997 to April 1998. It is clean: no duplicates, no invalid ratings and one movie without a date. We removed no rating.

**Split.** We sort each user's ratings by time and use the oldest 70% for train, the next 10% for validation and the newest 20% for test. Everybody uses the same files.

**What the data told us**

| Finding | What we did about it |
|---|---|
| The top 10% of movies hold 42.7% of the ratings | Report coverage next to accuracy |
| 333 movies have fewer than 5 ratings | Shrinkage and the Bayesian weighted rating |
| User averages go from 1.49 to 4.87 | Mean-centering and the bias baseline |
| 93.7% of the matrix is empty | Matrix factorization and fallbacks |
| 49.5% of movies have a single genre | Add the release decade and break ties by popularity |
| The average falls from 3.60 in train to 3.33 in test | Expect predictions on test that are a little too high |

**Assistant.** Gemini chooses a function, our code computes the answer, and Gemini writes the sentence. We check every number in it. Without an API key, a keyword version gives the answers.

## Questions from the playbook

**Why a chronological split?**
A real system knows only the past when it recommends. A random split would let the model learn from later ratings of the same user, and the scores would look too good.

**Why keep the heavy users?**
42 users are far above the others, and they hold 17.3% of the ratings. They are real people and not errors. Without them, movie averages hardly change (correlation 0.988), but 105 movies would lose all their ratings. Mean-centering and per-user metrics keep them from dominating.

**What does the long tail mean for the recommenders?**
Models learn mostly from popular movies and tend to recommend them again. An average of one or two ratings is also not reliable: all 10 movies with a perfect 5.0 have three ratings or fewer.

**Why must statistics be computed on train only?**
If a mean or a scaler uses test ratings, information from the answers enters the model. The test score would then not show how the model works on new data.

**How do you stop the assistant from inventing numbers?**
Gemini cannot answer freely. It must choose one of our tools or refuse. Our code computes the result, and every number in Gemini's sentence must be in that result. With several movies or models, each number must also belong to the last name written before it. If a check fails, a fixed sentence is shown.

## Likely follow-up questions

**Is the split really about long-term taste?**
Only partly. 67.7% of the users gave all their ratings within one day, so for them it separates the start and the end of one session. This is a limit of the dataset.

**75.8% of ratings share a second with another one. How do you order them?**
Their real order is unknown. We break ties by movie ID, so everyone gets the same split. It is a convention and has no meaning for taste.

**Why is the average lower in test?**
Mostly because of which movies are rated. The movies that users rate last have a lower average overall (3.34) than the ones they rate first (3.60).

**Why not use age and gender in the models?**
They say little about ratings: men and women rate almost the same. They are used only to describe the audience segments.

**What can still go wrong with the assistant?**
A real number can answer the wrong question. This happened: "How many ratings are in the test set?" was once answered with the size of the whole dataset, and no number check can see that. We found it by testing with the real service and added a tool for the split sizes. A wrong comparison in words is also possible, so the app shows the evidence under every answer.

**What is sent to Google?**
The question and the result of the tool. The API key is stored in the app's secrets and never in Git.

**What happens if Gemini is down?**
The keyword version answers with the same tools and fixed sentences. It understands simple questions only and refuses the rest.

**How did you check the assistant?**
`scripts/verify_assistant.py` asks fixed questions and compares the answers with values computed without the assistant's tools. A wrong tool therefore cannot confirm itself.
