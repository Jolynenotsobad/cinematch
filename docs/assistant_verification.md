# Assistant verification

Written by `python scripts/verify_assistant.py`. The expected values are computed from the raw MovieLens files, the splits, the result tables and the cluster of every user, without using the assistant's tools.

**Answers from:** Gemini (gemini-3.5-flash-lite), with the keyword fallback if a request fails

| Question | Assistant's answer | Expected | Match | Answered by |
|---|---|---|---|---|
| How many users are in the dataset? | There are 943 users in the dataset. | 943 | ✓ | Gemini |
| How sparse is the matrix? | The sparsity of the matrix is 93.7%. | 93.7 | ✓ | Gemini |
| What is the most common genre? | Drama has 725 movies and 39895 ratings, Comedy has 505 movies and 29832 ratings, and Action has 251 movies and 25589 ratings. | Drama, 725 | ✓ | Gemini |
| Which genre has the highest average rating? | Film-Noir: 3.92. | Film-Noir, 3.92 | ✓ | Gemini |
| What is the best comedy movie? | Close Shave, A (1995) has a mean rating of 4.49 with 112 ratings. | Close Shave, A (1995), 4.49 | ✓ | Gemini |
| Tell me about The Godfather | Godfather, The (1972) is a 1972 movie with genres Action, Crime, and Drama. It received a mean rating of 4.28 based on 413 ratings in the MovieLens 100K dataset. | 4.28, 413 | ✓ | Gemini |
| Who directed Toy Story? | I don't have that information. | don't have that information | ✓ | Gemini |
| How many users are from Egypt? | I don't have that information. | don't have that information | ✓ | Gemini |
| Compare the number of movies in Drama and Comedy. Start with Drama. | Drama: 725 movies Comedy: 505 movies | Drama, 725, Comedy, 505 | ✓ | Gemini |
| Which is rated higher, The Godfather or Toy Story? Name the higher one first, with both averages. | The Godfather: 4.28 Toy Story: 3.88 | Godfather, 4.28, Toy Story, 3.88 | ✓ | Gemini |
| Which model has the best NDCG@10? | Most-Rated Baseline (Rating Count) has the highest NDCG@10: 0.091. (For NDCG@10, higher is better.) | Most-Rated Baseline (Rating Count), 0.091 | ✓ | Gemini |
| Which model has the best RMSE? | The model with the best RMSE is Matrix Factorization (Biased SVD) with an RMSE of 0.9683. | Matrix Factorization (Biased SVD), 0.9683 | ✓ | Gemini |
| Is the hybrid model significantly better than the most rated baseline? | On NDCG@10, Hybrid Recommender (CF + Content) scores 0.0802 and Most-Rated Baseline (Rating Count) scores 0.0910. The difference (-0.0108, 95% interval -0.0210 to -0.0006) is statistically significant. | 0.0802, 0.0910, is statistically significant | ✓ | Gemini |
| How many ratings are in the test set? | The test set has 20,000 ratings (20%) from 943 users, with an average of 3.33. | 20,000 | ✓ | Gemini |
| Which cluster rates highest? | Drama & Romance viewers has a mean rating of 3.7. | Drama & Romance viewers, 3.7 | ✓ | Gemini |
| Which segment is the largest? | Drama & Romance viewers is the largest segment with a size of 332. | Drama & Romance viewers, 332 | ✓ | Gemini |

The questions marked "don't have that information" are outside the dataset, so the correct behaviour is to refuse.
