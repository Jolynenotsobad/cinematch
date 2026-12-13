# Assistant verification

Written by `python scripts/verify_assistant.py`. The expected values are computed from the raw MovieLens files, the train split and the cluster of every user, without using the assistant's tools.

**Answers from:** Gemini (gemini-3.5-flash-lite), with the keyword fallback if a request fails

| Question | Assistant's answer | Expected | Match | Answered by |
|---|---|---|---|---|
| How many users are in the dataset? | There are 943 users in the dataset. | 943 | ✓ | Gemini |
| How sparse is the matrix? | The sparsity of the matrix is 93.7%. | 93.7 | ✓ | Gemini |
| What is the most common genre? | Drama has 725 movies, Comedy has 505 movies, Action has 251 movies, and Thriller has 251 movies. | Drama, 725 | ✓ | Gemini |
| Which genre has the highest average rating? | Film-Noir has the highest average rating of 3.92. | Film-Noir, 3.92 | ✓ | Gemini |
| What is the best comedy movie? | Based on the dataset, the top comedy movie is Close Shave, A (1995) with a mean rating of 4.49, followed by The Wrong Trousers, The (1993) with 4.47, and North by Northwest (1959) with 4.28. | Close Shave, A (1995), 4.49 | ✓ | Gemini |
| Tell me about The Godfather | The Godfather (1972) has a mean rating of 4.28 and received 413 ratings in the MovieLens 100K dataset. Its associated genres are Action, Crime, and Drama. | 4.28, 413 | ✓ | Gemini |
| Who directed Toy Story? | I don't have that information. | don't have that information | ✓ | Gemini |
| How many users are from Egypt? | I don't have that information. | don't have that information | ✓ | Gemini |
| Compare the number of movies in Drama and Comedy. Start with Drama. | Drama: 725 movies Comedy: 505 movies | Drama, 725, Comedy, 505 | ✓ | Gemini |
| Which is rated higher, The Godfather or Toy Story? Name the higher one first, with both averages. | * The Godfather, 4.28 * Toy Story, 3.88 | Godfather, 4.28, Toy Story, 3.88 | ✓ | Gemini |
| Which model has the best NDCG@10? | The model comparison is not available yet. | not available yet | ✓ | Gemini |
| Which cluster rates highest? | Drama & Romance viewers: 3.7 Adventure & Sci-Fi viewers: 3.68 Animation & Children's viewers: 3.59 Mystery & Horror viewers: 3.54 | Drama & Romance viewers, 3.7 | ✓ | Gemini |
| Which segment is the largest? | Drama & Romance viewers has 332 users, making it the largest segment. | Drama & Romance viewers, 332 | ✓ | Gemini |

The questions marked "don't have that information" are outside the dataset, so the correct behaviour is to refuse.
