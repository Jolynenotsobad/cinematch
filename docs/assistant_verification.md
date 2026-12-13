# Assistant verification

Written by `python scripts/verify_assistant.py`. The expected values are computed from the raw MovieLens files, the train split and the cluster of every user, without using the assistant's tools.

**Answers from:** the keyword fallback (no API key was set)

| Question | Assistant's answer | Expected | Match |
|---|---|---|---|
| How many users are in the dataset? | The dataset has 943 users. | 943 | ✓ |
| How sparse is the matrix? | The user-movie matrix is 93.7% empty (100,000 ratings from 943 users on 1,682 movies). | 93.7 | ✓ |
| What is the most common genre? | Drama is the most common genre, with 725 movies. Comedy is second with 505. | Drama, 725 | ✓ |
| Which genre has the highest average rating? | Film-Noir has the highest average rating: 3.92 over 1,733 ratings. | Film-Noir, 3.92 | ✓ |
| What is the best comedy movie? | Best rated Comedy movies (with at least 50 ratings): 1. Close Shave, A (1995): 4.49 from 112 ratings | Close Shave, A (1995), 4.49 | ✓ |
| Tell me about The Godfather | Godfather, The (1972) (Action, Crime, Drama) is rated 4.28 out of 5 by 413 users. | 4.28, 413 | ✓ |
| Who directed Toy Story? | I don't have that information. | don't have that information | ✓ |
| How many users are from Egypt? | I don't have that information. | don't have that information | ✓ |
| Which model has the best NDCG@10? | The model comparison is not available yet. | not available yet | ✓ |
| Which cluster rates highest? | Cluster 1 (Drama & Romance viewers) has the highest average rating: 3.7. | Drama & Romance viewers, 3.7 | ✓ |
| Which segment is the largest? | Cluster 1 (Drama & Romance viewers) has the highest number of users: 332. | Drama & Romance viewers, 332 | ✓ |

The questions marked "don't have that information" are outside the dataset, so the correct behaviour is to refuse.
