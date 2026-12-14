# Recorded Demo Script (3–5 Minutes) — CineMatch

**Target Duration:** 4 minutes (strictly within 3–5 minutes)  
**Environment:** Record directly on the **live public Streamlit Community Cloud URL** (open it 10–15 minutes early so caches are warm).

---

## Shot-by-Shot Walkthrough

### 0:00 – 0:30 | Problem & Overview (`app/app.py`)
- Show the CineMatch home screen and live URL in the browser bar.
- State the goal: end-to-end Movie Recommendation & Audience Mining on **MovieLens 100K** (`100,000` ratings, `943` users, `1,682` movies, `93.7%` sparsity) using a leak-free per-user chronological 70/10/20 split (`seed = 42`).
- Point to the **Model Registry Status** table showing all `9 / 9` verified models loaded from `artifacts/`.

### 0:30 – 1:05 | Interactive EDA (`1_Overview_EDA`)
- Highlight the skewed rating distribution (`mean = 3.53`, `55.4% >= 4`), user activity inequality, genre volume vs. average rating, and long-tail popularity skew (top `10%` of movies hold `42.7%` of ratings).

### 1:05 – 2:00 | Live Recommendations (`2_Recommend`)
- **Existing User Mode:** Select User `#1` or `#196`, show their fit history, keep the winning `Hybrid Recommender (Item-KNN + Content, alpha=0.2)` selected, and show Top-10 unseen recommendations with resolved titles in *Why Recommended*.
- **Cold-Start Mode:** Switch to *Cold-Start (Favorite Genres)*, pick `Sci-Fi` + `Thriller`, and show instant cold-start picks.

### 2:00 – 2:35 | Audience Segments (`3_Audience_Segments`)
- Show the 4 persona cards on **The segments**, switch to **Compare them** for the over-representation chart + 2D PCA projection (`4` overlapping clusters), and show **Find your segment** (e.g., 3 low Action ratings + 1 high Drama rating -> *Drama & Romance viewers*, noting segments overlap as tendencies).

### 2:35 – 3:05 | Model Comparison (`4_Model_Comparison`)
- Show the held-out test table (`906` evaluated users, `20,000` test ratings), interactive metric bar charts (`Matrix Factorization` best RMSE `0.9683`; `Hybrid` best personalized NDCG@10 `0.0802` with `21.34%` coverage), and paired statistical significance table (`p = 0.0020` vs `Content-Based`, `p = 0.0005` vs `Item-KNN`).

### 3:05 – 3:45 | Bonus Task 2: What-If Simulator (`5_What_If`)
- Toggle ratings or shift `Hybrid` CF weight (`α = 0.0 → 1.0`), showing Original vs. Modified Top-K lists, `Jaccard@K` turnover, rank slope chart, and genre-mix shift in `< 250 ms`.
- Explicitly state the caveat: **the simulator shows model sensitivity, not causation**.

### 3:45 – 4:20 | Bonus Task 1: Smart Data Mining Assistant (`6_Assistant`)
- Ask grounded questions (*"Which model has the best RMSE?"* and *"Is the hybrid model significantly better than the most rated baseline?"*), open **View grounded tool evidence**, then ask an out-of-scope question (*"Who directed Toy Story?"*) to show deterministic refusal with zero fabricated numbers.

### 4:20 – 4:45 | Limitations & Wrap-Up (`7_About`)
- Mention key limitations (1997–1998 snapshot, explicit-only MNAR ratings, coarse 19-genre metadata, offline-only evaluation) and our top next step (TMDB plot+cast sentence embeddings + pairwise BPR/ALS ranking).
- Thank viewers and point to the GitHub repository & team roster.
