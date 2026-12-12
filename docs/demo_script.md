# Recorded Demo Script (3–5 Minutes) — CineMatch

**Target Duration:** 4 minutes (strictly within 3–5 minutes)  
**Environment:** Record directly on the **live public Streamlit Community Cloud URL** (open it 10 minutes early so caches are warm).

---

## Shot-by-Shot Walkthrough

### 0:00 – 0:30 | Problem & Overview (`app/app.py`)
- Show the CineMatch home screen and live URL in the browser bar.
- Briefly state the goal: end-to-end Movie Recommendation & Audience Mining on **MovieLens 100K** (100,000 ratings, 943 users, 1,682 movies, 93.7% sparsity) using a leak-free per-user chronological 70/10/20 split.
- Point to the **Model Registry Status** table showing all real trained models loaded from `artifacts/`.

### 0:30 – 1:05 | Interactive EDA (`1_Overview_EDA`)
- Highlight the skewed rating distribution (motivating mean-centering & relevance ≥ 4), user activity inequality, genre volume vs. average rating, and the long-tail popularity scatter.

### 1:05 – 2:00 | Live Recommendations (`2_Recommend`)
- **Existing User Mode:** Select a user (e.g., User #1), show their training history, select the best collaborative/hybrid model, and show Top-10 recommendations with scores and explanations.
- **Cold-Start Mode:** Switch to *Cold-Start (Favorite Genres)*, pick 2 genres (e.g., `Sci-Fi`, `Thriller`), and show instant cold-start recommendations.

### 2:00 – 2:35 | Audience Segments (`3_Audience_Segments`)
- Show the discovered user clusters table and 2D PCA scatter plot.
- Briefly describe two contrasting segments and how clustering helps cold-start users.

### 2:35 – 3:05 | Model Comparison (`4_Model_Comparison`)
- Show the final test comparison table (`RMSE`, `NDCG@10`, `Precision@10`, `Coverage`) and the interactive comparison bar charts.
- Explain which model won on rating prediction vs. ranking and why beyond-accuracy metrics matter.

### 3:05 – 3:45 | Bonus Task 2: What-If Simulator (`5_What_If`)
- Change a user's ratings (or add 5-star Sci-Fi movies), show Original vs. Modified Top-K lists, `Jaccard@K` overlap, and the genre-mix shift chart.
- Explicitly state the caveat: **the simulator shows model sensitivity, not causation**.

### 3:45 – 4:20 | Bonus Task 1: Smart Data Mining Assistant (`6_Assistant`)
- Ask a grounded question (e.g., *"Which model has the best NDCG@10?"* or *"What is the most common genre?"*).
- Expand **View grounded tool evidence** to show the answer came from real project artifacts, not hallucinated numbers.

### 4:20 – 4:45 | Limitations & Wrap-Up (`7_About`)
- Briefly mention key limitations (1997–1998 explicit ratings, coarse genres, offline-only evaluation) and our top prioritized future improvement.
- Thank the viewers and show the GitHub repository link.
