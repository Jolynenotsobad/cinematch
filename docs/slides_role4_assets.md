# Role 4: slide assets

**Owner:** Role 4 (Audience Mining)
**Slides in `docs/CineMatch_Slides.pdf`:** 6 (Audience mining), 8 (Cold start), 11 (Demo)

## Slide 6: the audience

**Message:** four groups of taste that overlap. They describe the audience and make lists more varied.

| Figure | Say |
|---|---|
| `docs/figures/clustering/05_genre_profile.png` | Each group watches some genres more than the average user. Mystery & Horror viewers watch twice the usual share of Mystery. |
| `docs/figures/clustering/03_clusters_pca.png` | The groups touch each other. Taste changes gradually. |
| `docs/figures/clustering/01_compare_k.png` (backup) | Why four groups. |
| `docs/figures/clustering/06_cluster_knn.png` (backup) | Searching neighbours inside a group is faster but less accurate. |

| Group | Users | Average rating |
|---|---|---|
| Mystery & Horror | 221 | 3.54 |
| Drama & Romance | 332 | 3.70 |
| Animation & Children's | 235 | 3.59 |
| Adventure & Sci-Fi | 155 | 3.68 |

**Please correct on the slide**

- The clustering uses **21 features**, not 24: three about how the user rates (number of ratings, average, spread) and 18 genre shares.
- K-Means was **compared** with Ward and not "validated" by it. The two agree only partly (ARI 0.33).
- The result of the cluster model on the test set (NDCG@10 0.0904) is **not significantly better** than the popularity baseline (0.0866, interval -0.0029 to +0.0105). Say "level with popularity, and more varied".

## Slide 11: demo

1. Open **Audience Segments** and show the four cards.
2. Open **Find your segment** and rate three Action movies with 1 star — *Air Force One (1997)*, *Raiders of the Lost Ark (1981)*, and *Independence Day (ID4) (1996)* — and one pure Drama with 5 stars — *The Shawshank Redemption (1994)* (avoid Crime/Drama hybrids like *Fargo* or *The Godfather*, which pull toward *Mystery & Horror*). Verified on `artifacts/cluster_cold_start.joblib`: the page assigns **Cluster 1 — Drama & Romance viewers**, because liked movies count more.
3. Say that the groups overlap and that a name describes a tendency.
