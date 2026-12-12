# Deployment Notes — CineMatch (Role 6)

**Owner:** Youssef Gamal (`24100675`) — Role 6: Deployment & Integration Lead  
**Hosting Platform:** Streamlit Community Cloud (Free Tier)  
**Repository:** `https://github.com/Jolynenotsobad/cinematch`

---

## 1. Streamlit Community Cloud Settings

| Setting | Value |
| :--- | :--- |
| **Repository** | `Jolynenotsobad/cinematch` |
| **Branch** | `main` |
| **Main file path** | `app/app.py` |
| **Python version** | `3.11` (configured under **Advanced settings**) |
| **Dependencies** | `requirements.txt` (pinned versions compatible with Python 3.11) |

> **Auto-Redeploy:** Every merge into `main` triggers an automatic redeployment on Streamlit Community Cloud. Only reviewed, CI-green Pull Requests should be merged into `main`.

---

## 2. Dataset & Artifact Strategy

- **MovieLens 100K is never committed to Git** (per GroupLens redistribution terms). On first boot, `app/_shared.py` calls `src.data_utils.ensure_data()`, which downloads `ml-100k.zip` into `data/raw/ml-100k` and caches the loaded DataFrames via `@st.cache_data`.
- **Trained model artifacts** are stored in `artifacts/` as compressed `float32` `.joblib` files (each strictly under 20 MB) and loaded once per server process via `@st.cache_resource` in `get_model_registry()`.
- **Graceful fallback:** If an artifact is missing or not yet trained, `load_model_registry()` marks it as pending and fits `PopularityRecommender` live on the chronological training split so the app remains functional at every phase.

---

## 3. Secrets Configuration (Smart Assistant)

Never commit `.streamlit/secrets.toml` or `.env` to Git (both are listed in `.gitignore`).

### Local Development
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your API key:
```toml
GEMINI_API_KEY = "your-key-here"
```

### Streamlit Community Cloud
1. Open the app dashboard on Streamlit Community Cloud.
2. Go to **Settings → Secrets**.
3. Paste the same TOML key-value entry and click **Save**.
4. Without a key (or if API quota is exhausted), the Smart Assistant page automatically falls back to its local grounded responder.

---

## 4. Branch Protection & GitHub Setup Checklist

- [ ] Enable branch protection on `main` (**Require a pull request before merging** + **Require 1 approval** + **Require status checks to pass: `CI / test`**).
- [ ] Verify GitHub Actions workflow `.github/workflows/ci.yml` runs `pytest -q` on Python 3.11 and passes.
- [ ] Create GitHub Project board with one issue per phase deliverable.
- [ ] Copy the live Streamlit Cloud URL into `README.md` (`**Live App:** ...`).

---

## 5. Pre-Discussion Wake-Up Checklist

Streamlit Community Cloud apps go to sleep after periods of inactivity. **15 minutes before the final discussion / viva:**
1. Open the public URL in a browser to wake the container and warm the `@st.cache_data` / `@st.cache_resource` caches.
2. Test one existing-user recommendation, one cold-start genre recommendation, one What-If modification, and one Smart Assistant question.
3. Verify zero tracebacks appear on any page.
