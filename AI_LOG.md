# AI Usage Log

## Session: December 18, 2026 (Setup & Starter Code)
* **What I asked:** How to set up a Steam Web API key (including the domain requirement), configure `.gitignore` and `.env`, fix a Git account mistake, choose a license, and generate starter Python scripts (`collect_data.py` and `analyze.py`) for Steam player statistics using PCA, K-Means, and collaborative filtering.
* **What I kept:** The split between `src/collect_data.py` and `src/analyze.py`, the `.env` / `python-dotenv` pattern, and the use of `log1p` scaling before PCA/cosine similarity.
* **What I changed:** [Update this with any changes you made—e.g., which AppIDs you used, whether you added your own `SEED_STEAM_ID`, or edits you made to the charts/code.]
* **Why:** To keep API keys out of GitHub, avoid re-fetching rate-limited Steam data while iterating on graphs, and prevent outlier player counts from distorting clustering and similarity results.