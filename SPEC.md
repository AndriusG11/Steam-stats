# Specification: Steam-stats

## 1. What the System Claims to Do
**Purpose:** Track and analyze live and historical Steam player statistics to uncover patterns across game genres and identify connections between games based on player behavior.  
**Inputs:** Steam AppIDs (a curated seed list), Steam Web API key (via `.env`), and optionally a public seed `STEAM_ID` for snowball-sampled user libraries.  
**Outputs:** Structured CSV datasets (`data/games.csv` and optionally `data/player_libraries.csv`), visualizations (PCA/K-Means cluster plot, genre comparison charts, similarity heatmap), and an interactive interface offering three ways to explore the data.

## 2. Data Contract
* **Steam Web API (`ISteamUserStats/GetNumberOfCurrentPlayers/v1/`):**
  * *Fields used:* `response.player_count` (int).
  * *Cleaning/Transform:* Defaults to `0` if request fails; paired with UTC ISO timestamp.
  * *Assumptions:* Returns a point-in-time integer count >= 0.
* **Steam Web API (`ISteamUserStats/GetGlobalAchievementPercentagesForApp/v2/`):**
  * *Fields used:* `achievementpercentages.achievements[].percent` (float).
  * *Cleaning/Transform:* Computes `num_achievements`, mean (`avg_ach_pct`), and median (`median_ach_pct`).
  * *Assumptions:* Games without achievements return an empty list or non-200 status, mapped to `None` / `0`.
* **Steam Store API (`store.steampowered.com/api/appdetails`):**
  * *Fields used:* `name`, `genres[].description`, `is_free`, `price_overview.final`.
  * *Cleaning/Transform:* Converts price from cents to USD; free games mapped to `0.0`; first genre selected as `primary_genre`.
  * *Assumptions:* English (`l=en`) US store (`cc=us`) formatting; rate-limited (~200 req / 5 min), handled with a 1.5s sleep.
* **Steam Web API (`IPlayerService/GetOwnedGames/v1/` & `ISteamUser/GetFriendList/v1/`):** *(Optional for collaborative filtering)*
  * *Fields used:* `steamid`, `appid`, `name`, `playtime_forever`.
  * *Cleaning/Transform:* Converts minutes to hours; filters out games with `< 30` minutes playtime; applies `log1p` scaling before similarity computation.
  * *Assumptions:* Only public profiles return library/friend data.

## 3. DS&A Decision
* **Chosen Approach:** Item-based collaborative filtering using **cosine similarity** on a log-transformed user-item matrix (plus K-Means clustering projected with 2D PCA on standardized game features).
  * *Expected Time Complexity:* Building the pivot matrix is $O(R)$ where $R$ is total playtime records. Computing pairwise cosine similarity across $G$ games and $U$ users takes $O(G^2 \cdot U)$ (faster in practice with sparse/NumPy vectorized dot products). Looking up top-$k$ similar games for one title takes $O(G \log G)$.
* **Alternative Considered:** Computing **brute-force nested Python loops** over every pair of users/games without matrix vectorization (or using Pearson correlation over raw, unscaled playtime hours).
  * *Why the Choice Affects Correctness/Performance:* Raw playtime is heavily skewed by extreme outliers (e.g., 5,000-hour CS2 players), which distorts Euclidean or unscaled similarity; `log1p` prevents outliers from dominating. Vectorized cosine similarity avoids Python loop overhead and naturally handles sparse zero entries without biasing toward games with fewer owners.

## 4. Falsification Line
If `recommend_similar_games()` returns a game with lower cosine similarity ahead of a game with higher cosine similarity—or returns the queried game itself in the top-$k$ recommendations—the system does not meet its specification.