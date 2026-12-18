import os
import time
import statistics
from collections import deque
from datetime import datetime, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("STEAM_API_KEY")
SEED_STEAM_ID = os.environ.get("SEED_STEAM_ID")

if not API_KEY:
    raise ValueError("Missing STEAM_API_KEY. Check your .env file.")

# Starter pool of well-known Steam AppIDs spanning multiple genres
SEED_APP_IDS = [
    730,      # Counter-Strike 2
    570,      # Dota 2
    440,      # Team Fortress 2
    550,      # Left 4 Dead 2
    620,      # Portal 2
    105600,   # Terraria
    252490,   # Rust
    264710,   # Subnautica
    289070,   # Civilization VI
    292030,   # The Witcher 3
    367520,   # Hollow Knight
    413150,   # Stardew Valley
    427520,   # Factorio
    1086940,  # Baldur's Gate 3
    1091500,  # Cyberpunk 2077
    1145360,  # Hades
    1172470,  # Apex Legends
    1245620,  # Elden Ring
]

os.makedirs("data", exist_ok=True)


def get_current_players(appid: int) -> int:
    url = "https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v1/"
    try:
        r = requests.get(url, params={"appid": appid}, timeout=10)
        if r.status_code == 200:
            return r.json().get("response", {}).get("player_count", 0)
    except requests.RequestException:
        pass
    return 0


def get_achievement_stats(appid: int) -> dict:
    url = "https://api.steampowered.com/ISteamUserStats/GetGlobalAchievementPercentagesForApp/v2/"
    empty = {"num_achievements": 0, "avg_ach_pct": None, "median_ach_pct": None}
    try:
        # Steam's v2 endpoint uses 'gameid', not 'appid'
        r = requests.get(url, params={"gameid": appid}, timeout=10)
        if r.status_code != 200:
            return empty
        achievements = r.json().get("achievementpercentages", {}).get("achievements", [])
        percents = [float(a["percent"]) for a in achievements if "percent" in a]
        if not percents:
            return empty
        return {
            "num_achievements": len(percents),
            "avg_ach_pct": round(sum(percents) / len(percents), 2),
            "median_ach_pct": round(statistics.median(percents), 2),
        }
    except (requests.RequestException, ValueError):
        return empty


def get_store_details(appid: int) -> dict:
    url = "https://store.steampowered.com/api/appdetails"
    fallback = {
        "name": f"App {appid}",
        "primary_genre": "Unknown",
        "all_genres": "",
        "is_free": False,
        "price_usd": None,
    }
    try:
        r = requests.get(url, params={"appids": appid, "cc": "us", "l": "en"}, timeout=10)
        if r.status_code != 200:
            return fallback
        payload = r.json().get(str(appid), {})
        if not payload.get("success"):
            return fallback
        data = payload.get("data", {})
        genres = [g["description"] for g in data.get("genres", [])]
        is_free = bool(data.get("is_free", False))
        price_info = data.get("price_overview")
        if is_free:
            price_usd = 0.0
        elif price_info and "final" in price_info:
            price_usd = round(price_info["final"] / 100.0, 2)
        else:
            price_usd = None

        return {
            "name": data.get("name", f"App {appid}"),
            "primary_genre": genres[0] if genres else "Unknown",
            "all_genres": ", ".join(genres),
            "is_free": is_free,
            "price_usd": price_usd,
        }
    except (requests.RequestException, ValueError):
        return fallback


def collect_game_stats(app_ids: list[int]) -> pd.DataFrame:
    rows = []
    timestamp = datetime.now(timezone.utc).isoformat()

    for i, appid in enumerate(app_ids, start=1):
        print(f"[{i}/{len(app_ids)}] Fetching stats for AppID {appid}...")
        details = get_store_details(appid)
        ach_stats = get_achievement_stats(appid)
        players = get_current_players(appid)

        rows.append({
            "timestamp_utc": timestamp,
            "appid": appid,
            **details,
            "current_players": players,
            **ach_stats,
        })
        # Respect Steam Store API rate limits (~200 req / 5 min)
        time.sleep(1.5)

    df = pd.DataFrame(rows)
    df.to_csv("data/games.csv", index=False)
    print(f"Saved {len(df)} games to data/games.csv")
    return df


def snowball_sample_users(seed_steam_id: str, max_users: int = 120) -> list[str]:
    """BFS crawl outward from a public SteamID64 to gather candidate profiles."""
    visited = {seed_steam_id}
    queue = deque([seed_steam_id])
    sampled = []

    url = "https://api.steampowered.com/ISteamUser/GetFriendList/v1/"
    while queue and len(sampled) < max_users:
        current_id = queue.popleft()
        sampled.append(current_id)

        try:
            r = requests.get(
                url,
                params={"key": API_KEY, "steamid": current_id, "relationship": "friend"},
                timeout=10,
            )
            if r.status_code == 200:
                friends = r.json().get("friendslist", {}).get("friends", [])
                for f in friends:
                    fid = f["steamid"]
                    if fid not in visited:
                        visited.add(fid)
                        queue.append(fid)
        except requests.RequestException:
            pass

        time.sleep(0.25)

    return sampled


def collect_player_libraries(steam_ids: list[str], min_playtime_mins: int = 30) -> pd.DataFrame:
    """Fetch owned games & playtime for public profiles."""
    url = "https://api.steampowered.com/IPlayerService/GetOwnedGames/v1/"
    rows = []

    for i, sid in enumerate(steam_ids, start=1):
        try:
            r = requests.get(
                url,
                params={
                    "key": API_KEY,
                    "steamid": sid,
                    "include_appinfo": 1,
                    "include_played_free_games": 1,
                },
                timeout=10,
            )
            if r.status_code == 200:
                games = r.json().get("response", {}).get("games", [])
                for g in games:
                    mins = g.get("playtime_forever", 0)
                    if mins >= min_playtime_mins:
                        rows.append({
                            "steamid": sid,
                            "appid": g["appid"],
                            "game_name": g.get("name", f"App {g['appid']}"),
                            "playtime_hours": round(mins / 60.0, 2),
                        })
        except requests.RequestException:
            pass

        if i % 20 == 0 or i == len(steam_ids):
            print(f"Checked {i}/{len(steam_ids)} profiles ({len(rows)} playtime records collected)")
        time.sleep(0.25)

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv("data/player_libraries.csv", index=False)
        print(
            f"Saved {len(df)} records across {df['steamid'].nunique()} public profiles "
            "to data/player_libraries.csv"
        )
    else:
        print("No public library data returned (check that SEED_STEAM_ID is public).")
    return df


if __name__ == "__main__":
    collect_game_stats(SEED_APP_IDS)

    if SEED_STEAM_ID:
        print("\nStarting snowball sampling for player libraries...")
        users = snowball_sample_users(SEED_STEAM_ID, max_users=120)
        collect_player_libraries(users)
    else:
        print(
            "\nSkipping player library crawl (add SEED_STEAM_ID to your .env file "
            "to enable collaborative filtering)."
        )