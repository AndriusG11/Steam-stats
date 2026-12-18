import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")


def run_pca_and_kmeans(games_df: pd.DataFrame) -> pd.DataFrame:
    df = games_df.copy()
    # Log-transform skewed player counts so huge titles don't dominate variance
    df["log_players"] = np.log1p(df["current_players"].fillna(0))

    feature_cols = [
        "log_players",
        "num_achievements",
        "avg_ach_pct",
        "median_ach_pct",
        "price_usd",
    ]
    X_df = df[feature_cols].copy()
    for col in feature_cols:
        median_val = X_df[col].median()
        X_df[col] = X_df[col].fillna(0 if pd.isna(median_val) else median_val)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)

    # K-Means clustering
    n_clusters = min(4, max(2, len(df) // 4))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # PCA to 2D for plotting
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["pc1"] = coords[:, 0]
    df["pc2"] = coords[:, 1]

    var1, var2 = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.scatterplot(
        data=df,
        x="pc1",
        y="pc2",
        hue="cluster",
        palette="tab10",
        s=140,
        edgecolor="black",
        alpha=0.85,
        ax=ax,
    )
    for _, row in df.iterrows():
        ax.text(row["pc1"] + 0.06, row["pc2"] + 0.05, row["name"], fontsize=8.5)

    ax.set_title("Steam Games Clustered via K-Means (Projected with PCA)", fontsize=13)
    ax.set_xlabel(f"PC1 ({var1:.1f}% variance explained)")
    ax.set_ylabel(f"PC2 ({var2:.1f}% variance explained)")
    ax.legend(title="Cluster", loc="best")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/pca_kmeans_clusters.png", dpi=150)
    plt.close()

    print("\n--- K-Means Cluster Summary (Means) ---")
    print(
        df.groupby("cluster")[["current_players", "num_achievements", "avg_ach_pct", "price_usd"]]
        .mean()
        .round(2)
    )
    print("\nSaved outputs/pca_kmeans_clusters.png")
    return df


def plot_genre_patterns(games_df: pd.DataFrame) -> None:
    genre_stats = (
        games_df.groupby("primary_genre")
        .agg(
            median_players=("current_players", "median"),
            avg_ach_pct=("avg_ach_pct", "mean"),
            game_count=("appid", "count"),
        )
        .sort_values("median_players", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    sns.barplot(
        x=genre_stats["median_players"].clip(lower=1),
        y=genre_stats.index,
        color="#1a73e8",
        ax=axes[0],
    )
    axes[0].set_xscale("log")
    axes[0].set_title("Median Live Players by Genre (Log Scale)")
    axes[0].set_xlabel("Current Players")
    axes[0].set_ylabel("Primary Genre")

    ach_sorted = genre_stats.dropna(subset=["avg_ach_pct"]).sort_values(
        "avg_ach_pct", ascending=False
    )
    sns.barplot(
        x=ach_sorted["avg_ach_pct"],
        y=ach_sorted.index,
        color="#34a853",
        ax=axes[1],
    )
    axes[1].set_title("Mean Achievement Completion % by Genre")
    axes[1].set_xlabel("Average Achievement %")
    axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig("outputs/genre_comparison.png", dpi=150)
    plt.close()
    print("Saved outputs/genre_comparison.png")


def recommend_similar_games(game_name: str, sim_df: pd.DataFrame, top_n: int = 5) -> pd.Series:
    if game_name not in sim_df.index:
        return pd.Series(dtype=float)
    scores = sim_df[game_name].drop(labels=[game_name], errors="ignore")
    return scores.sort_values(ascending=False).head(top_n)


def run_collaborative_filtering(lib_path: str = "data/player_libraries.csv", min_owners: int = 2) -> None:
    if not os.path.exists(lib_path):
        print("\nSkipping collaborative filtering (data/player_libraries.csv not found).")
        return

    lib_df = pd.read_csv(lib_path)
    if lib_df.empty:
        print("\nSkipping collaborative filtering (player_libraries.csv is empty).")
        return

    # Build user x game matrix using log-transformed playtime hours
    user_item = lib_df.pivot_table(
        index="steamid",
        columns="game_name",
        values="playtime_hours",
        aggfunc="sum",
        fill_value=0.0,
    )
    user_item_log = np.log1p(user_item)

    # Keep games owned/played by at least `min_owners` sampled users
    owner_counts = (user_item > 0).sum(axis=0)
    keep_games = owner_counts[owner_counts >= min_owners].index
    if len(keep_games) < 2:
        print("\nNot enough overlapping games yet—try increasing max_users in collect_data.py.")
        return

    filtered = user_item_log[keep_games]

    # Item-based cosine similarity (games x games)
    sim_matrix = cosine_similarity(filtered.T)
    sim_df = pd.DataFrame(sim_matrix, index=keep_games, columns=keep_games)

    # Visualize top 15 most widely played games so the heatmap stays readable
    top_games = owner_counts[keep_games].sort_values(ascending=False).head(15).index
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        sim_df.loc[top_games, top_games],
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.4,
    )
    plt.title("Game-to-Game Similarity (Item-Based Collaborative Filtering)")
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("outputs/game_similarity_heatmap.png", dpi=150)
    plt.close()
    print("\nSaved outputs/game_similarity_heatmap.png")

    # Sample console lookup using the most common game in your sample
    sample_game = top_games[0]
    recs = recommend_similar_games(sample_game, sim_df, top_n=5)
    print(f"\n--- Games Most Connected to '{sample_game}' ---")
    print(recs.round(3))


if __name__ == "__main__":
    games_path = "data/games.csv"
    if not os.path.exists(games_path):
        raise FileNotFoundError("data/games.csv not found. Run src/collect_data.py first.")

    games_df = pd.read_csv(games_path)
    run_pca_and_kmeans(games_df)
    plot_genre_patterns(games_df)
    run_collaborative_filtering()