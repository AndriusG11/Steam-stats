"""Interactive Streamlit dashboard for exploring Steam player statistics."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.analyze import recommend_similar_games

st.set_page_config(page_title="Steam Stats Explorer", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def load_games(path: str = "data/games.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_similarity_matrix(
    path: str = "data/player_libraries.csv", min_owners: int = 2
) -> tuple[pd.DataFrame, pd.Series]:
    if not os.path.exists(path):
        return pd.DataFrame(), pd.Series(dtype=int)

    lib_df = pd.read_csv(path)
    if lib_df.empty:
        return pd.DataFrame(), pd.Series(dtype=int)

    user_item = lib_df.pivot_table(
        index="steamid",
        columns="game_name",
        values="playtime_hours",
        aggfunc="sum",
        fill_value=0.0,
    )
    user_item_log = np.log1p(user_item)
    owner_counts = (user_item > 0).sum(axis=0)
    keep_games = owner_counts[owner_counts >= min_owners].index
    if len(keep_games) < 2:
        return pd.DataFrame(), pd.Series(dtype=int)

    sim_matrix = cosine_similarity(user_item_log[keep_games].T)
    sim_df = pd.DataFrame(sim_matrix, index=keep_games, columns=keep_games)
    return sim_df, owner_counts[keep_games].sort_values(ascending=False)


st.title("Steam Player Statistics Explorer")
st.caption(
    "Explore genre patterns, K-Means/PCA clusters, and item-based collaborative filtering "
    "built on Steam Web API data."
)

games_df = load_games()
if games_df.empty:
    st.error("`data/games.csv` not found. Run `python src/collect_data.py` first.")
    st.stop()

tab_genre, tab_cluster, tab_sim = st.tabs(
    [
        "1. Genre Explorer",
        "2. PCA & K-Means Clusters",
        "3. Game Similarity Recommender",
    ]
)

# --- Tab 1: Genre Explorer ---
with tab_genre:
    st.subheader("Compare Player Counts & Achievement Completion by Genre")
    genres = sorted(games_df["primary_genre"].dropna().unique().tolist())
    selected_genres = st.multiselect("Filter by genre", options=genres, default=genres)

    filtered = games_df[games_df["primary_genre"].isin(selected_genres)].copy()
    if filtered.empty:
        st.warning("Select at least one genre to view statistics.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Games Shown", len(filtered))
        col2.metric("Total Live Players", f"{int(filtered['current_players'].sum()):,}")
        avg_ach = filtered["avg_ach_pct"].mean()
        col3.metric("Mean Achievement %", f"{avg_ach:.1f}%" if pd.notna(avg_ach) else "N/A")

        genre_stats = (
            filtered.groupby("primary_genre")
            .agg(
                median_players=("current_players", "median"),
                avg_ach_pct=("avg_ach_pct", "mean"),
            )
            .sort_values("median_players", ascending=False)
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        sns.barplot(
            x=genre_stats["median_players"].clip(lower=1),
            y=genre_stats.index,
            color="#1a73e8",
            ax=axes[0],
        )
        axes[0].set_xscale("log")
        axes[0].set_title("Median Live Players (Log Scale)")
        axes[0].set_xlabel("Current Players")
        axes[0].set_ylabel("Primary Genre")

        ach_sorted = genre_stats.dropna(subset=["avg_ach_pct"]).sort_values(
            "avg_ach_pct", ascending=False
        )
        if not ach_sorted.empty:
            sns.barplot(
                x=ach_sorted["avg_ach_pct"],
                y=ach_sorted.index,
                color="#34a853",
                ax=axes[1],
            )
        axes[1].set_title("Mean Achievement Completion %")
        axes[1].set_xlabel("Average Achievement %")
        axes[1].set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            filtered[
                ["name", "primary_genre", "current_players", "avg_ach_pct", "price_usd"]
            ].sort_values("current_players", ascending=False),
            use_container_width=True,
        )

# --- Tab 2: PCA & K-Means Clusters ---
with tab_cluster:
    st.subheader("Behavioral Game Archetypes (K-Means projected with 2D PCA)")
    max_k = min(8, max(2, len(games_df) - 1))
    k = st.slider("Number of clusters (K)", min_value=2, max_value=max_k, value=min(4, max_k))

    df = games_df.copy()
    df["log_players"] = np.log1p(df["current_players"].fillna(0))
    feature_cols = ["log_players", "num_achievements", "avg_ach_pct", "median_ach_pct", "price_usd"]
    X_df = df[feature_cols].copy()
    for col in feature_cols:
        med = X_df[col].median()
        X_df[col] = X_df[col].fillna(0 if pd.isna(med) else med)

    X_scaled = StandardScaler().fit_transform(X_df)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    df["cluster"] = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["pc1"], df["pc2"] = coords[:, 0], coords[:, 1]
    var1, var2 = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(10, 6))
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
        ax.text(row["pc1"] + 0.05, row["pc2"] + 0.04, row["name"], fontsize=8.5)
    ax.set_xlabel(f"PC1 ({var1:.1f}% variance explained)")
    ax.set_ylabel(f"PC2 ({var2:.1f}% variance explained)")
    ax.set_title(f"Steam Games Clustered with K={k} (2D PCA Projection)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Cluster Feature Averages**")
    summary = (
        df.groupby("cluster")[["current_players", "num_achievements", "avg_ach_pct", "price_usd"]]
        .mean()
        .round(2)
    )
    st.dataframe(summary, use_container_width=True)

# --- Tab 3: Game Similarity Recommender ---
with tab_sim:
    st.subheader("Item-Based Collaborative Filtering (Cosine Similarity on Playtime)")
    sim_df, owner_counts = load_similarity_matrix()

    if sim_df.empty:
        st.info(
            "No overlapping player library data found in `data/player_libraries.csv`. "
            "Add `SEED_STEAM_ID` to your `.env` file and re-run `python src/collect_data.py` "
            "to enable collaborative filtering."
        )
    else:
        chosen_game = st.selectbox("Choose a game", options=owner_counts.index.tolist())
        top_n = st.slider("Number of similar games to show", min_value=3, max_value=15, value=5)

        recs = recommend_similar_games(chosen_game, sim_df, top_n=top_n)
        st.markdown(f"**Top {top_n} games most connected to _{chosen_game}_:**")
        rec_df = recs.reset_index()
        rec_df.columns = ["Game", "Cosine Similarity"]
        rec_df["Cosine Similarity"] = rec_df["Cosine Similarity"].round(3)
        st.dataframe(rec_df, use_container_width=True)

        top_games = owner_counts.head(12).index
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            sim_df.loc[top_games, top_games],
            cmap="viridis",
            vmin=0,
            vmax=1,
            linewidths=0.4,
            ax=ax,
        )
        ax.set_title("Game-to-Game Similarity Heatmap (Top 12 Sampled Games)")
        plt.xticks(rotation=45, ha="right", fontsize=8.5)
        plt.yticks(fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)