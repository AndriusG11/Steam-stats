import os
import sys
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import numpy as np
import pytest

# Ensure the project root is on sys.path so `from src.analyze import ...` works
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.analyze import recommend_similar_games, run_pca_and_kmeans


@pytest.fixture
def sample_similarity_matrix() -> pd.DataFrame:
    """Small symmetric cosine similarity matrix for testing recommendations."""
    games = ["Game A", "Game B", "Game C", "Game D"]
    data = [
        [1.00, 0.90, 0.40, 0.75],  # Game A -> B (0.90), D (0.75), C (0.40)
        [0.90, 1.00, 0.20, 0.60],
        [0.40, 0.20, 1.00, 0.50],
        [0.75, 0.60, 0.50, 1.00],
    ]
    return pd.DataFrame(data, index=games, columns=games)


@pytest.fixture
def sample_games_df() -> pd.DataFrame:
    """Synthetic games dataset matching data/games.csv schema."""
    return pd.DataFrame(
        [
            {
                "appid": 1,
                "name": "Shooter One",
                "primary_genre": "Action",
                "current_players": 500000,
                "num_achievements": 100,
                "avg_ach_pct": 15.0,
                "median_ach_pct": 10.0,
                "price_usd": 0.0,
            },
            {
                "appid": 2,
                "name": "Shooter Two",
                "primary_genre": "Action",
                "current_players": 350000,
                "num_achievements": 80,
                "avg_ach_pct": 18.0,
                "median_ach_pct": 12.0,
                "price_usd": 0.0,
            },
            {
                "appid": 3,
                "name": "Indie Story",
                "primary_genre": "Indie",
                "current_players": 5000,
                "num_achievements": 25,
                "avg_ach_pct": 65.0,
                "median_ach_pct": 70.0,
                "price_usd": 19.99,
            },
            {
                "appid": 4,
                "name": "Cozy Sim",
                "primary_genre": "Indie",
                "current_players": 12000,
                "num_achievements": 40,
                "avg_ach_pct": 52.0,
                "median_ach_pct": 55.0,
                "price_usd": 14.99,
            },
            {
                "appid": 5,
                "name": "Epic RPG",
                "primary_genre": "RPG",
                "current_players": 80000,
                "num_achievements": 60,
                "avg_ach_pct": 30.0,
                "median_ach_pct": 25.0,
                "price_usd": 59.99,
            },
            {
                "appid": 6,
                "name": "Grand Strategy",
                "primary_genre": "Strategy",
                "current_players": 40000,
                "num_achievements": 120,
                "avg_ach_pct": 10.0,
                "median_ach_pct": 6.0,
                "price_usd": 39.99,
            },
        ]
    )


def test_falsification_excludes_queried_game(sample_similarity_matrix):
    """Falsification line: queried game must never appear in its own recommendations."""
    recs = recommend_similar_games("Game A", sample_similarity_matrix, top_n=4)
    assert "Game A" not in recs.index


def test_falsification_strictly_descending_order(sample_similarity_matrix):
    """Falsification line: lower similarity must never be ranked ahead of higher similarity."""
    recs = recommend_similar_games("Game A", sample_similarity_matrix, top_n=3)
    assert list(recs.index) == ["Game B", "Game D", "Game C"]
    # Verify non-increasing order generally
    scores = list(recs.values)
    assert scores == sorted(scores, reverse=True)


def test_recommend_respects_top_n_and_missing_game(sample_similarity_matrix):
    """Handles top_n slicing and gracefully returns empty Series for unknown games."""
    recs = recommend_similar_games("Game A", sample_similarity_matrix, top_n=2)
    assert len(recs) == 2

    missing = recommend_similar_games("Nonexistent Game", sample_similarity_matrix, top_n=5)
    assert missing.empty


def test_falsification_catches_broken_recommender(sample_similarity_matrix):
    """
    Demonstrates that the falsification assertion catches a plausible broken
    implementation (e.g., forgetting to drop self or sorting ascending).
    """
    def broken_recommender(game_name, sim_df, top_n=3):
        # Plausible bug: sorts ascending instead of descending and forgets to drop self
        return sim_df[game_name].sort_values(ascending=True).head(top_n)

    bad_recs = broken_recommender("Game A", sample_similarity_matrix, top_n=3)
    scores = list(bad_recs.values)
    assert scores != sorted(scores, reverse=True)


def test_run_pca_and_kmeans_outputs(sample_games_df, tmp_path, monkeypatch):
    """Core algorithm test: PCA + K-Means adds valid cluster and 2D coordinate columns."""
    monkeypatch.chdir(tmp_path)  # Save outputs/ in a temp folder, not the repo
    result = run_pca_and_kmeans(sample_games_df)

    assert len(result) == len(sample_games_df)
    for col in ("cluster", "pc1", "pc2"):
        assert col in result.columns
        assert not result[col].isna().any()

    assert result["cluster"].nunique() >= 2
    assert os.path.exists(tmp_path / "outputs" / "pca_kmeans_clusters.png")


def test_run_pca_and_kmeans_handles_missing_values(sample_games_df, tmp_path, monkeypatch):
    """Core resilience test: NaN achievement/price values are imputed cleanly without crashing."""
    monkeypatch.chdir(tmp_path)
    df_with_nans = sample_games_df.copy()
    df_with_nans.loc[0, ["avg_ach_pct", "median_ach_pct", "price_usd"]] = np.nan

    result = run_pca_and_kmeans(df_with_nans)
    assert not result[["pc1", "pc2", "cluster"]].isna().any().any()