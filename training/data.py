"""MovieLens loading and temporal holdout helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_RATING_COLUMNS = {"userId", "movieId", "rating", "timestamp"}
REQUIRED_MOVIE_COLUMNS = {"movieId", "title", "genres"}


def load_movielens(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(data_dir)
    ratings = pd.read_csv(root / "ratings.csv")
    movies = pd.read_csv(root / "movies.csv")
    missing_ratings = REQUIRED_RATING_COLUMNS - set(ratings.columns)
    missing_movies = REQUIRED_MOVIE_COLUMNS - set(movies.columns)
    if missing_ratings:
        raise ValueError(f"ratings.csv is missing columns: {sorted(missing_ratings)}")
    if missing_movies:
        raise ValueError(f"movies.csv is missing columns: {sorted(missing_movies)}")
    return ratings, movies


def positive_interactions(ratings: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    positives = ratings.loc[ratings["rating"] >= threshold].copy()
    if positives.empty:
        raise ValueError("no ratings satisfy the positive interaction threshold")
    return positives.sort_values(["userId", "timestamp"]).reset_index(drop=True)


def leave_one_out_split(
    ratings: pd.DataFrame, minimum_interactions: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = ratings.sort_values(["userId", "timestamp"])
    eligible = ordered.groupby("userId")["movieId"].transform("size") >= minimum_interactions
    test_indices = ordered.loc[eligible].groupby("userId", sort=False).tail(1).index
    test = ordered.loc[test_indices].copy().reset_index(drop=True)
    train = ordered.drop(index=test_indices).copy().reset_index(drop=True)
    return train, test
