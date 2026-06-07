import pandas as pd

from src.data_loader import load_user_artist_ratings
from src.recommender import recommend_artists
from src.data_loader import load_user_artist_ratings

def train_test_split(
    test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_user_artist_ratings()

    shuffled = df.sample(
        frac=1,
        random_state=42
    )

    split_index = int(len(shuffled) * (1 - test_size))

    train_df = shuffled[:split_index]
    test_df = shuffled[split_index:]

    return train_df, test_df

def precision_at_k(
    recommended_items: list[str],
    relevant_items: list[str],
    k: int
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")

    recommended_at_k = recommended_items[:k]

    if not recommended_at_k:
        return 0.0

    hits = len(set(recommended_at_k) & set(relevant_items))

    return hits / k

def evaluate_user(
    user_id: int,
    relevant_artists: list[str],
    k: int = 5
) -> float:
    recommendations = recommend_artists(
        user_id=user_id,
        top_n=k
    )

    recommended_artists = [
        item["artist"]
        for item in recommendations
    ]

    return precision_at_k(
        recommended_items=recommended_artists,
        relevant_items=relevant_artists,
        k=k
    )

def average_precision(
    evaluation_results: list[float]
) -> float:
    if not evaluation_results:
        return 0.0

    return sum(evaluation_results) / len(evaluation_results)

def evaluate_all_users(k: int = 5) -> float:
    df = load_user_artist_ratings()

    scores = []

    for user_id in df["user_id"].unique():
        user_artists = list(
            df[df["user_id"] == user_id]["artist"]
        )

        if len(user_artists) < 2:
            continue

        relevant_artists = user_artists[:2]

        score = evaluate_user(
            user_id=user_id,
            relevant_artists=relevant_artists,
            k=k
        )

        scores.append(score)

    return average_precision(scores)

def create_holdout_for_user(
    user_id: int
):
    df = load_user_artist_ratings()

    user_data = df[df["user_id"] == user_id]

    if len(user_data) < 2:
        return None

    hidden_row = user_data.iloc[-1]

    train_df = df.drop(hidden_row.name)

    hidden_artist = hidden_row["artist"]

    return train_df, hidden_artist

def evaluate_user_holdout(
    user_id: int,
    k: int = 5
) -> float:
    result = create_holdout_for_user(user_id)

    if result is None:
        return 0.0

    train_df, hidden_artist = result

    recommendations = recommend_artists(
        user_id=user_id,
        top_n=k,
        ratings_df=train_df
    )

    recommended_artists = [
        item["artist"]
        for item in recommendations
    ]

    return precision_at_k(
        recommended_items=recommended_artists,
        relevant_items=[hidden_artist],
        k=k
    )

def evaluate_all_users_holdout(k: int = 5) -> float:
    df = load_user_artist_ratings()

    scores = []

    for user_id in df["user_id"].unique():
        score = evaluate_user_holdout(
            user_id=user_id,
            k=k
        )

        scores.append(score)

    return average_precision(scores)