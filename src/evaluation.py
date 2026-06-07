import pandas as pd

from src.data_loader import load_user_artist_ratings
from src.recommender import recommend_artists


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