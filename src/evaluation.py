import pandas as pd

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