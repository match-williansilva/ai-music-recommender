import pandas as pd

from typing import Any
from sklearn.metrics.pairwise import cosine_similarity
from src.data_loader import load_user_artist_ratings


def recommend_artists(
    user_id: int,
    top_n: int = 5,
    ratings_df: pd.DataFrame | None = None
) -> list[dict[str, Any]]:
    df = ratings_df if ratings_df is not None else load_user_artist_ratings()

    if user_id not in df["user_id"].unique():
        raise ValueError(f"User {user_id} not found")

    user_artist_matrix = df.pivot_table(
        index="user_id",
        columns="artist",
        values="rating",
        fill_value=0
    )

    user_similarity = cosine_similarity(user_artist_matrix)

    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_artist_matrix.index,
        columns=user_artist_matrix.index
    )

    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    ).drop(user_id)

    target_user_artists = set(
        df[df["user_id"] == user_id]["artist"]
    )

    recommendation_scores = {}

    for similar_user_id, similarity_score in similar_users.items():
        similar_user_ratings = df[df["user_id"] == similar_user_id]

        for _, row in similar_user_ratings.iterrows():
            artist = row["artist"]

            if artist in target_user_artists:
                continue

            if artist not in recommendation_scores:
                recommendation_scores[artist] = {
                    "artist": artist,
                    "genre": row["genre"],
                    "score": 0.0
                }

            recommendation_scores[artist]["score"] += float(similarity_score) * float(row["rating"])

    recommendations = list(recommendation_scores.values())

    recommendations = sorted(
        recommendations,
        key=lambda item: item["score"],
        reverse=True
    )

    for recommendation in recommendations:
        recommendation["score"] = round(recommendation["score"], 4)

    return recommendations[:top_n]
    df = load_user_artist_ratings()

    if user_id not in df["user_id"].unique():
        raise ValueError(f"User {user_id} not found")

    user_artist_matrix = df.pivot_table(
        index="user_id",
        columns="artist",
        values="rating",
        fill_value=0
    )

    user_similarity = cosine_similarity(user_artist_matrix)

    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_artist_matrix.index,
        columns=user_artist_matrix.index
    )

    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    )

    similar_users = similar_users.drop(user_id)

    target_user_artists = set(
        df[df["user_id"] == user_id]["artist"]
    )

    recommendations = []

    for similar_user_id, similarity_score in similar_users.items():
        similar_user_ratings = df[df["user_id"] == similar_user_id]

        for _, row in similar_user_ratings.iterrows():
            artist = row["artist"]

            if artist in target_user_artists:
                continue

            recommendations.append({
                "artist": artist,
                "genre": row["genre"],
                "score": round(float(similarity_score), 4)
            })

        if len(recommendations) >= top_n:
            break

    return recommendations[:top_n]